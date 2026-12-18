use std::collections::BTreeSet;

use anyhow::{Context, Result, ensure};
use tch::{Device, Kind, Tensor};

#[derive(Clone, Debug)]
struct AdamWGroup {
    lr: f64,
    betas: [f64; 2],
    eps: f64,
    weight_decay: f64,
}

struct AdamWMoments {
    step: f64,
    step_kind: Kind,
    exp_avg: Tensor,
    exp_avg_sq: Tensor,
}

pub(crate) struct AdamW {
    group: AdamWGroup,
    parameters: Vec<Parameter>,
}

struct Parameter {
    name: String,
    value: Tensor,
    moments: Option<AdamWMoments>,
    /// Device copy of the step counter for the multi-tensor kernel.
    device_step: Option<Tensor>,
}

unsafe extern "C" {
    fn nvc_fused_adamw(
        params: *const *mut std::ffi::c_void,
        grads: *const *mut std::ffi::c_void,
        exp_avgs: *const *mut std::ffi::c_void,
        exp_avg_sqs: *const *mut std::ffi::c_void,
        steps: *const *mut std::ffi::c_void,
        count: usize,
        lr: f64,
        beta1: f64,
        beta2: f64,
        weight_decay: f64,
        eps: f64,
        error: *mut std::ffi::c_char,
        error_length: usize,
    ) -> std::ffi::c_int;
}

/// Multi-tensor CUDA kernels replace per-parameter launches unless `NVC_FUSED_ADAMW=0`.
fn fused_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("NVC_FUSED_ADAMW")
            .or_else(|_| std::env::var("RVC_FUSED_ADAMW"))
            .map_or(true, |value| value != "0")
    })
}

fn bridge_error(error: &[std::ffi::c_char]) -> String {
    // The bridge always terminates its diagnostic and the buffer starts zeroed.
    unsafe { std::ffi::CStr::from_ptr(error.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

fn pointers(tensors: &[&Tensor]) -> Vec<*mut std::ffi::c_void> {
    tensors
        .iter()
        .map(|tensor| tensor.as_ptr().cast_mut().cast())
        .collect()
}

impl AdamW {
    /// The caller supplies trainable leaves in PyTorch parameter registration order.
    pub(crate) fn new(
        parameters: Vec<(String, Tensor)>,
        lr: f64,
        betas: [f64; 2],
        eps: f64,
    ) -> Result<Self> {
        ensure!(!parameters.is_empty(), "AdamW needs trainable parameters");
        let group = AdamWGroup {
            lr,
            betas,
            eps,
            weight_decay: 0.01,
        };
        validate_hyperparameters(&group)?;
        let mut names = BTreeSet::new();
        let parameters = parameters
            .into_iter()
            .map(|(name, value)| {
                ensure!(
                    !name.is_empty() && names.insert(name.clone()),
                    "duplicate or empty trainable parameter name {name:?}"
                );
                ensure!(
                    is_float(value.kind()) && value.requires_grad() && value.f_is_leaf()?,
                    "AdamW parameter {name} must be a floating-point autograd leaf"
                );
                Ok(Parameter {
                    name,
                    value,
                    moments: None,
                    device_step: None,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            group,
            parameters,
        })
    }

    pub(super) fn set_learning_rate(&mut self, lr: f64) {
        self.group.lr = lr;
    }

    pub(super) fn step(&mut self, gradients: Vec<Tensor>) -> Result<()> {
        ensure!(
            gradients.len() == self.parameters.len(),
            "AdamW gradient count differs from parameters"
        );
        tch::no_grad(|| {
            if self.fusable() {
                self.fused_update(gradients)?;
            } else {
                for (parameter, gradient) in self.parameters.iter_mut().zip(gradients) {
                    if gradient.defined() {
                        parameter
                            .update(gradient, &self.group)
                            .with_context(|| {
                                format!("updating AdamW parameter {}", parameter.name)
                            })?;
                    }
                }
            }
            Ok(())
        })
    }

    fn fusable(&self) -> bool {
        fused_enabled()
            && self.parameters.iter().all(|parameter| {
                matches!(parameter.value.device(), Device::Cuda(_))
                    && parameter.value.kind() == Kind::Float
            })
    }

    /// The same update as [`Parameter::update`] with one launch per kernel group.
    fn fused_update(&mut self, gradients: Vec<Tensor>) -> Result<()> {
        let mut group: Vec<(&mut Parameter, Tensor)> = Vec::new();
        for (parameter, gradient) in self.parameters.iter_mut().zip(gradients) {
            if !gradient.defined() {
                continue;
            }
            ensure!(!gradient.is_sparse(), "AdamW requires dense gradients");
            if parameter.moments.is_none() {
                let zeros = || Tensor::f_zeros_like(&parameter.value);
                parameter.moments = Some(AdamWMoments {
                    step: 0.0,
                    step_kind: Kind::Float,
                    exp_avg: zeros()?,
                    exp_avg_sq: zeros()?,
                });
            }
            let moments = parameter
                .moments
                .as_ref()
                .context("initializing AdamW moments")?;
            if parameter.device_step.is_none() {
                parameter.device_step = Some(
                    Tensor::f_from_slice(&[moments.step as f32])?
                        .f_reshape([])?
                        .f_to_device(parameter.value.device())?,
                );
            }
            group.push((parameter, gradient.f_contiguous()?));
        }
        if group.is_empty() {
            return Ok(());
        }
        let (params, grads, exp_avgs, exp_avg_sqs, steps) = {
            let mut lists = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for (parameter, gradient) in &group {
                let moments = parameter
                    .moments
                    .as_ref()
                    .context("missing AdamW moments")?;
                lists.0.push(&parameter.value);
                lists.1.push(gradient);
                lists.2.push(&moments.exp_avg);
                lists.3.push(&moments.exp_avg_sq);
                lists.4.push(
                    parameter
                        .device_step
                        .as_ref()
                        .context("missing AdamW step")?,
                );
            }
            (
                pointers(&lists.0),
                pointers(&lists.1),
                pointers(&lists.2),
                pointers(&lists.3),
                pointers(&lists.4),
            )
        };
        let [beta1, beta2] = self.group.betas;
        let mut error = [0; 1024];
        let ok = unsafe {
            nvc_fused_adamw(
                params.as_ptr(),
                grads.as_ptr(),
                exp_avgs.as_ptr(),
                exp_avg_sqs.as_ptr(),
                steps.as_ptr(),
                params.len(),
                self.group.lr,
                beta1,
                beta2,
                self.group.weight_decay,
                self.group.eps,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        ensure!(ok != 0, "fused AdamW update: {}", bridge_error(&error));
        for (parameter, _) in group {
            let moments = parameter
                .moments
                .as_mut()
                .context("missing AdamW moments")?;
            moments.step = if moments.step_kind == Kind::Double {
                moments.step + 1.0
            } else {
                f64::from(moments.step as f32 + 1.0)
            };
        }
        Ok(())
    }
}

fn gradient_norm(gradients: &[Tensor]) -> Result<f64> {
    let norms = gradients
        .iter()
        .filter(|gradient| gradient.defined())
        .map(Tensor::f_norm)
        .collect::<tch::Result<Vec<_>>>()?;
    if norms.is_empty() {
        return Ok(0.0);
    }
    let norms = Tensor::f_stack(&norms, 0)?
        .f_to_device(Device::Cpu)?
        .f_to_kind(Kind::Double)?;
    Ok(Vec::<f64>::try_from(norms)?
        .into_iter()
        .map(|n| n * n)
        .sum::<f64>()
        .sqrt())
}

pub(super) fn clip_grad_norm(gradients: &mut [Tensor], max_norm: f64) -> Result<f64> {
    let norm = gradient_norm(gradients)?;
    ensure!(norm.is_finite(), "non-finite gradient norm ({norm})");
    if norm > max_norm {
        let scale = max_norm / (norm + 1e-6);
        tch::no_grad(|| -> Result<()> {
            for gradient in gradients.iter_mut().filter(|g| g.defined()) {
                let _ = gradient.f_mul_scalar_(scale)?;
            }
            Ok(())
        })?;
    }
    Ok(norm)
}

impl Parameter {
    fn update(&mut self, gradient: Tensor, group: &AdamWGroup) -> Result<()> {
        ensure!(!gradient.is_sparse(), "AdamW requires dense gradients");
        if self.moments.is_none() {
            let new_moment = || {
                Tensor::f_zeros(
                    self.value.size(),
                    (self.value.kind(), self.value.device()),
                )
            };
            self.moments = Some(AdamWMoments {
                step: 0.0,
                step_kind: Kind::Float,
                exp_avg: new_moment()?,
                exp_avg_sq: new_moment()?,
            });
        }
        let moments = self
            .moments
            .as_mut()
            .context("initializing AdamW moments")?;
        moments.step = if moments.step_kind == Kind::Double {
            moments.step + 1.0
        } else {
            f64::from(moments.step as f32 + 1.0)
        };
        if group.weight_decay != 0.0 {
            let _ = self
                .value
                .f_mul_scalar_(1.0 - group.lr * group.weight_decay)?;
        }
        let [beta1, beta2] = group.betas;
        let _ = moments.exp_avg.f_lerp_(&gradient, 1.0 - beta1)?;
        let _ = moments.exp_avg_sq.f_mul_scalar_(beta2)?;
        let scaled_gradient = gradient.f_mul_scalar(1.0 - beta2)?;
        let _ = moments.exp_avg_sq.f_addcmul_(&scaled_gradient, &gradient)?;
        let second_moment = &moments.exp_avg_sq;
        let step_size = group.lr / (1.0 - beta1.powf(moments.step));
        let variance_correction = (1.0 - beta2.powf(moments.step)).sqrt();
        let denominator = second_moment
            .f_to_kind(self.value.kind())?
            .f_sqrt()?
            .f_div_scalar(variance_correction)?
            .f_add_scalar(group.eps)?;
        let mean = moments
            .exp_avg
            .f_to_kind(self.value.kind())?
            .f_mul_scalar(-step_size)?;
        let _ = self.value.f_addcdiv_(&mean, &denominator)?;
        Ok(())
    }
}

fn is_float(kind: Kind) -> bool {
    matches!(
        kind,
        Kind::Float | Kind::Double | Kind::Half | Kind::BFloat16
    )
}

fn validate_hyperparameters(group: &AdamWGroup) -> Result<()> {
    let valid_rate = |rate: f64| rate.is_finite() && rate >= 0.0;
    ensure!(
        valid_rate(group.lr)
            && valid_rate(group.eps)
            && valid_rate(group.weight_decay)
            && group.betas.iter().all(|beta| (0.0..1.0).contains(beta)),
        "invalid AdamW hyperparameters"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The multi-tensor CUDA path must match the per-parameter update,
    /// including unused parameters and several steps.
    #[test]
    fn fused_cuda_update_matches_reference() -> Result<()> {
        if !tch::Cuda::is_available() {
            return Ok(());
        }
        let device = Device::Cuda(0);
        // Fixed initial values: other tests share the global RNG.
        let initial: Vec<(Vec<i64>, Vec<f32>)> = [vec![3i64, 5], vec![7], vec![2, 2, 2]]
            .into_iter()
            .enumerate()
            .map(|(k, shape)| {
                let count = shape.iter().product::<i64>() as usize;
                let values = (0..count)
                    .map(|i| ((i * 7 + k * 3) % 11) as f32 / 5.0 - 1.0)
                    .collect();
                (shape, values)
            })
            .collect();
        let build = || -> Result<(Vec<Tensor>, AdamW)> {
            let values: Vec<Tensor> = initial
                .iter()
                .map(|(shape, values)| {
                    Tensor::f_from_slice(values)?
                        .f_reshape(shape.as_slice())?
                        .f_to_device(device)?
                        .f_set_requires_grad(true)
                })
                .collect::<tch::Result<_>>()?;
            let named = values
                .iter()
                .enumerate()
                .map(|(i, value)| (format!("p{i}"), value.shallow_clone()))
                .collect();
            Ok((values, AdamW::new(named, 1e-3, [0.8, 0.99], 1e-9)?))
        };
        let run = |fused: bool| -> Result<Vec<Vec<f32>>> {
            let (values, mut optimizer) = build()?;
            let leaves: Vec<&Tensor> = values.iter().collect();
            for step in 0..4 {
                // The last parameter is unused on odd steps.
                let mut loss = values[0].f_square()?.f_sum(Kind::Float)?
                    + values[1].f_sin()?.f_sum(Kind::Float)? * (step as f64 + 1.0);
                if step % 2 == 0 {
                    loss += values[2].f_abs()?.f_sum(Kind::Float)?;
                }
                let gradients = Tensor::f_run_backward(&[&loss], &leaves, false, false)?;
                if fused {
                    optimizer.step(gradients)?;
                } else {
                    tch::no_grad(|| -> Result<()> {
                        for (parameter, gradient) in optimizer.parameters.iter_mut().zip(gradients)
                        {
                            if gradient.defined() {
                                parameter.update(gradient, &optimizer.group)?;
                            }
                        }
                        Ok(())
                    })?;
                }
            }
            for parameter in &optimizer.parameters {
                let moments = parameter.moments.as_ref().unwrap();
                assert!(moments.step >= 2.0);
            }
            values
                .iter()
                .map(|value| {
                    Ok(Vec::<f32>::try_from(
                        value.f_flatten(0, -1)?.f_to_device(Device::Cpu)?,
                    )?)
                })
                .collect()
        };
        let fused = run(true)?;
        let reference = run(false)?;
        for (a, b) in fused.iter().flatten().zip(reference.iter().flatten()) {
            assert!((a - b).abs() <= 1e-6 * (1.0 + b.abs()), "{a} != {b}");
        }
        Ok(())
    }

    #[test]
    fn skips_unused_parameters_and_updates_active_step_counts() -> Result<()> {
        let weight = Tensor::f_from_slice(&[0.4f32, -0.85])?.f_set_requires_grad(true)?;
        let bias = Tensor::f_from_slice(&[0.2f32])?.f_set_requires_grad(true)?;
        let mut optimizer = AdamW::new(
            vec![
                ("weight".into(), weight.shallow_clone()),
                ("bias".into(), bias.shallow_clone()),
            ],
            0.02,
            [0.8, 0.99],
            1e-9,
        )?;
        let loss = weight.f_square()?.f_sum(Kind::Float)?;
        let grads = Tensor::f_run_backward(&[&loss], &[&weight, &bias], false, false)?;
        optimizer.step(grads)?;
        let updated = Vec::<f32>::try_from(&weight)?;
        assert!((updated[0] - 0.37992).abs() < 1e-6);
        assert!((updated[1] + 0.82983).abs() < 1e-6);
        optimizer.set_learning_rate(0.018);
        let loss = bias.f_square()?.f_sum(Kind::Float)?;
        let grads = Tensor::f_run_backward(&[&loss], &[&weight, &bias], false, false)?;
        optimizer.step(grads)?;
        assert_eq!(Vec::<f32>::try_from(&weight)?, updated);
        assert!((bias.f_double_value(&[0])? - 0.181964).abs() < 1e-6);
        assert_eq!(optimizer.parameters[0].moments.as_ref().unwrap().step, 1.0);
        assert_eq!(optimizer.parameters[1].moments.as_ref().unwrap().step, 1.0);
        Ok(())
    }
}
