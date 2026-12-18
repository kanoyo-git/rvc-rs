//! NVC v2 Conditional Flow Matching RoPE UViT-DiT with harmonic comb and native CFG.

use std::collections::HashMap;

use anyhow::{Result, ensure};
use tch::{Device, Kind, Tensor};

use super::bottleneck::rms_norm;
use super::config::{ModelConfig, OdeMethod, OdeSchedule};
use crate::model::weights::Weights;

pub struct Nvc2Cfm {
    pub cfg: ModelConfig,
    /// Ordered parameter leaves preserving exact PyTorch state_dict insertion order.
    params: Vec<(String, Tensor)>,
    index: HashMap<String, usize>,
    rope_inv_freq: Tensor,
    t_freqs: Tensor,
}

impl Nvc2Cfm {
    pub fn from_weights(mut weights: Weights, cfg: ModelConfig, device: Device) -> Result<Self> {
        let keys = ordered_cfm_keys(&cfg);
        let mut params = Vec::with_capacity(keys.len());
        let mut index = HashMap::with_capacity(keys.len());
        weights.move_to(device, Kind::Float)?;
        for key in keys {
            let t = weights.get(&key)?.shallow_clone();
            let idx = params.len();
            params.push((key.clone(), t));
            index.insert(key, idx);
        }
        Self::build(cfg, params, index, device)
    }

    /// Initialize single-speaker trainable CFM weights from a multi-speaker pretrain checkpoint.
    ///
    /// Replaces multi-speaker embeddings with `[mean_normed(real_speakers), null_speaker_token]`
    /// and marks every parameter leaf `requires_grad(true)`.
    pub fn from_pretrain_for_finetune(
        mut pretrain_weights: Weights,
        pre_cfg: &ModelConfig,
        device: Device,
    ) -> Result<Self> {
        let pre_spk = pretrain_weights.get("spk_emb.weight")?.f_to_kind(Kind::Float)?;
        let rows = pre_spk.size()[0];
        let n_spk = pre_cfg.num_speakers;
        ensure!(
            rows > n_spk,
            "pretrain spk_emb rows ({rows}) < num_speakers + 1 ({})",
            n_spk + 1
        );
        let ft_spk = tch::no_grad(|| -> Result<Tensor> {
            let real_spk = pre_spk.f_narrow(0, 0, n_spk)?;
            let spk_mean = real_spk.f_mean_dim(&[0_i64][..], true, Kind::Float)?;
            let real_norm = real_spk
                .f_square()?
                .f_sum_dim_intlist(&[1_i64][..], false, Kind::Float)?
                .f_sqrt()?
                .f_mean(Kind::Float)?;
            let mean_norm = spk_mean
                .f_square()?
                .f_sum_dim_intlist(&[-1_i64][..], true, Kind::Float)?
                .f_sqrt()?
                .f_clamp_min(1e-6)?;
            let spk_mean_scaled = spk_mean * (real_norm / mean_norm);
            let null_spk = pre_spk.f_narrow(0, n_spk, 1)?;
            Ok(Tensor::f_cat(&[spk_mean_scaled, null_spk], 0)?
                .f_contiguous()?)
        })?;

        let mut ft_cfg = pre_cfg.clone();
        ft_cfg.num_speakers = 1;
        pretrain_weights.move_to(device, Kind::Float)?;
        let ft_spk = ft_spk.f_to_device(device)?;

        let keys = ordered_cfm_keys(&ft_cfg);
        let mut params = Vec::with_capacity(keys.len());
        let mut index = HashMap::with_capacity(keys.len());
        for key in keys {
            let base = if key == "spk_emb.weight" {
                ft_spk.shallow_clone()
            } else {
                pretrain_weights.get(&key)?.shallow_clone()
            };
            let leaf = base.f_detach_copy()?.f_set_requires_grad(true)?;
            let idx = params.len();
            params.push((key.clone(), leaf));
            index.insert(key, idx);
        }
        Self::build(ft_cfg, params, index, device)
    }

    pub fn with_replaced_weights(&self, named: Vec<(String, Tensor)>) -> Result<Self> {
        let mut map: HashMap<String, Tensor> = named.into_iter().collect();
        let mut params = Vec::with_capacity(self.params.len());
        let mut index = HashMap::with_capacity(self.params.len());
        for (name, _) in &self.params {
            let tensor = map
                .remove(name)
                .ok_or_else(|| anyhow::anyhow!("missing replacement tensor {name}"))?;
            let idx = params.len();
            params.push((name.clone(), tensor));
            index.insert(name.clone(), idx);
        }
        Self::build(self.cfg.clone(), params, index, self.rope_inv_freq.device())
    }

    fn build(
        cfg: ModelConfig,
        params: Vec<(String, Tensor)>,
        index: HashMap<String, usize>,
        device: Device,
    ) -> Result<Self> {
        let head_dim = cfg.model_dim / cfg.num_heads;
        let rope_inv_freq = (Tensor::f_arange_start_step(0, head_dim, 2, (Kind::Float, device))?
            / (head_dim as f64))
            .f_mul_scalar(-10_000.0_f64.ln())?
            .f_exp()?;
        let half = 128_i64; // TimestepEmbedder freq_dim = 256 -> half = 128
        let t_freqs = (Tensor::f_arange(half, (Kind::Float, device))? / (half as f64))
            .f_mul_scalar(-10_000.0_f64.ln())?
            .f_exp()?;
        Ok(Self {
            cfg,
            params,
            index,
            rope_inv_freq,
            t_freqs,
        })
    }

    pub fn parameters(&self) -> Vec<(String, Tensor)> {
        self.params
            .iter()
            .map(|(n, t)| (n.clone(), t.shallow_clone()))
            .collect()
    }

    pub fn state_dict_cpu(&self) -> Result<Vec<(String, Tensor)>> {
        tch::no_grad(|| {
            self.params
                .iter()
                .map(|(name, tensor)| {
                    Ok((
                        name.clone(),
                        tensor.f_detach()?.f_to_device(Device::Cpu)?.f_to_kind(Kind::Float)?,
                    ))
                })
                .collect()
        })
    }

    fn p(&self, name: &str) -> Result<&Tensor> {
        let idx = self
            .index
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("Nvc2Cfm missing weight {name}"))?;
        Ok(&self.params[*idx].1)
    }

    fn linear(&self, x: &Tensor, name: &str) -> Result<Tensor> {
        let w = self.p(&format!("{name}.weight"))?;
        let bias = self.index.get(&format!("{name}.bias")).map(|&i| &self.params[i].1);
        Ok(x.f_linear(w, bias)?)
    }

    fn linear_nobias(&self, x: &Tensor, name: &str) -> Result<Tensor> {
        let w = self.p(&format!("{name}.weight"))?;
        Ok(x.f_linear(w, None::<&Tensor>)?)
    }

    fn rope(&self, seq_len: i64, kind: Kind) -> Result<(Tensor, Tensor)> {
        let t = Tensor::f_arange(seq_len, (Kind::Float, self.rope_inv_freq.device()))?;
        let freqs = t.f_unsqueeze(1)? * self.rope_inv_freq.f_unsqueeze(0)?;
        Ok((
            freqs.f_cos()?.f_to_kind(kind)?,
            freqs.f_sin()?.f_to_kind(kind)?,
        ))
    }

    fn timestep_embed(&self, t: &Tensor) -> Result<Tensor> {
        let args = t.f_to_kind(Kind::Float)?.f_unsqueeze(-1)? * self.t_freqs.f_unsqueeze(0)?;
        let emb = Tensor::f_cat(&[args.f_cos()?, args.f_sin()?], -1)?;
        let h = self.linear(&emb, "t_embed.mlp.0")?.f_silu()?;
        self.linear(&h, "t_embed.mlp.2")
    }

    fn convnext_block(&self, x: &Tensor, prefix: &str, mask: Option<&Tensor>) -> Result<Tensor> {
        let mut h = x.f_transpose(1, 2)?;
        if let Some(m) = mask {
            let h_kind = h.kind();
            h = &h * m.f_unsqueeze(1)?.f_to_kind(h_kind)?;
        }
        let w = self.p(&format!("{prefix}.dwconv.weight"))?;
        let b = self.p(&format!("{prefix}.dwconv.bias"))?;
        let pad = self.cfg.convnext_kernel / 2;
        h = h
            .f_conv1d(w, Some(b), [1], [pad], [1], self.cfg.model_dim)?
            .f_transpose(1, 2)?;
        let norm_w = self.p(&format!("{prefix}.norm.weight"))?;
        let norm_b = self.p(&format!("{prefix}.norm.bias"))?;
        let h = h.f_layer_norm(
            [self.cfg.model_dim],
            Some(norm_w),
            Some(norm_b),
            1e-6,
            true,
        )?;
        let h = self
            .linear(&h, &format!("{prefix}.pwconv1"))?
            .f_gelu("none")?;
        let gamma = self.p(&format!("{prefix}.gamma"))?;
        let h = self.linear(&h, &format!("{prefix}.pwconv2"))? * gamma;
        let out = x + h;
        if let Some(m) = mask {
            let out_kind = out.kind();
            Ok(out * m.f_unsqueeze(-1)?.f_to_kind(out_kind)?)
        } else {
            Ok(out)
        }
    }

    pub fn encode_condition(
        &self,
        content_512: &Tensor,
        f0_feats: &Tensor,
        rms_norm: &Tensor,
        mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let f0_h = self.linear(f0_feats, "f0_proj")?;
        let rms_h = self.linear(&rms_norm.f_unsqueeze(-1)?, "rms_proj")?;
        let mut h = self.linear(
            &Tensor::f_cat(&[content_512.shallow_clone(), f0_h, rms_h], -1)?,
            "cond_in",
        )?;
        for i in 0..self.cfg.convnext_layers {
            h = self.convnext_block(&h, &format!("cond_blocks.{i}"), mask)?;
        }
        Ok(h)
    }

    pub fn forward_with_cond(
        &self,
        x_t: &Tensor,
        t: &Tensor,
        cond: &Tensor,
        spk_id: Option<&Tensor>,
        harm_mel: Option<&Tensor>,
        mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let x_in = if self.cfg.use_harm_comb {
            let owned_zeros;
            let hm = match harm_mel {
                Some(h) => h,
                None => {
                    owned_zeros = x_t.f_zeros_like()?;
                    &owned_zeros
                }
            };
            Tensor::f_cat(
                &[
                    x_t.f_transpose(1, 2)?,
                    hm.f_transpose(1, 2)?,
                    cond.shallow_clone(),
                ],
                -1,
            )?
        } else {
            Tensor::f_cat(&[x_t.f_transpose(1, 2)?, cond.shallow_clone()], -1)?
        };
        let mut x = self.linear(&x_in, "in_proj")?;
        let (b, t_len, d) = x.size3()?;
        let x_kind = x.kind();

        let spk_w = self.p("spk_emb.weight")?;
        let speaker = match spk_id {
            None => spk_w
                .f_narrow(0, self.cfg.num_speakers, 1)?
                .f_expand([b, spk_w.size()[1]], false)?,
            Some(ids) => spk_w.f_index_select(0, &ids.f_to_device(spk_w.device())?)?,
        };
        let spk_h = self.linear(&rms_norm(&speaker, self.p("spk_proj.0.weight")?, 1e-6)?, "spk_proj.1")?;
        let cond_g = (self.timestep_embed(t)? + spk_h).f_to_kind(x_kind)?;
        let (cos, sin) = self.rope(t_len, x_kind)?;

        let attn_bias = match mask {
            None => None,
            Some(m) => {
                let neg_inf = match x_kind {
                    Kind::Half => -65504.0,
                    _ => f64::NEG_INFINITY,
                };
                Some(
                    Tensor::f_zeros([b, 1, 1, t_len], (x_kind, x.device()))?.f_masked_fill(
                        &m.f_unsqueeze(1)?.f_unsqueeze(1)?.f_logical_not()?,
                        neg_inf,
                    )?,
                )
            }
        };

        let half = self.cfg.dit_layers / 2;
        let head_dim = d / self.cfg.num_heads;
        let mut skips: Vec<Tensor> = Vec::with_capacity(half);
        for i in 0..self.cfg.dit_layers {
            let prefix = format!("blocks.{i}");
            if i >= half {
                let skip = &skips[self.cfg.dit_layers - 1 - i];
                x = self.linear(
                    &Tensor::f_cat(&[x, skip.shallow_clone()], -1)?,
                    &format!("{prefix}.skip_proj"),
                )?;
            }
            let ada = self.linear(&cond_g.f_silu()?, &format!("{prefix}.adaln.1"))?;
            let ada = self
                .linear(&ada.f_silu()?, &format!("{prefix}.adaln.3"))?
                .f_unsqueeze(1)?;
            let [s_msa, b_msa, g_msa, s_mlp, b_mlp, g_mlp] = ada.f_chunk(6, -1)?.try_into().unwrap();

            let h = x.f_layer_norm([d], None::<&Tensor>, None::<&Tensor>, 1e-6, true)?
                * (&s_msa + 1.0)
                + b_msa;
            let qkv = self
                .linear_nobias(&h, &format!("{prefix}.qkv"))?
                .f_view([b, t_len, 3, self.cfg.num_heads, head_dim])?
                .f_permute([2, 0, 3, 1, 4])?
                .f_unbind(0)?;
            let q = apply_rope(
                &rms_norm(&qkv[0], self.p(&format!("{prefix}.q_norm.weight"))?, 1e-6)?,
                &cos,
                &sin,
            )?;
            let k = apply_rope(
                &rms_norm(&qkv[1], self.p(&format!("{prefix}.k_norm.weight"))?, 1e-6)?,
                &cos,
                &sin,
            )?;
            let attn = Tensor::f_scaled_dot_product_attention(
                &q,
                &k,
                &qkv[2],
                attn_bias.as_ref(),
                0.0,
                false,
                None,
                false,
            )?
            .f_transpose(1, 2)?
            .f_reshape([b, t_len, d])?;
            // Out-of-place addition is required because `skips` holds `shallow_clone` handles sharing storage with `x`.
            x = &x + &g_msa * self.linear_nobias(&attn, &format!("{prefix}.attn_out"))?;

            let mlp_in = x.f_layer_norm([d], None::<&Tensor>, None::<&Tensor>, 1e-6, true)?
                * (&s_mlp + 1.0)
                + b_mlp;
            let [gate, up] = self
                .linear_nobias(&mlp_in, &format!("{prefix}.mlp.w_gate_up"))?
                .f_chunk(2, -1)?
                .try_into()
                .unwrap();
            let mlp_out =
                self.linear_nobias(&(gate.f_silu()? * up), &format!("{prefix}.mlp.w_down"))?;
            x = &x + &g_mlp * mlp_out;

            if i < half {
                skips.push(x.shallow_clone());
            }
        }
        let x_final_kind = x.kind();

        let f_ada = self.linear(&cond_g.f_silu()?, "final_adaln.1")?;
        let [shift, scale] = self
            .linear(&f_ada.f_silu()?, "final_adaln.3")?
            .f_unsqueeze(1)?
            .f_chunk(2, -1)?
            .try_into()
            .unwrap();
        let norm_x = x.f_layer_norm([d], None::<&Tensor>, None::<&Tensor>, 1e-6, true)?;
        let mut v = self
            .linear(&(norm_x * (&scale + 1.0) + shift), "out_proj")?
            .f_transpose(1, 2)?;
        if let Some(m) = mask {
            v = &v * m.f_unsqueeze(1)?.f_to_kind(x_final_kind)?;
        }
        Ok(v)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        x_t: &Tensor,
        t: &Tensor,
        content_512: &Tensor,
        f0_feats: &Tensor,
        rms_norm: &Tensor,
        spk_id: Option<&Tensor>,
        harm_mel: Option<&Tensor>,
        mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let cond = self.encode_condition(content_512, f0_feats, rms_norm, mask)?;
        self.forward_with_cond(x_t, t, &cond, spk_id, harm_mel, mask)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sample(
        &self,
        content_512: &Tensor,
        f0_feats: &Tensor,
        rms_norm: &Tensor,
        spk_id: Option<&Tensor>,
        harm_mel: Option<&Tensor>,
        mask: Option<&Tensor>,
        steps: usize,
        method: OdeMethod,
        schedule: OdeSchedule,
        seed: Option<i64>,
        cfg_scale: Option<&Tensor>,
        temperature: f64,
        ref_cfm: Option<&Nvc2Cfm>,
        initial_noise: Option<&Tensor>,
    ) -> Result<Tensor> {
        ensure!(steps >= 1, "ODE steps must be positive");
        ensure!(
            temperature.is_finite() && temperature > 0.0,
            "Noise temperature must be finite and positive"
        );

        let cond = self.encode_condition(content_512, f0_feats, rms_norm, mask)?;
        let (b, t_len, _) = cond.size3()?;
        let dev = cond.device();
        let kind = cond.kind();
        let ref_model = ref_cfm.unwrap_or(self);

        let g_tensor = match cfg_scale {
            Some(g) => {
                let gf = g.f_to_device(dev)?.f_to_kind(kind)?;
                if gf.f_ne(0.0)?.f_any()?.f_int64_value(&[])? != 0 {
                    Some(gf)
                } else {
                    None
                }
            }
            None => None,
        };
        let has_cfg = g_tensor.is_some();
        let ref_cond = if has_cfg {
            if ref_cfm.is_none() {
                Some(cond.shallow_clone())
            } else {
                Some(ref_model.encode_condition(content_512, f0_feats, rms_norm, mask)?)
            }
        } else {
            None
        };
        let null_id = if has_cfg {
            Some(Tensor::f_full(
                [b],
                ref_model.cfg.num_speakers,
                (Kind::Int64, dev),
            )?)
        } else {
            None
        };

        let velocity = |state: &Tensor, t_vec: &Tensor| -> Result<Tensor> {
            let v_cond = self.forward_with_cond(state, t_vec, &cond, spk_id, harm_mel, mask)?;
            let (Some(g), Some(rc), Some(nid)) = (&g_tensor, &ref_cond, &null_id) else {
                return Ok(v_cond);
            };
            let v_uncond = ref_model.forward_with_cond(
                state,
                t_vec,
                rc,
                Some(nid),
                harm_mel,
                mask,
            )?;
            Ok(&v_cond + g * (&v_cond - &v_uncond))
        };

        let mut x = match initial_noise {
            Some(noise) => noise.f_to_device(dev)?.f_to_kind(kind)?,
            None => {
                if let Some(s) = seed {
                    tch::manual_seed(s);
                }
                Tensor::f_randn([b, self.cfg.n_mels, t_len], (kind, dev))?
            }
        };
        if (temperature - 1.0).abs() > 1e-12 {
            x = &x * temperature;
        }
        if let Some(m) = mask {
            x = &x * m.f_unsqueeze(1)?.f_to_kind(kind)?;
        }

        let s = Tensor::f_linspace(0.0, 1.0, (steps + 1) as i64, (Kind::Float, dev))?;
        let ts = match schedule {
            OdeSchedule::FineEnd => (s * (0.5 * std::f64::consts::PI)).f_sin()?,
            OdeSchedule::CosEarly => 1.0 - (s * (0.5 * std::f64::consts::PI)).f_cos()?,
            OdeSchedule::Linear => s,
        };
        let ts_vec = Vec::<f32>::try_from(ts.f_to_device(Device::Cpu)?)?;

        for i in 0..steps {
            let t0_val = f64::from(ts_vec[i]);
            let t1_val = f64::from(ts_vec[i + 1]);
            let dt = t1_val - t0_val;
            let t0 = Tensor::f_full([b], t0_val, (Kind::Float, dev))?;
            match method {
                OdeMethod::Euler => {
                    let v0 = velocity(&x, &t0)?;
                    x = &x + dt * v0;
                }
                OdeMethod::Midpoint => {
                    let v0 = velocity(&x, &t0)?;
                    let xm = &x + 0.5 * dt * &v0;
                    let t_mid = Tensor::f_full([b], 0.5 * (t0_val + t1_val), (Kind::Float, dev))?;
                    let vm = velocity(&xm, &t_mid)?;
                    x = &x + dt * vm;
                }
                OdeMethod::Heun => {
                    let v0 = velocity(&x, &t0)?;
                    let t1 = Tensor::f_full([b], t1_val, (Kind::Float, dev))?;
                    let v1 = velocity(&(&x + dt * &v0), &t1)?;
                    x = &x + 0.5 * dt * (&v0 + &v1);
                }
            }
        }
        Ok(x)
    }
}

fn apply_rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let [b, h, t, d_h] = x.size().try_into().map_err(|_| anyhow::anyhow!("rope rank"))?;
    let d_half = d_h / 2;
    let pairs = x.f_view([b, h, t, d_half, 2])?;
    let x1 = pairs.f_select(-1, 0)?;
    let x2 = pairs.f_select(-1, 1)?;
    let c = cos.f_view([1, 1, t, d_half])?;
    let s = sin.f_view([1, 1, t, d_half])?;
    let r1 = &x1 * &c - &x2 * &s;
    let r2 = &x1 * &s + &x2 * &c;
    Ok(Tensor::f_stack(&[r1, r2], -1)?.f_flatten(-2, -1)?)
}

fn ordered_cfm_keys(cfg: &ModelConfig) -> Vec<String> {
    let mut keys = Vec::new();
    for k in [
        "f0_proj.weight",
        "f0_proj.bias",
        "rms_proj.weight",
        "rms_proj.bias",
        "cond_in.weight",
        "cond_in.bias",
    ] {
        keys.push(k.to_owned());
    }
    for i in 0..cfg.convnext_layers {
        let p = format!("cond_blocks.{i}");
        for s in [
            "gamma",
            "dwconv.weight",
            "dwconv.bias",
            "norm.weight",
            "norm.bias",
            "pwconv1.weight",
            "pwconv1.bias",
            "pwconv2.weight",
            "pwconv2.bias",
        ] {
            keys.push(format!("{p}.{s}"));
        }
    }
    for k in [
        "t_embed.mlp.0.weight",
        "t_embed.mlp.0.bias",
        "t_embed.mlp.2.weight",
        "t_embed.mlp.2.bias",
        "spk_emb.weight",
        "spk_proj.0.weight",
        "spk_proj.1.weight",
        "spk_proj.1.bias",
        "in_proj.weight",
        "in_proj.bias",
    ] {
        keys.push(k.to_owned());
    }
    let half = cfg.dit_layers / 2;
    for i in 0..cfg.dit_layers {
        let p = format!("blocks.{i}");
        if i >= half {
            keys.push(format!("{p}.skip_proj.weight"));
            keys.push(format!("{p}.skip_proj.bias"));
        }
        for s in [
            "qkv.weight",
            "q_norm.weight",
            "k_norm.weight",
            "attn_out.weight",
            "mlp.w_gate_up.weight",
            "mlp.w_down.weight",
            "adaln.1.weight",
            "adaln.1.bias",
            "adaln.3.weight",
            "adaln.3.bias",
        ] {
            keys.push(format!("{p}.{s}"));
        }
    }
    for k in [
        "final_adaln.1.weight",
        "final_adaln.1.bias",
        "final_adaln.3.weight",
        "final_adaln.3.bias",
        "out_proj.weight",
        "out_proj.bias",
    ] {
        keys.push(k.to_owned());
    }
    keys
}
