//! NVC v2 Conditional Flow Matching RoPE UViT-DiT with harmonic comb and native CFG.

use std::collections::HashMap;

use anyhow::{Result, ensure};
use tch::{Device, Kind, Tensor};

use super::bottleneck::rms_norm;
use super::config::{CfgMode, ModelConfig, OdeMethod, OdeSchedule};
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
    /// Replaces multi-speaker embeddings with `[medoid(real_speakers), null_speaker_token]`
    /// (or bakes `TimbrePerceiver` artist tokens into `baked_timbre_tokens` when `use_timbre_perceiver` is enabled)
    /// and marks every parameter leaf `requires_grad(true)`.
    pub fn from_pretrain_for_finetune(
        pretrain_weights: Weights,
        pre_cfg: &ModelConfig,
        device: Device,
    ) -> Result<Self> {
        Self::from_pretrain_for_finetune_with_artist(pretrain_weights, pre_cfg, device, None)
    }

    pub fn from_pretrain_for_finetune_with_artist(
        mut pretrain_weights: Weights,
        pre_cfg: &ModelConfig,
        device: Device,
        artist_mels: Option<(&Tensor, Option<&Tensor>)>,
    ) -> Result<Self> {
        if pre_cfg.use_timbre_perceiver {
            let mut pre_map = HashMap::new();
            for key in ordered_cfm_keys(pre_cfg) {
                pre_map.insert(key.clone(), pretrain_weights.get(&key)?.shallow_clone());
            }
            let pre_cfm = Self::from_weights(Weights::new(pre_map), pre_cfg.clone(), device)?;
            let baked = tch::no_grad(|| -> Result<Tensor> {
                let null_tok = pre_cfm.p("null_timbre_tokens")?.f_to_kind(Kind::Float)?;
                let artist_tok = if let Some((mel_ref, ref_mask)) = artist_mels {
                    let toks = pre_cfm
                        .timbre_perceiver_forward(
                            &mel_ref.f_to_device(device)?.f_to_kind(Kind::Float)?,
                            ref_mask
                                .map(|m| m.f_to_device(device))
                                .transpose()?
                                .as_ref(),
                        )?
                        .f_to_kind(Kind::Float)?;
                    toks.f_mean_dim(&[0_i64][..], true, Kind::Float)?
                } else {
                    null_tok.shallow_clone()
                };
                Ok(Tensor::f_cat(&[artist_tok, null_tok], 0)?.f_contiguous()?)
            })?;

            let mut ft_cfg = pre_cfg.clone();
            ft_cfg.num_speakers = 1;
            ft_cfg.use_timbre_perceiver = false;
            ft_cfg.use_baked_timbre_tokens = true;
            ft_cfg.use_timbre_xattn = true;

            pretrain_weights.move_to(device, Kind::Float)?;
            let baked = baked.f_to_device(device)?;
            let keys = ordered_cfm_keys(&ft_cfg);
            let mut params = Vec::with_capacity(keys.len());
            let mut index = HashMap::with_capacity(keys.len());
            for key in keys {
                let base = if key == "baked_timbre_tokens" {
                    baked.shallow_clone()
                } else {
                    pretrain_weights.get(&key)?.shallow_clone()
                };
                let leaf = base.f_detach_copy()?.f_set_requires_grad(true)?;
                let idx = params.len();
                params.push((key.clone(), leaf));
                index.insert(key, idx);
            }
            return Self::build(ft_cfg, params, index, device);
        }

        let pre_spk = pretrain_weights.get("spk_emb.weight")?.f_to_kind(Kind::Float)?;
        let rows = pre_spk.size()[0];
        let n_spk = pre_cfg.num_speakers;
        ensure!(
            rows > n_spk,
            "pretrain spk_emb rows ({rows}) < num_speakers + 1 ({})",
            n_spk + 1
        );
        let ft_spk = tch::no_grad(|| -> Result<Tensor> {
            let real_spk = pre_spk.f_narrow(0, 0, n_spk)?.f_to_kind(Kind::Float)?;
            let spk_norm_w = pretrain_weights.get("spk_proj.0.weight")?.f_to_kind(Kind::Float)?;
            let spk_lin_w = pretrain_weights.get("spk_proj.1.weight")?.f_to_kind(Kind::Float)?;
            let spk_lin_b = pretrain_weights.get("spk_proj.1.bias")?.f_to_kind(Kind::Float)?;
            let h_real = rms_norm(&real_spk, &spk_norm_w, 1e-6)?.f_linear(&spk_lin_w, Some(&spk_lin_b))?;
            let h_mean = h_real.f_mean_dim(&[0_i64][..], true, Kind::Float)?;
            let dist_sq = (h_real - h_mean)
                .f_square()?
                .f_sum_dim_intlist(&[1_i64][..], false, Kind::Float)?;
            let medoid_idx = dist_sq.f_argmin(0, false)?.int64_value(&[]);
            let init_spk = real_spk.f_narrow(0, medoid_idx, 1)?;
            let null_spk = pre_spk.f_narrow(0, n_spk, 1)?.f_to_kind(Kind::Float)?;
            Ok(Tensor::f_cat(&[init_spk, null_spk], 0)?.f_contiguous()?)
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
        let w0 = self.p("t_embed.mlp.0.weight")?;
        let emb = Tensor::f_cat(&[args.f_cos()?, args.f_sin()?], -1)?.f_to_kind(w0.kind())?;
        let h = self.linear(&emb, "t_embed.mlp.0")?.f_silu()?;
        self.linear(&h, "t_embed.mlp.2")
    }

    pub fn timbre_perceiver_forward(
        &self,
        mel_ref: &Tensor,
        ref_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let b = mel_ref.size()[0];
        let d = self.cfg.model_dim;
        let head_dim = d / self.cfg.num_heads;
        let c1_w = self.p("timbre_perceiver.conv1.weight")?;
        let c1_b = self.p("timbre_perceiver.conv1.bias")?;
        let mut h = mel_ref
            .f_conv1d(c1_w, Some(c1_b), [1], [1], [1], 1)?
            .f_silu()?;
        if let Some(m) = ref_mask {
            let h_kind = h.kind();
            h = &h * m.f_unsqueeze(1)?.f_to_kind(h_kind)?;
        }
        let c2_w = self.p("timbre_perceiver.conv2.weight")?;
        let c2_b = self.p("timbre_perceiver.conv2.bias")?;
        h = h.f_conv1d(c2_w, Some(c2_b), [2], [1], [1], 1)?;
        let kv = rms_norm(
            &h.f_transpose(1, 2)?,
            self.p("timbre_perceiver.in_norm.weight")?,
            1e-6,
        )?;
        let t_half = kv.size()[1];
        let kv_kind = kv.kind();
        let kv_bias = match ref_mask {
            None => None,
            Some(m) => {
                let m_f = m
                    .f_to_kind(Kind::Float)?
                    .f_unsqueeze(1)?
                    .f_max_pool1d([2], [2], [0], [1], true)?
                    .f_squeeze_dim(1)?;
                let mut km = m_f.f_narrow(1, 0, t_half)?.f_gt(0.5)?;
                let empty = km.f_any_dim(1, true)?.f_logical_not()?;
                let first_col = Tensor::f_zeros_like(&km)?;
                let _ = first_col.f_narrow(1, 0, 1)?.f_copy_(&empty)?;
                km = km.f_logical_or(&first_col)?;
                let neg_inf = match kv_kind {
                    Kind::Half => -65504.0,
                    _ => f64::NEG_INFINITY,
                };
                Some(
                    Tensor::f_zeros([b, 1, 1, t_half], (kv_kind, kv.device()))?.f_masked_fill(
                        &km.f_unsqueeze(1)?.f_unsqueeze(1)?.f_logical_not()?,
                        neg_inf,
                    )?,
                )
            }
        };

        let mut latents = self
            .p("timbre_perceiver.latents")?
            .f_expand([b, -1, -1], false)?
            .f_to_kind(kv_kind)?;
        let k_len = latents.size()[1];

        for li in 0..2 {
            let pfx = format!("timbre_perceiver.layers.{li}");
            let q_in = rms_norm(&latents, self.p(&format!("{pfx}.norm_q.weight"))?, 1e-6)?;
            let kv_in = rms_norm(&kv, self.p(&format!("{pfx}.norm_kv.weight"))?, 1e-6)?;
            let q_raw = self
                .linear_nobias(&q_in, &format!("{pfx}.q_proj"))?
                .f_view([b, k_len, self.cfg.num_heads, head_dim])?
                .f_transpose(1, 2)?;
            let q = rms_norm(&q_raw, self.p(&format!("{pfx}.q_norm.weight"))?, 1e-6)?;
            let kv_proj = self
                .linear_nobias(&kv_in, &format!("{pfx}.kv_proj"))?
                .f_view([b, t_half, 2, self.cfg.num_heads, head_dim])?
                .f_permute([2, 0, 3, 1, 4])?
                .f_unbind(0)?;
            let k = rms_norm(&kv_proj[0], self.p(&format!("{pfx}.k_norm.weight"))?, 1e-6)?;
            let attn = Tensor::f_scaled_dot_product_attention(
                &q,
                &k,
                &kv_proj[1],
                kv_bias.as_ref(),
                0.0,
                false,
                None,
                false,
            )?
            .f_transpose(1, 2)?
            .f_reshape([b, k_len, d])?;
            latents = &latents + self.linear_nobias(&attn, &format!("{pfx}.out_proj"))?;
            let ffn_in = rms_norm(&latents, self.p(&format!("{pfx}.norm_ffn.weight"))?, 1e-6)?;
            let [gate, up] = self
                .linear_nobias(&ffn_in, &format!("{pfx}.ffn.w_gate_up"))?
                .f_chunk(2, -1)?
                .try_into()
                .unwrap();
            let ffn_out =
                self.linear_nobias(&(gate.f_silu()? * up), &format!("{pfx}.ffn.w_down"))?;
            latents = &latents + ffn_out;
        }
        rms_norm(&latents, self.p("timbre_perceiver.out_norm.weight")?, 1e-6)
    }

    fn resolve_speaker(
        &self,
        b: i64,
        kind: Kind,
        spk_id: Option<&Tensor>,
        mel_ref: Option<&Tensor>,
        ref_mask: Option<&Tensor>,
        timbre_tokens_override: Option<&Tensor>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        if self.cfg.use_timbre_perceiver {
            let toks = if let Some(ov) = timbre_tokens_override {
                let t = ov.f_to_kind(kind)?;
                if t.size()[0] == 1 && b > 1 {
                    t.f_expand([b, -1, -1], false)?
                } else {
                    t
                }
            } else if let Some(mr) = mel_ref {
                self.timbre_perceiver_forward(&mr.f_to_kind(kind)?, ref_mask)?
            } else {
                self.p("null_timbre_tokens")?
                    .f_expand([b, -1, -1], false)?
                    .f_to_kind(kind)?
            };
            let mean_tok = toks.f_mean_dim(&[1_i64][..], false, kind)?;
            let spk_h = self.linear(
                &rms_norm(&mean_tok, self.p("spk_proj.0.weight")?, 1e-6)?,
                "spk_proj.1",
            )?;
            return Ok((spk_h, Some(toks)));
        }

        if self.cfg.use_baked_timbre_tokens {
            let toks = if let Some(ov) = timbre_tokens_override {
                let t = ov.f_to_kind(kind)?;
                if t.size()[0] == 1 && b > 1 {
                    t.f_expand([b, -1, -1], false)?
                } else {
                    t
                }
            } else {
                let table = self.p("baked_timbre_tokens")?;
                let dev = table.device();
                let idx = match spk_id {
                    None => Tensor::f_full([b], self.cfg.num_speakers, (Kind::Int64, dev))?,
                    Some(ids) => ids.f_to_device(dev)?,
                };
                table.f_index_select(0, &idx)?.f_to_kind(kind)?
            };
            let mean_tok = toks.f_mean_dim(&[1_i64][..], false, kind)?;
            let spk_h = self.linear(
                &rms_norm(&mean_tok, self.p("spk_proj.0.weight")?, 1e-6)?,
                "spk_proj.1",
            )?;
            return Ok((spk_h, Some(toks)));
        }

        let spk_w = self.p("spk_emb.weight")?;
        let speaker = match spk_id {
            None => spk_w
                .f_narrow(0, self.cfg.num_speakers, 1)?
                .f_expand([b, spk_w.size()[1]], false)?,
            Some(ids) => spk_w.f_index_select(0, &ids.f_to_device(spk_w.device())?)?,
        };
        let spk_h = self.linear(
            &rms_norm(&speaker, self.p("spk_proj.0.weight")?, 1e-6)?,
            "spk_proj.1",
        )?;
        let timbre_kv = if self.cfg.use_timbre_xattn {
            let raw = self.linear(
                &rms_norm(&speaker, self.p("spk_to_tokens.0.weight")?, 1e-6)?,
                "spk_to_tokens.1",
            )?;
            let raw_tok = raw.f_view([b, self.cfg.timbre_tokens, self.cfg.model_dim])?;
            Some(rms_norm(
                &raw_tok,
                self.p("timbre_token_norm.weight")?,
                1e-6,
            )?)
        } else {
            None
        };
        Ok((spk_h, timbre_kv))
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
        self.forward_with_cond_full(x_t, t, cond, spk_id, harm_mel, mask, None, None, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_cond_full(
        &self,
        x_t: &Tensor,
        t: &Tensor,
        cond: &Tensor,
        spk_id: Option<&Tensor>,
        harm_mel: Option<&Tensor>,
        mask: Option<&Tensor>,
        mel_ref: Option<&Tensor>,
        ref_mask: Option<&Tensor>,
        timbre_tokens_override: Option<&Tensor>,
    ) -> Result<Tensor> {
        let b = x_t.size()[0];
        let (spk_h, timbre_kv) = self.resolve_speaker(
            b,
            cond.kind(),
            spk_id,
            mel_ref,
            ref_mask,
            timbre_tokens_override,
        )?;
        let cond_eff = if self.cfg.use_cond_film {
            let [s_c, b_c]: [Tensor; 2] = self
                .linear(&spk_h.f_silu()?, "cond_spk_film.1")?
                .f_unsqueeze(1)?
                .f_chunk(2, -1)?
                .try_into()
                .unwrap();
            let cond_kind = cond.kind();
            let mut modulated =
                cond * (&s_c.f_to_kind(cond_kind)? + 1.0) + b_c.f_to_kind(cond_kind)?;
            if let Some(m) = mask {
                let mod_kind = modulated.kind();
                modulated = modulated * m.f_unsqueeze(-1)?.f_to_kind(mod_kind)?;
            }
            modulated
        } else {
            cond.shallow_clone()
        };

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
                    cond_eff,
                ],
                -1,
            )?
        } else {
            Tensor::f_cat(&[x_t.f_transpose(1, 2)?, cond_eff], -1)?
        };
        let mut x = self.linear(&x_in, "in_proj")?;
        let (_, t_len, d) = x.size3()?;
        let x_kind = x.kind();
        let t_h = self.timestep_embed(t)?;
        let cond_g = if self.cfg.use_decoupled_adaln {
            let t_norm = rms_norm(&t_h, self.p("t_cond_norm.weight")?, 1e-6)?;
            let s_norm = rms_norm(&spk_h, self.p("spk_cond_norm.weight")?, 1e-6)?;
            (t_norm + s_norm).f_to_kind(x_kind)?
        } else {
            (t_h + spk_h).f_to_kind(x_kind)?
        };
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
            let block_xattn = self.cfg.block_has_xattn(i);
            let (s_msa, b_msa, g_msa, g_ca, s_mlp, b_mlp, g_mlp) = if block_xattn {
                let [s_m, b_m, g_m, gc, s_p, b_p, g_p] = ada.f_chunk(7, -1)?.try_into().unwrap();
                (s_m, b_m, g_m, Some(gc), s_p, b_p, g_p)
            } else {
                let [s_m, b_m, g_m, s_p, b_p, g_p] = ada.f_chunk(6, -1)?.try_into().unwrap();
                (s_m, b_m, g_m, None, s_p, b_p, g_p)
            };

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

            if let (true, Some(tkv), Some(gc)) = (block_xattn, timbre_kv.as_ref(), g_ca.as_ref()) {
                let k_len = tkv.size()[1];
                let h_ca = x.f_layer_norm([d], None::<&Tensor>, None::<&Tensor>, 1e-6, true)?;
                let q_ca_raw = self
                    .linear_nobias(&h_ca, &format!("{prefix}.ca_q"))?
                    .f_view([b, t_len, self.cfg.num_heads, head_dim])?
                    .f_transpose(1, 2)?;
                let q_ca = rms_norm(
                    &q_ca_raw,
                    self.p(&format!("{prefix}.ca_q_norm.weight"))?,
                    1e-6,
                )?;
                let kv_ca = self
                    .linear_nobias(&tkv.f_to_kind(h_ca.kind())?, &format!("{prefix}.ca_kv"))?
                    .f_view([b, k_len, 2, self.cfg.num_heads, head_dim])?
                    .f_permute([2, 0, 3, 1, 4])?
                    .f_unbind(0)?;
                let k_ca = rms_norm(
                    &kv_ca[0],
                    self.p(&format!("{prefix}.ca_k_norm.weight"))?,
                    1e-6,
                )?;
                let ca = Tensor::f_scaled_dot_product_attention(
                    &q_ca,
                    &k_ca,
                    &kv_ca[1],
                    None::<&Tensor>,
                    0.0,
                    false,
                    None,
                    false,
                )?
                .f_transpose(1, 2)?
                .f_reshape([b, t_len, d])?;
                x = &x + gc * self.linear_nobias(&ca, &format!("{prefix}.ca_out"))?;
            }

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
        self.sample_full(
            content_512,
            f0_feats,
            rms_norm,
            spk_id,
            harm_mel,
            mask,
            steps,
            method,
            schedule,
            seed,
            cfg_scale,
            CfgMode::Std,
            0.0,
            temperature,
            ref_cfm,
            initial_noise,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sample_full(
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
        cfg_mode: CfgMode,
        apg_eta: f64,
        temperature: f64,
        ref_cfm: Option<&Nvc2Cfm>,
        initial_noise: Option<&Tensor>,
        mel_ref: Option<&Tensor>,
        ref_mask: Option<&Tensor>,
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
        let cached_tok = if self.cfg.use_timbre_perceiver {
            match mel_ref {
                Some(mr) => Some(self.timbre_perceiver_forward(&mr.f_to_kind(kind)?, ref_mask)?),
                None => None,
            }
        } else {
            None
        };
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
        let null_id = if has_cfg && !ref_model.cfg.use_timbre_perceiver {
            Some(Tensor::f_full(
                [b],
                ref_model.cfg.num_speakers,
                (Kind::Int64, dev),
            )?)
        } else {
            None
        };

        let velocity = |state: &Tensor, t_vec: &Tensor| -> Result<Tensor> {
            let v_cond = self.forward_with_cond_full(
                state,
                t_vec,
                &cond,
                spk_id,
                harm_mel,
                mask,
                None,
                None,
                cached_tok.as_ref(),
            )?;
            let (Some(g), Some(rc)) = (&g_tensor, &ref_cond) else {
                return Ok(v_cond);
            };
            let v_uncond = ref_model.forward_with_cond_full(
                state,
                t_vec,
                rc,
                null_id.as_ref(),
                harm_mel,
                mask,
                None,
                None,
                None,
            )?;
            match cfg_mode {
                CfgMode::Std => Ok(&v_cond + g * (&v_cond - &v_uncond)),
                CfgMode::Apg => {
                    let vc_f = v_cond.f_to_kind(Kind::Float)?;
                    let diff = (&v_cond - &v_uncond).f_to_kind(Kind::Float)?;
                    let dot = (&diff * &vc_f).f_sum_dim_intlist(&[1_i64][..], true, Kind::Float)?;
                    let vc_sq = vc_f
                        .f_square()?
                        .f_sum_dim_intlist(&[1_i64][..], true, Kind::Float)?
                        .f_clamp_min(1e-8)?;
                    let d_par = (dot / vc_sq) * &vc_f;
                    let d_ort = diff - &d_par;
                    let g_f = g.f_to_kind(Kind::Float)?;
                    let out = vc_f + g_f * (apg_eta * d_par + d_ort);
                    Ok(out.f_to_kind(v_cond.kind())?)
                }
            }
        };

        let mut x = match initial_noise {
            Some(noise) => {
                let expected = [b, self.cfg.n_mels, t_len];
                ensure!(
                    noise.size() == expected,
                    "initial_noise shape {:?} != expected {:?}",
                    noise.size(),
                    expected
                );
                let mut out = Tensor::f_empty(expected, (kind, dev))?;
                let _ = out.f_copy_(&noise.f_to_device(dev)?.f_to_kind(kind)?);
                out
            }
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
    ] {
        keys.push(k.to_owned());
    }
    if cfg.use_decoupled_adaln {
        keys.push("t_cond_norm.weight".to_owned());
        keys.push("spk_cond_norm.weight".to_owned());
    }
    if cfg.use_timbre_perceiver {
        keys.push("null_timbre_tokens".to_owned());
        keys.push("timbre_perceiver.latents".to_owned());
        for k in [
            "timbre_perceiver.conv1.weight",
            "timbre_perceiver.conv1.bias",
            "timbre_perceiver.conv2.weight",
            "timbre_perceiver.conv2.bias",
            "timbre_perceiver.in_norm.weight",
        ] {
            keys.push(k.to_owned());
        }
        for li in 0..2 {
            let p = format!("timbre_perceiver.layers.{li}");
            for s in [
                "norm_q.weight",
                "norm_kv.weight",
                "q_proj.weight",
                "kv_proj.weight",
                "q_norm.weight",
                "k_norm.weight",
                "out_proj.weight",
                "norm_ffn.weight",
                "ffn.w_gate_up.weight",
                "ffn.w_down.weight",
            ] {
                keys.push(format!("{p}.{s}"));
            }
        }
        keys.push("timbre_perceiver.out_norm.weight".to_owned());
    } else if cfg.use_baked_timbre_tokens {
        keys.push("baked_timbre_tokens".to_owned());
    } else {
        keys.push("spk_emb.weight".to_owned());
        if cfg.use_timbre_xattn {
            keys.push("spk_to_tokens.0.weight".to_owned());
            keys.push("spk_to_tokens.1.weight".to_owned());
            keys.push("spk_to_tokens.1.bias".to_owned());
            keys.push("timbre_token_norm.weight".to_owned());
        }
    }
    for k in [
        "spk_proj.0.weight",
        "spk_proj.1.weight",
        "spk_proj.1.bias",
    ] {
        keys.push(k.to_owned());
    }
    if cfg.use_cond_film {
        keys.push("cond_spk_film.1.weight".to_owned());
        keys.push("cond_spk_film.1.bias".to_owned());
    }
    for k in ["in_proj.weight", "in_proj.bias"] {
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
        ] {
            keys.push(format!("{p}.{s}"));
        }
        if cfg.block_has_xattn(i) {
            for s in [
                "ca_q.weight",
                "ca_kv.weight",
                "ca_q_norm.weight",
                "ca_k_norm.weight",
                "ca_out.weight",
            ] {
                keys.push(format!("{p}.{s}"));
            }
        }
        for s in [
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
