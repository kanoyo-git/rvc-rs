use std::fs::File;
use std::path::Path;

use anyhow::{Context, Result};
use tch::{Device, Tensor};

use super::weights::Weights;

/// Runs the first `layers` HuBERT encoder layers on `[batch, 1, samples]` audio.
///
/// `tap` receives each layer's `[batch, frames, 768]` output (zero-based layer index).
pub(super) fn encode(
    w: &Weights,
    mut x: Tensor,
    layers: usize,
    mut tap: impl FnMut(usize, &Tensor) -> Result<()>,
) -> Result<Tensor> {
    for (i, stride) in [5, 2, 2, 2, 2, 2, 2].into_iter().enumerate() {
        let layer = format!("feature_extractor.conv_layers.{i}");
        x = w.conv(&x, &format!("{layer}.conv"), stride, 0, 1, 1)?;
        if i == 0 {
            let name = format!("{layer}.layer_norm");
            x = x.f_group_norm(
                x.size()[1],
                Some(w.get(&format!("{name}.weight"))?),
                Some(w.get(&format!("{name}.bias"))?),
                1e-5,
                true,
            )?;
        }
        x = x.gelu("none");
    }
    x = w.norm(&x.transpose(1, 2), "feature_projection.layer_norm", 1e-5)?;
    x = w.linear(&x, "feature_projection.projection")?;
    let positions = w.conv(
        &x.transpose(1, 2),
        "encoder.pos_conv_embed.conv",
        1,
        64,
        1,
        16,
    )?;
    let positions = positions
        .narrow(2, 0, x.size()[1])
        .transpose(1, 2)
        .gelu("none");
    x = w.norm(&(x + positions), "encoder.layer_norm", 1e-5)?;
    let batch = x.size()[0];
    for i in 0..layers {
        let layer = format!("encoder.layers.{i}");
        let prefix = format!("{layer}.attention");
        let projections = w
            .linear(&x, &format!("{prefix}.qkv_proj"))?
            .f_view([batch, x.size()[1], 3, 12, 64])?
            .f_permute([2, 0, 3, 1, 4])?;
        let qkv = projections.f_unbind(0)?;
        let attn = Tensor::f_scaled_dot_product_attention(
            &qkv[0],
            &qkv[1],
            &qkv[2],
            None::<&Tensor>,
            0.0,
            false,
            None,
            false,
        )?
        .transpose(1, 2)
        .reshape([batch, -1, 768]);
        let attn = w.linear(&attn, &format!("{prefix}.out_proj"))?;
        x = w.norm(&(x + attn), &format!("{layer}.layer_norm"), 1e-5)?;
        let hidden = w
            .linear(&x, &format!("{layer}.feed_forward.intermediate_dense"))?
            .gelu("none");
        let hidden = w.linear(&hidden, &format!("{layer}.feed_forward.output_dense"))?;
        x = w.norm(&(x + hidden), &format!("{layer}.final_layer_norm"), 1e-5)?;
        tap(i, &x)?;
    }
    Ok(x)
}

pub(super) fn needs_normalization(directory: &Path) -> Result<bool> {
    let path = directory.join("preprocessor_config.json");
    match File::open(&path) {
        Ok(file) => {
            let config: serde_json::Value = serde_json::from_reader(file)
                .with_context(|| format!("reading {}", path.display()))?;
            Ok(config["do_normalize"].as_bool().unwrap_or(false))
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error).with_context(|| format!("opening {}", path.display())),
    }
}

// The project's ContentVec checkpoint is a 12-layer HuBERT Base.
pub(super) fn load_weights(checkpoint: &Path) -> Result<Weights> {
    let mut weights = if checkpoint
        .extension()
        .is_some_and(|ext| ext == "safetensors")
    {
        Weights::new(
            Tensor::read_safetensors(checkpoint)?
                .into_iter()
                .map(|(name, tensor)| {
                    (
                        name.strip_prefix("hubert.")
                            .or_else(|| name.strip_prefix("wav2vec2."))
                            .map(str::to_owned)
                            .unwrap_or(name),
                        tensor,
                    )
                })
                .collect(),
        )
    } else {
        Weights::load(checkpoint, None, Device::Cpu)?
    };
    weights.remove_weight_norm(2)?;
    let mut layer = 0;
    while weights.contains(&format!("encoder.layers.{layer}.attention.q_proj.weight")) {
        weights.pack_attention(&format!("encoder.layers.{layer}.attention"))?;
        layer += 1;
    }
    Ok(weights)
}
