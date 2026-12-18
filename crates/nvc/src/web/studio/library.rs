use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use tempfile::{NamedTempFile, TempDir};

use super::files::{Uploads, filename, unzip};
use crate::catalog::{ModelInfo, Paths};

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(super) enum ImportTarget {
    #[default]
    Voice,
    Pretrain,
}

#[derive(Deserialize)]
pub(super) struct Import {
    url: Option<String>,
    name: Option<String>,
    #[serde(default)]
    target: ImportTarget,
}

pub(super) fn pretrains(paths: &Paths) -> Vec<String> {
    let dir = paths.root.join("assets/pretrained_nvc2");
    let Ok(entries) = fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file()
            && (extension(&p, "pt") || extension(&p, "pth"))
            && let Some(name) = p.file_name().and_then(|s| s.to_str())
        {
            found.push(format!("assets/pretrained_nvc2/{name}"));
        }
    }
    found.sort();
    found
}

pub(super) fn import(
    paths: &Paths,
    request: Import,
    uploads: &Uploads,
    mut report: impl FnMut(&str) -> ControlFlow<()>,
) -> Result<Value> {
    let path = if uploads.files.is_empty() {
        let url = request
            .url
            .as_deref()
            .context("supply a model URL or upload a file")?;
        let payload = uploads.directory.path().join("download");
        let suggested = super::shared_link::download(url, &payload, &mut report)?;
        let requested = request.name.as_deref().filter(|s| !s.is_empty());
        let stem = filename(requested.or(suggested.as_deref()).unwrap_or("model"))?;
        let name = if model_member(stem) || extension(stem, "zip") {
            stem.to_owned()
        } else {
            let suffix = suggested
                .as_deref()
                .map(Path::new)
                .and_then(|p| {
                    if extension(p, "pt") {
                        Some("pt")
                    } else if extension(p, "pth") {
                        Some("pth")
                    } else if extension(p, "zip") {
                        Some("zip")
                    } else {
                        None
                    }
                })
                .unwrap_or_else(|| {
                    if ModelInfo::read(&payload).is_ok() {
                        "pth"
                    } else {
                        "zip"
                    }
                });
            PathBuf::from(format!("{}.{suffix}", stem.display()))
        };
        let path = uploads.directory.path().join(name);
        fs::rename(payload, &path)?;
        path
    } else {
        uploads.one()?.to_owned()
    };
    let stage = TempDir::new_in(uploads.directory.path())?;
    let files = if extension(&path, "zip") {
        unzip(&path, stage.path(), model_member, || {
            check(&mut report, "Extracting models")
        })?
    } else {
        ensure!(model_member(&path), "expected a .zip, .pth or .pt file");
        vec![path]
    };
    ensure!(!files.is_empty(), "archive contains no .pt or .pth checkpoints");
    let target_dir = match request.target {
        ImportTarget::Voice => paths.weights.clone(),
        ImportTarget::Pretrain => paths.root.join("assets/pretrained_nvc2"),
    };
    let mut targets = BTreeSet::new();
    let mut staged = Vec::new();
    for source in files {
        let name = source.file_name().context("missing imported filename")?;
        check(&mut report, &format!("Checking {}", name.to_string_lossy()))?;
        ModelInfo::read(&source).context("expected an NVC v2 model checkpoint (.pt or .pth)")?;
        let output = target_dir.join(name);
        ensure!(
            targets.insert(output.clone()),
            "duplicate imported filename {}",
            name.to_string_lossy()
        );
        staged.push(stage_install(&source, output)?);
    }
    check(&mut report, "Installing models")?;
    Ok(json!({
        "paths": publish(staged)?,
        "models": paths.models()?,
        "nvc2_pretrains": pretrains(paths),
    }))
}

fn extension(path: &Path, wanted: &str) -> bool {
    path.extension()
        .is_some_and(|e| e.eq_ignore_ascii_case(wanted))
}

fn model_member(path: &Path) -> bool {
    extension(path, "pth") || extension(path, "pt")
}

fn stage_install(source: &Path, target: PathBuf) -> Result<(NamedTempFile, PathBuf)> {
    let directory = target.parent().context("model has no directory")?;
    fs::create_dir_all(directory)?;
    ensure!(!target.exists(), "{} already exists", target.display());
    let mut file = NamedTempFile::new_in(directory)?;
    io::copy(&mut File::open(source)?, &mut file)?;
    Ok((file, target))
}

fn publish(files: Vec<(NamedTempFile, PathBuf)>) -> Result<Vec<PathBuf>> {
    let mut installed = Vec::new();
    for (source, path) in files {
        if let Err(error) = source.persist_noclobber(&path) {
            for item in installed {
                let _ = fs::remove_file(item);
            }
            return Err(error).with_context(|| format!("installing {}", path.display()));
        }
        installed.push(path);
    }
    Ok(installed)
}

fn check(report: &mut impl FnMut(&str) -> ControlFlow<()>, message: &str) -> Result<()> {
    ensure!(report(message).is_continue(), "import cancelled");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::write::{Value as CkptValue, write as write_ckpt};
    use tch::{Device, Kind, Tensor};

    #[test]
    fn lists_nvc2_pretrains_sorted_and_filters_extensions() -> Result<()> {
        let root = TempDir::new()?;
        let paths = Paths::new(root.path())?;
        let dir = paths.root.join("assets/pretrained_nvc2");
        fs::create_dir_all(&dir)?;
        File::create(dir.join("zeta.pt"))?;
        File::create(dir.join("alpha.pth"))?;
        File::create(dir.join("ignored.txt"))?;
        assert_eq!(
            pretrains(&paths),
            ["assets/pretrained_nvc2/alpha.pth", "assets/pretrained_nvc2/zeta.pt"]
        );
        Ok(())
    }

    #[test]
    fn imports_valid_nvc2_checkpoint_and_rejects_legacy() -> Result<()> {
        let root = TempDir::new()?;
        let paths = Paths::new(root.path())?;
        let upload_dir = TempDir::new()?;

        let bad = upload_dir.path().join("legacy.pth");
        let bad_ckpt = CkptValue::Dict(vec![(
            "weight".into(),
            CkptValue::Dict(vec![(
                "emb_g.weight".into(),
                CkptValue::Tensor(Tensor::zeros([1, 256], (Kind::Float, Device::Cpu))),
            )]),
        )]);
        write_ckpt(&bad, &bad_ckpt, false)?;
        let uploads = Uploads {
            directory: TempDir::new()?,
            files: vec![bad],
        };
        let res = import(
            &paths,
            Import {
                url: None,
                name: None,
                target: ImportTarget::Voice,
            },
            &uploads,
            |_| ControlFlow::Continue(()),
        );
        assert!(res.is_err());

        let good_dir = TempDir::new()?;
        let good = good_dir.path().join("artist.pt");
        let ckpt = CkptValue::Dict(vec![
            (
                "cfm".into(),
                CkptValue::Dict(vec![(
                    "spk_emb.weight".into(),
                    CkptValue::Tensor(Tensor::zeros([2, 192], (Kind::Float, Device::Cpu))),
                )]),
            ),
            ("bottleneck".into(), CkptValue::Dict(vec![])),
            (
                "model_cfg".into(),
                CkptValue::Dict(vec![("num_speakers".into(), CkptValue::Meta(json!(1)))]),
            ),
            (
                "audio_cfg".into(),
                CkptValue::Dict(vec![("sr".into(), CkptValue::Meta(json!(44_100)))]),
            ),
        ]);
        write_ckpt(&good, &ckpt, false)?;
        let uploads = Uploads {
            directory: good_dir,
            files: vec![good],
        };
        let value = import(
            &paths,
            Import {
                url: None,
                name: None,
                target: ImportTarget::Pretrain,
            },
            &uploads,
            |_| ControlFlow::Continue(()),
        )?;
        assert_eq!(value["nvc2_pretrains"], json!(["assets/pretrained_nvc2/artist.pt"]));
        assert!(paths.root.join("assets/pretrained_nvc2/artist.pt").is_file());
        Ok(())
    }
}
