//! Synthesizer templates: the two networks of one architecture with every voice parameter left
//! out, written by `tools/py/export_template.py`. A template folder holds `acoustic.onnx`,
//! `vocoder.onnx` and `template.json`; each model's parameters are initializers whose data is
//! external, in a weights file that does not exist on disk: [`ModelLayout::fill`] builds it in
//! memory from a voice, and the session is given those bytes under that file name.

use crate::{architecture::Architecture, checkpoint::{Checkpoint, DType}};
use anyhow::{Context, Result, bail, ensure};
use half::f16;
use serde_json::Value;
use std::path::{Path, PathBuf};

/// Element type of a parameter in a template.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotType {
    F16,
    F32,
}

impl SlotType {
    fn size(self) -> usize {
        match self {
            SlotType::F16 => 2,
            SlotType::F32 => 4,
        }
    }
}

/// One parameter of a model: where the checkpoint's tensor `key` goes in the weights file.
#[derive(Clone, Debug)]
pub struct Slot {
    /// Initializer name in the graph.
    pub name: String,
    /// State-dict key in the voice (weight-normalised layers fold `<key>_g` and `<key>_v`).
    pub key: String,
    pub dtype: SlotType,
    pub shape: Vec<usize>,
    pub offset: usize,
    pub length: usize,
}

/// One model of a template and the layout of its weights file.
#[derive(Clone, Debug)]
pub struct ModelLayout {
    /// The graph, a file in the template folder.
    pub file: String,
    /// The name the graph gives its weights file.
    pub weights: String,
    /// Bytes of the weights file.
    pub size: usize,
    pub slots: Vec<Slot>,
}

impl ModelLayout {
    /// The weights file for `voice`: every parameter as RVC holds it for inference (the model is
    /// halved, then weight norm folded), converted to the slot's type.
    pub fn fill(&self, voice: &Checkpoint) -> Result<Vec<u8>> {
        let mut out = vec![0u8; self.size];
        // Only independent ranges can be filled concurrently. Preserve serial
        // behavior for small/custom layouts, including unsorted slots.
        let ordered = self.slots.windows(2).all(|pair| {
            pair[0].offset.saturating_add(pair[0].length) <= pair[1].offset
        });
        let workers = std::thread::available_parallelism().map_or(1, |n| n.get().min(6));
        if workers == 1 || !ordered || self.size < 4 * 1024 * 1024 {
            Self::fill_range(&self.slots, voice, 0, &mut out)?;
            return Ok(out);
        }

        // Split only on tensor boundaries. No worker may touch another
        // worker's bytes, and each normalization keeps its original sum order.
        std::thread::scope(|scope| -> Result<()> {
            let mut jobs = Vec::new();
            let mut rest = out.as_mut_slice();
            let mut remaining = self.slots.as_slice();
            let mut start = 0;
            let span = self.size.div_ceil(workers);
            while remaining.len() > 1 {
                let cut = remaining.partition_point(|slot| slot.offset < start + span);
                if cut == 0 || cut == remaining.len() { break; }
                let end = remaining[cut].offset;
                ensure!(end <= self.size, "slot outside the weights file");
                let (chunk, tail) = rest.split_at_mut(end - start);
                let (group, next) = remaining.split_at(cut);
                jobs.push(scope.spawn(move || Self::fill_range(group, voice, start, chunk)));
                remaining = next;
                start = end;
                rest = tail;
            }
            Self::fill_range(remaining, voice, start, rest)?;
            for job in jobs {
                job.join().map_err(|_| anyhow::anyhow!("weight preparation thread failed"))??;
            }
            Ok(())
        })?;
        Ok(out)
    }

    fn fill_range(slots: &[Slot], voice: &Checkpoint, base: usize, out: &mut [u8]) -> Result<()> {
        for slot in slots {
            let folded;
            let tensor = if let Some(t) = voice.weights.get(&slot.key) {
                t
            } else {
                folded = voice.weight(&slot.key).with_context(|| format!("parameter {}", slot.name))?;
                &folded
            };
            let numel: usize = slot.shape.iter().product();
            ensure!(tensor.numel() == numel, "{}: the voice has {:?}, the template {:?}", slot.key, tensor.shape, slot.shape);
            ensure!(
                tensor.shape.len() != slot.shape.len() || tensor.shape == slot.shape,
                "{}: the voice has {:?}, the template {:?}",
                slot.key,
                tensor.shape,
                slot.shape
            );
            ensure!(slot.length == numel * slot.dtype.size(), "{}: slot length {} for {numel} values", slot.name, slot.length);
            let offset = slot.offset.checked_sub(base).context("invalid slot start")?;
            let end = offset.checked_add(slot.length).filter(|&e| e <= out.len()).context("slot outside the weights file")?;
            let dst = &mut out[offset..end];
            if tensor.dtype == DType::F16 && slot.dtype == SlotType::F16 {
                ensure!(tensor.data.len() == dst.len(), "invalid FP16 tensor size for {}", slot.key);
                dst.copy_from_slice(&tensor.data);
                continue;
            }
            let values = tensor.to_f16()?;
            match slot.dtype {
                SlotType::F16 => dst.chunks_exact_mut(2).zip(&values).for_each(|(d, v)| d.copy_from_slice(&v.to_le_bytes())),
                SlotType::F32 => dst.chunks_exact_mut(4).zip(&values).for_each(|(d, v)| d.copy_from_slice(&v.to_f32().to_le_bytes())),
            }
        }
        Ok(())
    }

    fn parse(v: &Value) -> Result<Self> {
        let text = |v: &Value, key: &str| -> Result<String> { Ok(v[key].as_str().with_context(|| format!("no string {key:?}"))?.to_string()) };
        let uint = |v: &Value, key: &str| -> Result<usize> { Ok(v[key].as_u64().with_context(|| format!("no whole number {key:?}"))? as usize) };
        let slots = v["tensors"]
            .as_array()
            .context("no \"tensors\" list")?
            .iter()
            .map(|t| {
                Ok(Slot {
                    name: text(t, "name")?,
                    key: text(t, "key")?,
                    dtype: match t["dtype"].as_str() {
                        Some("f16") => SlotType::F16,
                        Some("f32") => SlotType::F32,
                        other => bail!("unsupported parameter type {other:?}"),
                    },
                    shape: t["shape"]
                        .as_array()
                        .context("no \"shape\"")?
                        .iter()
                        .map(|d| d.as_u64().map(|d| d as usize).context("shape entry is not a whole number"))
                        .collect::<Result<_>>()?,
                    offset: uint(t, "offset")?,
                    length: uint(t, "length")?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self { file: text(v, "file")?, weights: text(v, "weights")?, size: uint(v, "size")?, slots })
    }
}

/// A template folder and what its `template.json` says.
#[derive(Clone, Debug)]
pub struct Template {
    pub dir: PathBuf,
    /// [`Architecture::graph_key`] of the voices it takes.
    pub graph_key: String,
    pub version: String,
    pub f0: bool,
    pub upp: usize,
    pub phone_dim: usize,
    pub inter_channels: usize,
    pub gin_channels: usize,
    /// `GeneratorNSF.offline_center_halo` (`None`: no centre-only vocoding).
    pub center_halo: Option<usize>,
    /// `SineGen`'s constants (voices with pitch).
    pub sine_amp: Option<f32>,
    pub noise_std: Option<f32>,
    pub acoustic: ModelLayout,
    pub vocoder: ModelLayout,
}

impl Template {
    pub fn read(dir: &Path) -> Result<Self> {
        let path = dir.join("template.json");
        let text = std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        Self::parse(dir, &text).with_context(|| format!("parsing {}", path.display()))
    }

    fn parse(dir: &Path, text: &str) -> Result<Self> {
        let v: Value = serde_json::from_str(text).context("not valid JSON")?;
        let uint = |key: &str| -> Result<usize> { Ok(v[key].as_u64().with_context(|| format!("no whole number {key:?}"))? as usize) };
        let halo = v["offline_center_halo"].as_i64().context("no offline_center_halo")?;
        Ok(Self {
            dir: dir.to_path_buf(),
            graph_key: v["graph_key"].as_str().context("no graph_key")?.to_string(),
            version: v["version"].as_str().context("no version")?.to_string(),
            f0: v["f0"].as_bool().context("no f0")?,
            upp: uint("upp")?,
            phone_dim: uint("phone_dim")?,
            inter_channels: uint("inter_channels")?,
            gin_channels: uint("gin_channels")?,
            center_halo: usize::try_from(halo).ok(),
            sine_amp: v["sine_amp"].as_f64().map(|x| x as f32),
            noise_std: v["noise_std"].as_f64().map(|x| x as f32),
            acoustic: ModelLayout::parse(&v["models"]["acoustic"]).context("models.acoustic")?,
            vocoder: ModelLayout::parse(&v["models"]["vocoder"]).context("models.vocoder")?,
        })
    }

    /// The template in `templates` (a folder of template folders) for `arch`.
    pub fn find(templates: &Path, arch: &Architecture) -> Result<Self> {
        let key = arch.graph_key();
        // Common releases use a predictable folder name. Always check the
        // graph key; custom templates still use the original scan below.
        if matches!(arch.version.as_str(), "v1" | "v2") {
            let tag = if arch.f0 { "f0" } else { "nof0" };
            let dir = templates.join(format!("{}-{}k-{tag}", arch.version, arch.sample_rate / 1000));
            if dir.join("template.json").is_file() {
                let t = Self::read(&dir)?;
                if t.graph_key == key {
                    t.check(arch)?;
                    return Ok(t);
                }
            }
        }
        let entries = std::fs::read_dir(templates).with_context(|| format!("reading the templates folder {}", templates.display()))?;
        let mut seen = 0;
        for entry in entries {
            let dir = entry?.path();
            if !dir.join("template.json").is_file() {
                continue;
            }
            seen += 1;
            let template = Self::read(&dir)?;
            if template.graph_key == key {
                template.check(arch)?;
                return Ok(template);
            }
        }
        bail!(
            "none of the {seen} templates in {} fits this voice's architecture ({key}); \
             make one with tools/py/export_template.py --voice <the .pth>",
            templates.display()
        )
    }

    pub fn path(&self, model: &ModelLayout) -> PathBuf {
        self.dir.join(&model.file)
    }

    fn check(&self, arch: &Architecture) -> Result<()> {
        ensure!(
            (self.version.as_str(), self.f0, self.upp, self.phone_dim, self.inter_channels, self.gin_channels)
                == (arch.version.as_str(), arch.f0, arch.upp(), arch.phone_dim, arch.inter_channels, arch.gin_channels),
            "template {} disagrees with the voice's architecture",
            self.dir.display()
        );
        Ok(())
    }
}

/// A voice ready to load: its checkpoint, its architecture and the template that fits it.
pub struct Voice {
    pub checkpoint: Checkpoint,
    pub architecture: Architecture,
    pub template: Template,
}

impl Voice {
    pub fn open(path: &Path, templates: &Path) -> Result<Self> {
        let checkpoint = Checkpoint::read(path)?;
        let architecture = Architecture::of(&checkpoint).with_context(|| format!("reading the architecture of {}", path.display()))?;
        let template = Template::find(templates, &architecture)?;
        Ok(Self { checkpoint, architecture, template })
    }

    /// Output sample rate.
    pub fn sample_rate(&self) -> u32 {
        self.architecture.sample_rate
    }

    /// Speaker `sid`'s embedding, `emb_g(sid)`: a row of the speaker table, `[gin_channels]`.
    pub fn speaker(&self, sid: i64) -> Result<Vec<f16>> {
        let table = self.checkpoint.tensor("emb_g.weight")?;
        let (rows, width) = (self.architecture.n_spk, self.architecture.gin_channels);
        ensure!(table.numel() == rows * width, "emb_g.weight is {:?}, expected [{rows}, {width}]", table.shape);
        let row = usize::try_from(sid).ok().filter(|&r| r < rows).with_context(|| format!("speaker id {sid} out of range (voice has {rows})"))?;
        Ok(table.to_f16()?[row * width..(row + 1) * width].to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::Tensor;
    use std::collections::BTreeMap;

    fn checkpoint() -> Checkpoint {
        let half = |shape: Vec<usize>, v: &[f32]| Tensor::from_f16(shape, &v.iter().map(|&x| f16::from_f32(x)).collect::<Vec<_>>());
        let mut weights = BTreeMap::new();
        weights.insert("conv.weight_g".into(), half(vec![2, 1, 1], &[2.0, 0.5]));
        weights.insert("conv.weight_v".into(), half(vec![2, 1, 2], &[3.0, 4.0, 0.0, -1.0]));
        weights.insert("lin.weight".into(), half(vec![1, 1], &[-0.25]));
        Checkpoint { version: "v2".into(), f0: true, config: Vec::new(), info: String::new(), weights }
    }

    const LAYOUT: &str = r#"{"file": "m.onnx", "weights": "m.weights", "size": 128, "tensors": [
        {"name": "conv.weight", "key": "conv.weight", "dtype": "f16", "shape": [2, 1, 2], "offset": 0, "length": 8},
        {"name": "lin", "key": "lin.weight", "dtype": "f32", "shape": [], "offset": 64, "length": 4}]}"#;

    #[test]
    fn fills_folded_and_widened_parameters_at_their_offsets() {
        let layout = ModelLayout::parse(&serde_json::from_str(LAYOUT).unwrap()).unwrap();
        let bytes = layout.fill(&checkpoint()).unwrap();
        assert_eq!(bytes.len(), 128);
        let conv: Vec<f32> = bytes[..8].chunks_exact(2).map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32()).collect();
        // row 0: the scale 2 / 5 is rounded to FP16 (0.39990234) before it multiplies [3, 4];
        // row 1: 0.5 * [0, -1] / 1
        assert_eq!(conv, [1.1992188, 1.5996094, 0.0, -0.5]);
        assert_eq!(f32::from_le_bytes(bytes[64..68].try_into().unwrap()), -0.25);
        assert!(bytes[8..64].iter().chain(&bytes[68..]).all(|&b| b == 0));
    }

    #[test]
    fn parallel_copy_preserves_sparse_offsets_and_rejects_overruns() {
        let mut layout = ModelLayout::parse(&serde_json::from_str(LAYOUT).unwrap()).unwrap();
        layout.size = 5 * 1024 * 1024;
        layout.slots[1].offset = layout.size - 4;
        let data = layout.fill(&checkpoint()).unwrap();
        assert_eq!(&data[layout.size - 4..], &(-0.25f32).to_le_bytes());
        assert!(data[8..layout.size - 4].iter().all(|&b| b == 0));
        layout.slots[1].offset = layout.size - 1;
        assert!(layout.fill(&checkpoint()).is_err());
    }

    #[test]
    fn rejects_mismatched_voices() {
        let wrong_shape = LAYOUT.replace("\"shape\": [2, 1, 2]", "\"shape\": [4, 1, 1]");
        let layout = ModelLayout::parse(&serde_json::from_str(&wrong_shape).unwrap()).unwrap();
        assert!(layout.fill(&checkpoint()).is_err());
        let missing = LAYOUT.replace("lin.weight", "other.weight");
        let layout = ModelLayout::parse(&serde_json::from_str(&missing).unwrap()).unwrap();
        assert!(layout.fill(&checkpoint()).is_err());
        let past_end = LAYOUT.replace("\"offset\": 64", "\"offset\": 126");
        let layout = ModelLayout::parse(&serde_json::from_str(&past_end).unwrap()).unwrap();
        assert!(layout.fill(&checkpoint()).is_err());
    }
}
