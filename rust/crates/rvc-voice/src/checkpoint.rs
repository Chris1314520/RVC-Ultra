//! An RVC voice file: what `infer/lib/train/process_ckpt.py` saves with `torch.save`,
//!
//! ```text
//! {"weight": OrderedDict(name -> FP16 tensor), "config": [18 numbers and lists],
//!  "info": str, "sr": "40k", "f0": 1 | True, "version": "v2"}
//! ```
//!
//! Tensors are `torch._utils._rebuild_tensor_v2(storage, offset, size, stride, ...)` in the pickle,
//! each storage a file `<archive>/data/<key>` of raw little-endian values.

use crate::{
    pickle::{self, Value},
    zip::Archive,
};
use anyhow::{Context, Result, bail, ensure};
use half::{f16, slice::HalfFloatSliceExt};
use std::{collections::BTreeMap, path::Path};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    F16,
    BF16,
    F32,
    F64,
    I64,
    I32,
    Bool,
}

impl DType {
    pub fn size(self) -> usize {
        match self {
            DType::F16 | DType::BF16 => 2,
            DType::F32 | DType::I32 => 4,
            DType::F64 | DType::I64 => 8,
            DType::Bool => 1,
        }
    }

    fn from_storage(name: &str) -> Result<Self> {
        Ok(match name.trim_start_matches("torch.") {
            "HalfStorage" => DType::F16,
            "BFloat16Storage" => DType::BF16,
            "FloatStorage" => DType::F32,
            "DoubleStorage" => DType::F64,
            "LongStorage" => DType::I64,
            "IntStorage" => DType::I32,
            "BoolStorage" => DType::Bool,
            other => bail!("unsupported tensor storage {other}"),
        })
    }
}

/// A contiguous tensor.
#[derive(Clone, Debug)]
pub struct Tensor {
    pub dtype: DType,
    pub shape: Vec<usize>,
    /// Little-endian values, row-major.
    pub data: Vec<u8>,
}

impl Tensor {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// The values as `f32` (floating-point tensors).
    pub fn to_f32(&self) -> Result<Vec<f32>> {
        let d = &self.data;
        Ok(match self.dtype {
            DType::F16 => d.chunks_exact(2).map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32()).collect(),
            DType::BF16 => d.chunks_exact(2).map(|b| half::bf16::from_le_bytes([b[0], b[1]]).to_f32()).collect(),
            DType::F32 => d.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect(),
            DType::F64 => d.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap()) as f32).collect(),
            other => bail!("{other:?} tensor is not floating point"),
        })
    }

    /// The values as `f16` (rounded once if stored wider).
    pub fn to_f16(&self) -> Result<Vec<f16>> {
        Ok(match self.dtype {
            DType::F16 => self.data.chunks_exact(2).map(|b| f16::from_le_bytes([b[0], b[1]])).collect(),
            DType::F64 => self.data.chunks_exact(8).map(|b| f16::from_f64(f64::from_le_bytes(b.try_into().unwrap()))).collect(),
            _ => self.to_f32()?.into_iter().map(f16::from_f32).collect(),
        })
    }

    pub fn from_f16(shape: Vec<usize>, values: &[f16]) -> Self {
        Self { dtype: DType::F16, shape, data: values.iter().flat_map(|v| v.to_le_bytes()).collect() }
    }
}

/// A voice as saved by RVC's training.
pub struct Checkpoint {
    /// `"v1"` (256-value content features) or `"v2"` (768).
    pub version: String,
    /// Whether the voice converts pitch (NSF decoder) or not (plain HiFi-GAN).
    pub f0: bool,
    /// The 18-entry `config` list the synthesizer is built from.
    pub config: Vec<Value>,
    pub info: String,
    pub weights: BTreeMap<String, Tensor>,
}

impl Checkpoint {
    pub fn read(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        Self::from_bytes(bytes).with_context(|| format!("reading voice {}", path.display()))
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        let archive = Archive::new(bytes)?;
        let pkl_name = archive.names().find(|n| n.ends_with("data.pkl")).context("no data.pkl: not a torch.save zip file")?.to_string();
        let prefix = pkl_name.trim_end_matches("data.pkl").to_string();
        if let Some(order) = archive.get(&format!("{prefix}byteorder")) {
            ensure!(order == b"little", "big-endian checkpoint");
        }
        let root = pickle::load(archive.get(&pkl_name).expect("listed"))?;

        let weight = root.get("weight").context("no \"weight\" in the voice file (is it a training checkpoint G_*.pth? use the exported voice)")?;
        let mut weights = BTreeMap::new();
        for (key, value) in weight.dict().context("\"weight\" is not a dict")? {
            let name = key.as_str().context("weight name is not a string")?;
            let tensor = rebuild_tensor(value, &archive, &prefix).with_context(|| format!("tensor {name}"))?;
            weights.insert(name.to_string(), tensor);
        }
        let config = root.get("config").and_then(Value::items).context("no \"config\" list")?.to_vec();
        let f0 = match root.get("f0") {
            Some(v) => v.as_int().context("\"f0\" is not a number")? != 0,
            None => true,
        };
        let version = root.get("version").and_then(Value::as_str).unwrap_or("v1").to_string();
        let info = root.get("info").and_then(Value::as_str).unwrap_or_default().to_string();
        Ok(Self { version, f0, config, info, weights })
    }

    pub fn tensor(&self, name: &str) -> Result<&Tensor> {
        self.weights.get(name).with_context(|| format!("the voice has no tensor {name}"))
    }

    /// The weight of a layer: `name` itself, or `weight_g * weight_v / |weight_v|` folded from the
    /// weight-normalised pair `<name>_g` and `<name>_v`, in FP16 (see [`fold_weight_norm`]).
    pub fn weight(&self, name: &str) -> Result<Tensor> {
        if let Some(t) = self.weights.get(name) {
            return Ok(t.clone());
        }
        match (self.weights.get(&format!("{name}_g")), self.weights.get(&format!("{name}_v"))) {
            (Some(g), Some(v)) => fold_weight_norm(g, v),
            _ => bail!("the voice has no tensor {name} (nor {name}_g and {name}_v)"),
        }
    }
}

pub fn rebuild_tensor(value: &Value, archive: &Archive, prefix: &str) -> Result<Tensor> {
    let Value::Call { func, args, .. } = value else { bail!("not a tensor") };
    match func.as_ref() {
        Value::Global(name) if name == "torch._utils._rebuild_tensor_v2" || name == "torch._utils._rebuild_tensor" => {}
        other => bail!("not a plain tensor ({other:?})"),
    }
    let [storage, offset, size, stride, ..] = args.as_slice() else { bail!("short _rebuild_tensor arguments") };
    let Value::Persistent(pid) = storage else { bail!("tensor storage is not a persistent id") };
    let pid = pid.items().context("bad storage id")?;
    let (Some(Value::Global(class)), Some(key)) = (pid.get(1), pid.get(2)) else { bail!("bad storage id") };
    let key = key.as_str().context("storage key is not a string")?;
    let dtype = DType::from_storage(class)?;
    let raw = archive.get(&format!("{prefix}data/{key}")).with_context(|| format!("storage {key} missing"))?;

    let offset = usize::try_from(offset.as_int().context("bad storage offset")?)?;
    let shape: Vec<usize> = size.items().context("bad size")?.iter().map(|v| v.as_int().map(|i| i as usize)).collect::<Option<_>>().context("bad size")?;
    let stride: Vec<usize> = stride.items().context("bad stride")?.iter().map(|v| v.as_int().map(|i| i as usize)).collect::<Option<_>>().context("bad stride")?;
    ensure!(shape.len() == stride.len(), "size and stride differ in rank");
    let numel: usize = shape.iter().product();
    let es = dtype.size();

    // copy element by element in row-major order (a straight slice when contiguous)
    let mut contiguous = vec![0usize; shape.len()];
    let mut acc = 1;
    for d in (0..shape.len()).rev() {
        contiguous[d] = acc;
        acc *= shape[d];
    }
    let data = if numel == 0 {
        Vec::new()
    } else if shape.iter().zip(&stride).zip(&contiguous).all(|((&sh, &st), &c)| sh <= 1 || st == c) {
        raw.get(offset * es..(offset + numel) * es).context("tensor runs past its storage")?.to_vec()
    } else {
        let mut out = Vec::with_capacity(numel * es);
        let mut index = vec![0usize; shape.len()];
        for _ in 0..numel {
            let at = offset + index.iter().zip(&stride).map(|(i, s)| i * s).sum::<usize>();
            out.extend_from_slice(raw.get(at * es..(at + 1) * es).context("tensor runs past its storage")?);
            for d in (0..shape.len()).rev() {
                index[d] += 1;
                if index[d] < shape[d] {
                    break;
                }
                index[d] = 0;
            }
        }
        out
    };
    Ok(Tensor { dtype, shape, data })
}

/// `torch._weight_norm(v, g, dim=0)` on FP16 weights, which is what `remove_weight_norm` leaves and
/// what RVC computes every forward. For half tensors PyTorch skips its fused kernel and evaluates
/// `v * (g / norm_except_dim(v, 2, 0))` op by op, each result rounded to FP16: the norm of `v[i]`,
/// then the scale `g[i] / norm`, then `v * scale`. The norm is PyTorch's FP32 GPU reduction; here the
/// sum is exact (FP64), rounded to FP32 and square-rooted there. Against PyTorch 2.7 on CUDA over 38
/// voices, 22 of 860,928 norms land one FP16 step apart (the GPU's summation order tipping a value
/// sitting on a rounding boundary), so 0.002% of weights differ by at most 3 ulp; the rest is
/// bit-identical.
pub fn fold_weight_norm(g: &Tensor, v: &Tensor) -> Result<Tensor> {
    let rows = *v.shape.first().context("weight_v has no dimensions")?;
    ensure!(g.numel() == rows, "weight_g has {} values for {rows} rows", g.numel());
    // Keep one FP32 row per worker. Convert whole slices so the half crate
    // can use the processor's vector instructions. Never change the order of
    // the FP64 reduction or the individual FP16 rounding points.
    let gains = g.to_f16()?;
    let mut values = v.to_f16()?;
    ensure!(gains.len() == rows && values.len() == v.numel(), "invalid weight normalization data");
    let width = values.len() / rows.max(1);
    let mut row = vec![0.0f32; width];
    let half = |x: f32| f16::from_f32(x).to_f32();
    for (gain, dst) in gains.iter().zip(values.chunks_exact_mut(width.max(1))) {
        dst.convert_to_f32_slice(&mut row);
        let sum: f64 = row.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
        let norm = half((sum as f32).sqrt());
        let scale = half(gain.to_f32() / norm);
        row.iter_mut().for_each(|x| *x *= scale);
        dst.convert_from_f32_slice(&row);
    }
    Ok(Tensor::from_f16(v.shape.clone(), &values))
}
