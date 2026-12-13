//! One recording: `manifest.json` plus a raw little-endian file per array.

use std::{
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, bail};
use serde_json::Value;

/// Element data of an array, in the type it was recorded with.
#[derive(Clone, Debug)]
pub enum Data {
    F16(Vec<half::f16>),
    F32(Vec<f32>),
    F64(Vec<f64>),
    I16(Vec<i16>),
    I32(Vec<i32>),
    I64(Vec<i64>),
    U8(Vec<u8>),
}

#[derive(Clone, Debug)]
pub struct Array {
    pub shape: Vec<usize>,
    pub data: Data,
}

impl Array {
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether the recorded values are half precision (so a comparison should allow fp16 rounding).
    pub fn is_half(&self) -> bool {
        matches!(self.data, Data::F16(_))
    }

    pub fn to_f32(&self) -> Vec<f32> {
        match &self.data {
            Data::F16(v) => v.iter().map(|x| x.to_f32()).collect(),
            Data::F32(v) => v.clone(),
            Data::F64(v) => v.iter().map(|&x| x as f32).collect(),
            Data::I16(v) => v.iter().map(|&x| f32::from(x)).collect(),
            Data::I32(v) => v.iter().map(|&x| x as f32).collect(),
            Data::I64(v) => v.iter().map(|&x| x as f32).collect(),
            Data::U8(v) => v.iter().map(|&x| f32::from(x)).collect(),
        }
    }

    pub fn to_f64(&self) -> Vec<f64> {
        match &self.data {
            Data::F16(v) => v.iter().map(|x| x.to_f64()).collect(),
            Data::F32(v) => v.iter().map(|&x| f64::from(x)).collect(),
            Data::F64(v) => v.clone(),
            Data::I16(v) => v.iter().map(|&x| f64::from(x)).collect(),
            Data::I32(v) => v.iter().map(|&x| f64::from(x)).collect(),
            Data::I64(v) => v.iter().map(|&x| x as f64).collect(),
            Data::U8(v) => v.iter().map(|&x| f64::from(x)).collect(),
        }
    }

    pub fn to_i64(&self) -> Result<Vec<i64>> {
        Ok(match &self.data {
            Data::I16(v) => v.iter().map(|&x| i64::from(x)).collect(),
            Data::I32(v) => v.iter().map(|&x| i64::from(x)).collect(),
            Data::I64(v) => v.clone(),
            Data::U8(v) => v.iter().map(|&x| i64::from(x)).collect(),
            _ => bail!("array holds floating-point values, not integers"),
        })
    }
}

pub struct Recording {
    dir: PathBuf,
    manifest: Value,
}

impl Recording {
    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        let text = fs::read_to_string(dir.join("manifest.json")).with_context(|| format!("no manifest.json in {}", dir.display()))?;
        let manifest = serde_json::from_str(&text).context("manifest.json is not valid JSON")?;
        Ok(Self { dir, manifest })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// A value from the manifest by JSON pointer, e.g. `/voice/version`.
    pub fn get(&self, pointer: &str) -> Option<&Value> {
        self.manifest.pointer(pointer)
    }

    pub fn usize(&self, pointer: &str) -> Result<usize> {
        let value = self.get(pointer).and_then(Value::as_u64).with_context(|| format!("manifest has no integer at {pointer}"))?;
        Ok(usize::try_from(value)?)
    }

    pub fn str(&self, pointer: &str) -> Result<&str> {
        self.get(pointer).and_then(Value::as_str).with_context(|| format!("manifest has no string at {pointer}"))
    }

    pub fn chunks(&self) -> usize {
        self.usize("/chunks").unwrap_or(0)
    }

    /// A note recorded during conversion (`index.ntotal`, `c0.synth.namespace`, ...).
    pub fn note(&self, name: &str) -> Option<&Value> {
        self.manifest["notes"].as_array()?.iter().find(|n| n["name"] == name).map(|n| &n["value"])
    }

    pub fn has(&self, name: &str) -> bool {
        self.entry(name).is_some()
    }

    fn entry(&self, name: &str) -> Option<&Value> {
        self.manifest["arrays"].as_array()?.iter().find(|a| a["name"] == name)
    }

    pub fn array(&self, name: &str) -> Result<Array> {
        let entry = self.entry(name).with_context(|| format!("recording has no array {name}"))?;
        let file = entry["file"].as_str().context("array entry without file")?;
        let dtype = entry["dtype"].as_str().context("array entry without dtype")?;
        let shape: Vec<usize> = entry["shape"]
            .as_array()
            .context("array entry without shape")?
            .iter()
            .map(|d| d.as_u64().map(|d| d as usize).context("bad shape"))
            .collect::<Result<_>>()?;
        let bytes = fs::read(self.dir.join(file)).with_context(|| format!("reading {file}"))?;
        let data = decode(dtype, &bytes).with_context(|| format!("decoding {name}"))?;
        let array = Array { shape, data };
        let stored = match &array.data {
            Data::F16(v) => v.len(),
            Data::F32(v) => v.len(),
            Data::F64(v) => v.len(),
            Data::I16(v) => v.len(),
            Data::I32(v) => v.len(),
            Data::I64(v) => v.len(),
            Data::U8(v) => v.len(),
        };
        if stored != array.len() {
            bail!("{name}: file holds {stored} values, shape says {}", array.len());
        }
        Ok(array)
    }
}

fn decode(dtype: &str, bytes: &[u8]) -> Result<Data> {
    fn le<const N: usize, T>(bytes: &[u8], f: fn([u8; N]) -> T) -> Result<Vec<T>> {
        if bytes.len() % N != 0 {
            bail!("{} bytes is not a whole number of {N}-byte values", bytes.len());
        }
        Ok(bytes.chunks_exact(N).map(|c| f(c.try_into().expect("chunk of N bytes"))).collect())
    }
    Ok(match dtype {
        "<f2" => Data::F16(le(bytes, half::f16::from_le_bytes)?),
        "<f4" => Data::F32(le(bytes, f32::from_le_bytes)?),
        "<f8" => Data::F64(le(bytes, f64::from_le_bytes)?),
        "<i2" => Data::I16(le(bytes, i16::from_le_bytes)?),
        "<i4" => Data::I32(le(bytes, i32::from_le_bytes)?),
        "<i8" => Data::I64(le(bytes, i64::from_le_bytes)?),
        "|u1" | "<u1" => Data::U8(bytes.to_vec()),
        other => bail!("unsupported dtype {other}"),
    })
}
