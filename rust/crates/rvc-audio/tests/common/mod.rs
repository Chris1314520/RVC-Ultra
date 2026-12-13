//! Shared helpers: a minimal `.npy` reader and locating the golden data written by
//! `tools/py/golden_audio.py` (committed fixtures, plus the full matrix in `%TEMP%` if present).
#![allow(dead_code)]

use half::f16;
use rvc_audio::Ffmpeg;
use serde_json::Value;
use std::path::{Path, PathBuf};

pub struct Npy {
    pub shape: Vec<usize>,
    pub descr: String,
    /// Column-major storage (torchaudio hands out transposed views).
    pub fortran: bool,
    bytes: Vec<u8>,
}

impl Npy {
    pub fn read(path: &Path) -> Npy {
        let raw = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        assert_eq!(&raw[..6], b"\x93NUMPY", "{} is not an npy file", path.display());
        let (header_start, header_len) = match raw[6] {
            1 => (10, u16::from_le_bytes([raw[8], raw[9]]) as usize),
            _ => (12, u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize),
        };
        let header = std::str::from_utf8(&raw[header_start..header_start + header_len]).unwrap();
        let fortran = header.contains("'fortran_order': True");
        let descr = header.split("'descr': '").nth(1).unwrap().split('\'').next().unwrap().to_string();
        let shape_text = header.split("'shape': (").nth(1).unwrap().split(')').next().unwrap();
        let shape = shape_text.split(',').filter_map(|s| s.trim().parse().ok()).collect();
        Npy { shape, descr, fortran, bytes: raw[header_start + header_len..].to_vec() }
    }

    pub fn f32s(&self) -> Vec<f32> {
        assert_eq!(self.descr, "<f4");
        self.bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
    }

    pub fn f16s(&self) -> Vec<f16> {
        assert_eq!(self.descr, "<f2");
        self.bytes.chunks_exact(2).map(|b| f16::from_le_bytes(b.try_into().unwrap())).collect()
    }

    pub fn i16s(&self) -> Vec<i16> {
        assert_eq!(self.descr, "<i2");
        self.bytes.chunks_exact(2).map(|b| i16::from_le_bytes(b.try_into().unwrap())).collect()
    }

    /// `[C, T]` float32 as channel vectors (a 1-D array is one channel).
    pub fn channels_f32(&self) -> Vec<Vec<f32>> {
        let data = self.f32s();
        if self.shape.len() != 2 {
            return vec![data];
        }
        let (channels, frames) = (self.shape[0], self.shape[1]);
        if self.fortran {
            (0..channels).map(|c| (0..frames).map(|t| data[t * channels + c]).collect()).collect()
        } else {
            data.chunks(frames).map(<[f32]>::to_vec).collect()
        }
    }
}

pub struct GoldenSet {
    pub label: &'static str,
    pub dir: PathBuf,
    pub manifest: Value,
}

impl GoldenSet {
    pub fn npy(&self, relative: &str) -> Npy {
        Npy::read(&self.dir.join(relative))
    }

    pub fn ref_npy(&self, file: &str) -> Npy {
        self.npy(&format!("ref/{file}"))
    }

    pub fn resample_npy(&self, file: &str) -> Npy {
        self.npy(&format!("resample/{file}"))
    }

    pub fn write_path(&self, file: &str) -> PathBuf {
        self.dir.join("write").join(file)
    }

    pub fn array(&self, key: &str) -> Vec<Value> {
        self.manifest[key].as_array().cloned().unwrap_or_default()
    }
}

fn load_set(label: &'static str, dir: PathBuf) -> Option<GoldenSet> {
    let text = std::fs::read_to_string(dir.join("manifest.json")).ok()?;
    Some(GoldenSet { label, dir, manifest: serde_json::from_str(&text).expect("manifest.json") })
}

/// The committed fixtures first, then the full matrix when `tools/py/golden_audio.py --mode full`
/// has been run (location: `$RVC_AUDIO_GOLDEN` or `%TEMP%/rvc_audio_golden`).
pub fn golden_sets() -> Vec<GoldenSet> {
    let mut sets = Vec::new();
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    sets.push(load_set("fixtures", fixtures).expect("tests/fixtures/manifest.json is committed"));
    let full = std::env::var_os("RVC_AUDIO_GOLDEN")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("rvc_audio_golden"));
    match load_set("full", full.clone()) {
        Some(set) => sets.push(set),
        None => eprintln!("(full golden set not found at {}; only fixtures run)", full.display()),
    }
    sets
}

/// `$RVC_FFMPEG`, or the ffmpeg.exe of the RVC kit in `$RVC_KIT`, if it exists on this machine.
pub fn kit_ffmpeg() -> Option<Ffmpeg> {
    let path = std::env::var_os("RVC_FFMPEG")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("RVC_KIT").map(|kit| PathBuf::from(kit).join("ffmpeg.exe")))?;
    path.is_file().then(|| Ffmpeg::new(path))
}

/// Distance in float16 steps between two values (0 = bit-identical, sign-magnitude ordered).
pub fn f16_ulps(a: f16, b: f16) -> u32 {
    let ordered = |v: f16| {
        let bits = v.to_bits();
        let magnitude = i32::from(bits & 0x7fff);
        if bits & 0x8000 != 0 { -magnitude } else { magnitude }
    };
    (ordered(a) - ordered(b)).unsigned_abs()
}

/// Distance in float32 steps.
pub fn f32_ulps(a: f32, b: f32) -> u32 {
    let ordered = |v: f32| {
        let bits = v.to_bits();
        let magnitude = i64::from(bits & 0x7fff_ffff);
        if bits & 0x8000_0000 != 0 { -magnitude } else { magnitude }
    };
    (ordered(a) - ordered(b)).unsigned_abs() as u32
}

pub fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}
