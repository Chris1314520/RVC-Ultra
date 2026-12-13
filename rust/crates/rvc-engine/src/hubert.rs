//! Content features with HuBERT (`infer/hubert.py`), one row per 20 ms of 16 kHz
//! audio: 768 values from the last encoder layer for RVC v2 voices, 256 values
//! (`final_proj` of layer 9) for v1 voices. Which one depends on the exported
//! model (`tools/py/export_hubert.py`). RVC feeds the raw samples without
//! normalisation, and so does this.

use crate::engine::{Engine, takes_half};
use anyhow::{Context, Result, ensure};
use half::f16;
use ort::{
    session::{RunOptions, Session},
    value::Tensor,
};
use std::path::Path;

/// Feature width of RVC v2 voices.
pub const DIM: usize = 768;
/// Feature width of RVC v1 voices.
pub const DIM_V1: usize = 256;

/// Frame-major features: `frames` rows of `dim` values.
pub struct Features {
    pub data: Vec<f32>,
    pub frames: usize,
    pub dim: usize,
}

pub struct Hubert {
    session: Session,
    half: bool,
    release: Option<RunOptions>,
}

impl Hubert {
    pub fn load(engine: &Engine, model: &Path) -> Result<Self> {
        let session = engine.analysis_session(model)?;
        let half = takes_half(&session);
        Ok(Self { session, half, release: engine.releasing_run_options()? })
    }

    /// Keep the GPU memory between runs instead of handing it back after each one: for realtime
    /// conversion, where every block has the same size.
    pub fn keep_memory(&mut self) {
        self.release = None;
    }

    pub fn extract(&mut self, audio: &[f32]) -> Result<Features> {
        if self.half {
            self.run_half(audio.iter().map(|&x| f16::from_f32(x)).collect())
        } else {
            self.run_single(audio.to_vec())
        }
    }

    /// Like [`extract`](Self::extract) for the float64 audio RVC's pipeline holds after its
    /// high-pass filter: a half-precision model gets each sample rounded once, straight from
    /// float64, as `torch.from_numpy(audio).half()` does (through float32 a sample could round twice).
    pub fn extract_f64(&mut self, audio: &[f64]) -> Result<Features> {
        if self.half {
            self.run_half(audio.iter().map(|&x| f16::from_f64(x)).collect())
        } else {
            self.run_single(audio.iter().map(|&x| x as f32).collect())
        }
    }

    fn run_half(&mut self, input: Vec<f16>) -> Result<Features> {
        let shape = [1usize, input.len()];
        let inputs = ort::inputs![Tensor::from_array((shape, input))?];
        let outputs = match &self.release {
            Some(options) => self.session.run_with_options(inputs, options)?,
            None => self.session.run(inputs)?,
        };
        let (dims, data) = outputs[0].try_extract_tensor::<f16>()?;
        features(dims, data.iter().map(|x| x.to_f32()).collect())
    }

    fn run_single(&mut self, input: Vec<f32>) -> Result<Features> {
        let shape = [1usize, input.len()];
        let inputs = ort::inputs![Tensor::from_array((shape, input))?];
        let outputs = match &self.release {
            Some(options) => self.session.run_with_options(inputs, options)?,
            None => self.session.run(inputs)?,
        };
        let (dims, data) = outputs[0].try_extract_tensor::<f32>()?;
        features(dims, data.to_vec())
    }
}

fn features(dims: &[i64], data: Vec<f32>) -> Result<Features> {
    let dim = dims.last().copied().filter(|&d| d > 0).context("features have no width")? as usize;
    ensure!(data.len() % dim == 0, "feature size {} is not a multiple of {dim}", data.len());
    let frames = data.len() / dim;
    Ok(Features { data, frames, dim })
}
