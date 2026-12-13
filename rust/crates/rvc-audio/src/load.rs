//! `load_audio(path, sr)` of `infer/audio.py` plus `vc_single`'s input normalisation.

use crate::buffer::AudioBuffer;
use crate::decode::{self, Backend, Ffmpeg};
use crate::level;
use crate::mix;
use crate::resample::{Precision, Resampler};
use anyhow::Result;
use std::path::Path;

/// How to load: the resampler flavour and the optional ffmpeg fallback.
#[derive(Clone, Debug)]
pub struct LoadOptions {
    pub precision: Precision,
    pub ffmpeg: Option<Ffmpeg>,
}

impl LoadOptions {
    pub fn new(precision: Precision) -> Self {
        Self { precision, ffmpeg: None }
    }

    /// What Ultra does on a half-precision CUDA GPU.
    pub fn ultra_gpu() -> Self {
        Self::new(Precision::Fp16Compat)
    }

    pub fn with_ffmpeg(mut self, ffmpeg: Ffmpeg) -> Self {
        self.ffmpeg = Some(ffmpeg);
        self
    }
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self::new(Precision::F32)
    }
}

/// A mono signal at the requested rate.
#[derive(Clone, Debug)]
pub struct Loaded {
    pub audio: Vec<f32>,
    pub native_rate: u32,
    pub backend: Backend,
}

/// `_resample_tensor_gpu`: optional channel mean, then resample. At an unchanged rate the audio
/// is returned as float32 (mean in float32), with no float16 round trip, as in Ultra.
pub fn resample_audio(
    audio: &AudioBuffer,
    target_rate: u32,
    precision: Precision,
    force_mono: bool,
) -> Result<AudioBuffer> {
    if audio.sample_rate == target_rate {
        let channels = if force_mono { vec![mix::mean_f32(&audio.channels)] } else { audio.channels.clone() };
        return Ok(AudioBuffer { sample_rate: target_rate, channels });
    }
    let resampler = Resampler::new(audio.sample_rate, target_rate, precision)?;
    let channels = match (precision, force_mono) {
        (Precision::Fp16Compat, true) => {
            // The mean happens in float16 on the device, before the resampler.
            vec![resampler.process_prerounded(&mix::mean_fp16_wide(&audio.channels))]
        }
        (_, true) => vec![resampler.process(&mix::mean_f32(&audio.channels))],
        (_, false) => resampler.process_channels(&audio.channels),
    };
    Ok(AudioBuffer { sample_rate: target_rate, channels })
}

/// `load_audio(path, target_rate)` (mono): decode (symphonia, then ffmpeg for what it cannot
/// open), channel mean, torchaudio-compatible resample.
pub fn load_mono(path: &Path, target_rate: u32, options: &LoadOptions) -> Result<Loaded> {
    let decoded = decode::decode(path, options.ffmpeg.as_ref())?;
    let native_rate = decoded.audio.sample_rate;
    let mut mono = resample_audio(&decoded.audio, target_rate, options.precision, true)?;
    Ok(Loaded { audio: mono.channels.swap_remove(0), native_rate, backend: decoded.backend })
}

/// Everything `vc_single` does to its input before synthesis: load at 16 kHz, then scale down to
/// peak 0.95 if louder.
pub fn load_for_conversion(path: &Path, options: &LoadOptions) -> Result<Loaded> {
    let mut loaded = load_mono(path, 16_000, options)?;
    level::normalize_input_peak(&mut loaded.audio);
    Ok(loaded)
}
