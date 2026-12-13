//! Reading the 16 kHz mono input. RVC resamples every input to 16 kHz before RMVPE,
//! so the trial takes that as given and refuses anything else.

use anyhow::{Context, Result, bail};
use std::path::Path;

pub const SAMPLE_RATE: u32 = 16_000;

/// Samples of a 16 kHz WAV, mixed to mono, as f32 in [-1, 1].
pub fn read_wav(path: &Path) -> Result<Vec<f32>> {
    let mut reader = hound::WavReader::open(path).with_context(|| format!("open {}", path.display()))?;
    let spec = reader.spec();
    if spec.sample_rate != SAMPLE_RATE {
        bail!("{}: {} Hz, expected {SAMPLE_RATE} Hz", path.display(), spec.sample_rate);
    }
    let interleaved: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1u64 << (spec.bits_per_sample - 1)) as f32;
            reader.samples::<i32>().map(|s| s.map(|v| v as f32 * scale)).collect::<Result<_, _>>()?
        }
    };
    let channels = spec.channels as usize;
    Ok(interleaved.chunks_exact(channels).map(|frame| frame.iter().sum::<f32>() / channels as f32).collect())
}
