//! WAV output that matches what soundfile/libsndfile 1.2.2 writes, byte for byte.
//!
//! The caller of `Pipeline.pipeline` saves with `soundfile.write(path, audio, rate,
//! format="WAV", subtype="PCM_24")` (the float-PCM24 path hands it float32, the legacy path hands
//! it int16). Verified by experiment against the RVC kit's soundfile:
//!
//! * float -> PCM_24 and float -> PCM_16 are *two-step*: `lrint(x * 2^31)`, clipped to the int32
//!   range (so out-of-range input clips instead of wrapping), then an arithmetic shift right by 8
//!   (24-bit) or 16 (16-bit). The shift floors, it does not round: a float written as PCM_16
//!   lands up to one LSB below plain rounding. `lrint` rounds half to even.
//! * int16 -> PCM_24 is `value << 8`.
//! * float32 -> FLOAT is the raw bits.
//! * Headers: PCM files are the canonical 44-byte header (an odd-length data chunk is padded to
//!   even and the RIFF size counts the pad). FLOAT files have `fmt ` + `fact` + `data`;
//!   libsndfile also writes a `PEAK` chunk carrying a wall-clock timestamp, which is omitted.

use anyhow::{Result, bail};
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WavFormat {
    Pcm16,
    Pcm24,
    Float32,
}

impl WavFormat {
    fn bytes(self) -> usize {
        match self {
            WavFormat::Pcm16 => 2,
            WavFormat::Pcm24 => 3,
            WavFormat::Float32 => 4,
        }
    }
}

/// libsndfile's float -> int32 step (`lrint(x * 2^31)` with clipping). `x * 2^31` is exact in
/// float64 for any float32 `x`, so this equals libsndfile's float32 `lrintf` path.
fn float_to_i32(x: f64) -> i32 {
    let scaled = (x * 2_147_483_648.0).round_ties_even();
    if scaled >= 2_147_483_647.0 {
        i32::MAX
    } else if scaled <= -2_147_483_648.0 || scaled.is_nan() {
        i32::MIN
    } else {
        scaled as i32
    }
}

/// libsndfile's float -> PCM_24 value (sign-extended into an `i32`, range -2^23 .. 2^23-1).
pub fn f32_to_pcm24(x: f32) -> i32 {
    float_to_i32(f64::from(x)) >> 8
}

/// libsndfile's float -> PCM_16 value.
pub fn f32_to_pcm16(x: f32) -> i16 {
    (float_to_i32(f64::from(x)) >> 16) as i16
}

/// Like [`f32_to_pcm24`] for float64 input (`sf.write` of a float64 array).
pub fn f64_to_pcm24(x: f64) -> i32 {
    float_to_i32(x) >> 8
}

fn header(format: WavFormat, channels: u16, rate: u32, frames: usize, data_len: usize) -> Vec<u8> {
    let block = channels as usize * format.bytes();
    let padded = data_len + (data_len & 1);
    let float = format == WavFormat::Float32;
    let fact = if float { 12 } else { 0 };
    let mut h = Vec::with_capacity(48);
    h.extend_from_slice(b"RIFF");
    h.extend_from_slice(&((4 + 24 + fact + 8 + padded) as u32).to_le_bytes());
    h.extend_from_slice(b"WAVEfmt ");
    h.extend_from_slice(&16u32.to_le_bytes());
    h.extend_from_slice(&(if float { 3u16 } else { 1u16 }).to_le_bytes());
    h.extend_from_slice(&channels.to_le_bytes());
    h.extend_from_slice(&rate.to_le_bytes());
    h.extend_from_slice(&(rate * block as u32).to_le_bytes());
    h.extend_from_slice(&(block as u16).to_le_bytes());
    h.extend_from_slice(&((format.bytes() * 8) as u16).to_le_bytes());
    if float {
        h.extend_from_slice(b"fact");
        h.extend_from_slice(&4u32.to_le_bytes());
        h.extend_from_slice(&(frames as u32).to_le_bytes());
    }
    h.extend_from_slice(b"data");
    h.extend_from_slice(&(data_len as u32).to_le_bytes());
    h
}

fn finish(format: WavFormat, channels: u16, rate: u32, samples: usize, payload: Vec<u8>) -> Vec<u8> {
    let frames = samples / usize::from(channels.max(1));
    let mut out = header(format, channels, rate, frames, payload.len());
    out.extend_from_slice(&payload);
    if payload.len() & 1 == 1 {
        out.push(0);
    }
    out
}

fn check(channels: u16, samples: usize) -> Result<()> {
    if channels == 0 || !samples.is_multiple_of(usize::from(channels)) {
        bail!("{samples} interleaved samples do not divide into {channels} channels");
    }
    Ok(())
}

/// Encode frame-interleaved float samples as a WAV file in memory.
pub fn encode_wav(sample_rate: u32, channels: u16, format: WavFormat, interleaved: &[f32]) -> Result<Vec<u8>> {
    check(channels, interleaved.len())?;
    let bytes = format.bytes();
    let mut payload = vec![0u8; interleaved.len() * bytes];
    // every sample has its own bytes: encode blocks of samples on the threads
    rvc_core::par::rows_mut(&mut payload, bytes, 262_144, |first, block| {
        for (b, &x) in block.chunks_exact_mut(bytes).zip(&interleaved[first..]) {
            match format {
                WavFormat::Pcm16 => b.copy_from_slice(&f32_to_pcm16(x).to_le_bytes()),
                WavFormat::Pcm24 => b.copy_from_slice(&f32_to_pcm24(x).to_le_bytes()[..3]),
                WavFormat::Float32 => b.copy_from_slice(&x.to_le_bytes()),
            }
        }
    });
    Ok(finish(format, channels, sample_rate, interleaved.len(), payload))
}

/// Encode frame-interleaved int16 samples (the legacy pipeline output) as PCM_16 or, shifted left
/// by 8 like libsndfile does, PCM_24.
pub fn encode_wav_i16(sample_rate: u32, channels: u16, format: WavFormat, interleaved: &[i16]) -> Result<Vec<u8>> {
    check(channels, interleaved.len())?;
    let mut payload = Vec::with_capacity(interleaved.len() * format.bytes());
    for &x in interleaved {
        match format {
            WavFormat::Pcm16 => payload.extend_from_slice(&x.to_le_bytes()),
            WavFormat::Pcm24 => payload.extend_from_slice(&(i32::from(x) << 8).to_le_bytes()[..3]),
            WavFormat::Float32 => bail!("int16 -> float WAV is not provided"),
        }
    }
    Ok(finish(format, channels, sample_rate, interleaved.len(), payload))
}

/// Write [`encode_wav`] output to `path`.
pub fn write_wav(path: &Path, sample_rate: u32, channels: u16, format: WavFormat, interleaved: &[f32]) -> Result<()> {
    std::fs::write(path, encode_wav(sample_rate, channels, format, interleaved)?)?;
    Ok(())
}

/// Write [`encode_wav_i16`] output to `path`.
pub fn write_wav_i16(
    path: &Path,
    sample_rate: u32,
    channels: u16,
    format: WavFormat,
    interleaved: &[i16],
) -> Result<()> {
    std::fs::write(path, encode_wav_i16(sample_rate, channels, format, interleaved)?)?;
    Ok(())
}
