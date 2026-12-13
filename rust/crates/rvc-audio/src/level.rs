//! The two peak policies around a conversion.
//!
//! * Input (`vc_single` in `infer/vc/modules.py`): after loading at 16 kHz, a recording whose
//!   peak exceeds 0.95 is scaled down to peak 0.95.
//! * Output (end of `Pipeline.pipeline` in `infer/vc/pipeline.py`): peak policy 0.99, then either
//!   the legacy int16 conversion or, for the float-PCM24 path, a float32 signal that the caller
//!   hands to soundfile as `PCM_24`.
//!
//! Python's arithmetic here is NumPy 1.x scalar arithmetic: `np.abs(a).max() / 0.95` on a
//! float32 array is a float64 scalar, and dividing/multiplying a float32 array by a scalar runs
//! in float32 (the scalar is cast to float32 first). The functions below follow that exactly.

use anyhow::{Result, bail};

/// `vc_single`'s input peak.
pub const INPUT_PEAK: f64 = 0.95;
/// `Pipeline.pipeline`'s output peak.
pub const OUTPUT_PEAK: f64 = 0.99;

/// `np.abs(a).max()`: NaN propagates, an empty slice has no maximum.
fn abs_max(audio: &[f32]) -> Option<f32> {
    let mut peak = f32::NEG_INFINITY;
    for &v in audio {
        if v.is_nan() {
            return Some(f32::NAN);
        }
        peak = peak.max(v.abs());
    }
    (!audio.is_empty()).then_some(peak)
}

/// `audio_max = np.abs(audio).max() / peak` as a float64 (NumPy 1.x float32-scalar / float rule).
fn audio_max(audio: &[f32], peak: f64) -> Option<f64> {
    abs_max(audio).map(|m| f64::from(m) / peak)
}

/// `vc_single`'s `if audio_max > 1: audio /= audio_max`, in place.
pub fn normalize_input_peak(audio: &mut [f32]) {
    if let Some(max) = audio_max(audio, INPUT_PEAK).filter(|&m| m > 1.0) {
        let divisor = max as f32;
        audio.iter_mut().for_each(|v| *v /= divisor);
    }
}

/// The legacy output path: `(audio * max_int16).astype(np.int16)` with
/// `max_int16 = 32768 / audio_max` when `audio_max > 1` (peak above 0.99), else `32768`.
/// `astype` truncates toward zero. After the 0.99 rule no sample can leave the int16 range.
pub fn output_int16(audio: &[f32]) -> Vec<i16> {
    let mut max_int16 = 32768.0_f64;
    if let Some(max) = audio_max(audio, OUTPUT_PEAK).filter(|&m| m > 1.0) {
        max_int16 /= max;
    }
    let scale = max_int16 as f32;
    audio.iter().map(|&v| (v * scale) as i16).collect()
}

/// The float path (`output_pcm24=True`): float32 audio, divided by `audio_max` only when the peak
/// exceeds 0.99. Python raises before opening any file if the audio contains NaN or infinity,
/// and so does this.
pub fn output_float_for_pcm24(audio: &[f32]) -> Result<Vec<f32>> {
    let Some(max) = audio_max(audio, OUTPUT_PEAK) else { return Ok(Vec::new()) };
    if !max.is_finite() {
        bail!("non-finite synthesized audio; no PCM24 file written");
    }
    if max > 1.0 {
        let divisor = max as f32;
        return Ok(audio.iter().map(|&v| v / divisor).collect());
    }
    Ok(audio.to_vec())
}
