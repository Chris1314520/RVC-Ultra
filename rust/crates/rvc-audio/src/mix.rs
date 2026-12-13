//! Channel mean, the mono mix of `_resample_tensor_gpu` / `_format_audio_tensor`
//! (`audio.mean(dim=0, keepdim=True)`).
//!
//! Two flavours, because Ultra runs the mean in two different places:
//! * [`mean_f32`]: float32 on the CPU (same-rate files, and the fp32 GPU fallback path).
//! * [`mean_fp16`]: float16 on the CUDA device, *before* resampling.

use crate::fp16::round_to_f16;
use half::f16;

/// float32 CPU mean. ATen sums the channels in order in float32 and then divides by the
/// channel count (`sum_out(...).div_(n)`).
pub fn mean_f32(channels: &[Vec<f32>]) -> Vec<f32> {
    let Some(first) = channels.first() else { return Vec::new() };
    if channels.len() == 1 {
        return first.clone();
    }
    let n = channels.len() as f32;
    (0..first.len()).map(|t| channels.iter().fold(0.0_f32, |acc, c| acc + c[t]) / n).collect()
}

/// float16 CUDA mean of float32 input cast to float16 first (`audio.to(cuda, float16)`, round to
/// nearest even). The CUDA mean kernel accumulates in float32, multiplies by `1/n` as a float32
/// and rounds to float16 once. A single channel is just the cast. The result is returned as the
/// float32 values that the float16 numbers widen to; see [`mean_fp16`] for the `f16` form.
pub fn mean_fp16_wide(channels: &[Vec<f32>]) -> Vec<f32> {
    let Some(first) = channels.first() else { return Vec::new() };
    if channels.len() == 1 {
        return first.iter().map(|&v| round_to_f16(v)).collect();
    }
    let factor = 1.0_f32 / channels.len() as f32;
    (0..first.len())
        .map(|t| round_to_f16(channels.iter().fold(0.0_f32, |acc, c| acc + round_to_f16(c[t])) * factor))
        .collect()
}

/// [`mean_fp16_wide`] as float16 values.
pub fn mean_fp16(channels: &[Vec<f32>]) -> Vec<f16> {
    mean_fp16_wide(channels).into_iter().map(f16::from_f32).collect()
}
