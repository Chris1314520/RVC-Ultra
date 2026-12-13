//! `torchaudio.transforms.Resample(orig, new)` with its defaults, as `infer/audio.py` uses it.
//!
//! Ultra resamples on CUDA in float16 (`_AUDIO_DTYPE`): the input is cast to float16, the
//! channels are averaged in float16, the kernel is built with `dtype=torch.float16` and the
//! strided convolution runs in float16. [`Precision`] selects which of torchaudio's dtype
//! behaviours is reproduced; see [`kernel`] for how each kernel is built.
//!
//! Application is `_apply_sinc_resample_kernel`: zero-pad `width` on the left and
//! `width + orig` on the right, convolve with stride `orig` against `new` phase kernels, interleave
//! the phases, and keep `ceil(new * length / orig)` samples.

pub mod kernel;

use crate::fp16::round_to_f16;
use anyhow::Result;
use half::f16;
pub use kernel::Kernel;

/// Which dtype behaviour of torchaudio to reproduce.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    /// `Resample(o, n)` on float32: float32 kernel (built with torchaudio's float32 phase quirk),
    /// float32 accumulation in tap order with fused multiply-add. Bit-identical to torch.
    F32,
    /// `Resample(o, n, dtype=float64)`: float64 kernel and accumulation; the result is returned
    /// as `f32`.
    F64,
    /// Ultra's CUDA float16 path: input rounded to float16, float16 kernel, float32 accumulation
    /// in tap order, one rounding to float16. Outputs are exactly float16-representable. Matches
    /// the GPU to within one float16 step on a few samples in ten thousand.
    Fp16Compat,
}

/// A prepared resampler for one ratio; reuse it across channels and files.
#[derive(Clone, Debug)]
pub struct Resampler {
    kernel: Kernel,
    precision: Precision,
    /// Every phase's taps zero-padded to one common length, `[new][padded_len]`, for the
    /// side-by-side interior path. A zero tap leaves a float32 accumulator unchanged.
    padded: Vec<f64>,
    padded_len: usize,
}

impl Resampler {
    pub fn new(orig_freq: u32, new_freq: u32, precision: Precision) -> Result<Self> {
        let kernel = Kernel::build(orig_freq, new_freq, precision)?;
        let padded_len = kernel.rows.iter().map(|r| r.taps.len()).max().unwrap_or(0);
        let mut padded = vec![0.0; kernel.new * padded_len];
        for (phase, row) in kernel.rows.iter().enumerate() {
            padded[phase * padded_len..][..row.taps.len()].copy_from_slice(&row.taps);
        }
        Ok(Self { kernel, precision, padded, padded_len })
    }

    pub fn kernel(&self) -> &Kernel {
        &self.kernel
    }

    pub fn precision(&self) -> Precision {
        self.precision
    }

    /// `ceil(new * len / orig)`, computed as torchaudio does (float64 division, then ceil).
    pub fn output_len(&self, input_len: usize) -> usize {
        ((self.kernel.new as u64 * input_len as u64) as f64 / self.kernel.orig as f64).ceil() as usize
    }

    /// Resample one channel. In [`Precision::Fp16Compat`] the input is first rounded to float16
    /// and the returned values are float16-representable.
    pub fn process(&self, input: &[f32]) -> Vec<f32> {
        match self.precision {
            Precision::Fp16Compat => {
                let rounded: Vec<f32> = input.iter().map(|&v| round_to_f16(v)).collect();
                self.convolve(&rounded, round_to_f16)
            }
            Precision::F32 | Precision::F64 => self.convolve(input, |acc| acc),
        }
    }

    /// [`Resampler::process`] for input that already holds float16-representable values (the output
    /// of [`crate::mix::mean_fp16_wide`]): skips the input rounding pass.
    pub fn process_prerounded(&self, input: &[f32]) -> Vec<f32> {
        match self.precision {
            Precision::Fp16Compat => self.convolve(input, round_to_f16),
            Precision::F32 | Precision::F64 => self.process(input),
        }
    }

    /// Resample float16 samples (the on-device representation of Ultra's loader) to float16.
    /// Only meaningful in [`Precision::Fp16Compat`]; other precisions round the result to float16.
    pub fn process_half(&self, input: &[f16]) -> Vec<f16> {
        let wide: Vec<f32> = input.iter().map(|v| v.to_f32()).collect();
        self.convolve(&wide, round_to_f16).into_iter().map(f16::from_f32).collect()
    }

    /// Resample every channel.
    pub fn process_channels(&self, channels: &[Vec<f32>]) -> Vec<Vec<f32>> {
        channels.iter().map(|c| self.process(c)).collect()
    }

    fn convolve(&self, x: &[f32], finish: impl Fn(f32) -> f32 + Sync) -> Vec<f32> {
        let target = self.output_len(x.len());
        let threads = if target >= PARALLEL_MIN_OUTPUTS {
            std::thread::available_parallelism().map_or(1, |n| n.get()).min(MAX_THREADS)
        } else {
            1
        };
        if threads == 1 {
            return self.convolve_range(x, 0..target, &finish);
        }
        let chunk = target.div_ceil(threads);
        std::thread::scope(|scope| {
            let finish = &finish;
            let workers: Vec<_> = (0..threads)
                .map(|n| (n * chunk, ((n + 1) * chunk).min(target)))
                .filter(|(from, to)| from < to)
                .map(|(from, to)| scope.spawn(move || self.convolve_range(x, from..to, finish)))
                .collect();
            workers.into_iter().flat_map(|w| w.join().expect("resampler worker panicked")).collect()
        })
    }

    fn convolve_range(&self, x: &[f32], range: std::ops::Range<usize>, finish: &impl Fn(f32) -> f32) -> Vec<f32> {
        let k = &self.kernel;
        let width = k.width as i64;
        let first_tap = |j: usize| ((j / k.new) * k.orig + k.rows[j % k.new].start) as i64 - width;
        let mut out = Vec::with_capacity(range.len());
        let mut j = range.start;
        while j < range.end {
            // Outputs are independent; running LANES of them side by side hides the latency of the
            // sequential accumulation without changing its order within any one output.
            let firsts: [i64; LANES] = std::array::from_fn(|l| first_tap((j + l).min(range.end - 1)));
            let interior = firsts.iter().all(|&f| f >= 0 && f as usize + self.padded_len <= x.len());
            if self.precision != Precision::F64 && j + LANES <= range.end && interior {
                let rows: [&[f64]; LANES] = std::array::from_fn(|l| {
                    let phase = (j + l) % k.new;
                    &self.padded[phase * self.padded_len..][..self.padded_len]
                });
                let windows: [&[f32]; LANES] = std::array::from_fn(|l| &x[firsts[l] as usize..][..self.padded_len]);
                let mut acc = [0.0_f32; LANES];
                for t in 0..self.padded_len {
                    for l in 0..LANES {
                        acc[l] = fma_f32(acc[l], rows[l][t], windows[l][t]);
                    }
                }
                out.extend(acc.map(finish));
                j += LANES;
            } else {
                out.push(finish(self.output_at(x, j, firsts[0])));
                j += 1;
            }
        }
        out
    }

    /// One output sample, with taps that fall into the zero padding skipped.
    fn output_at(&self, x: &[f32], j: usize, first: i64) -> f32 {
        let row = &self.kernel.rows[j % self.kernel.new];
        let skip = (-first).max(0) as usize;
        let stop = row.taps.len().min((x.len() as i64 - first).max(0) as usize);
        let taps = row.taps.get(skip..stop).unwrap_or_default();
        let window = &x[(first + skip as i64).max(0) as usize..][..taps.len()];
        if self.precision == Precision::F64 { dot_f64(taps, window) as f32 } else { dot_f32(taps, window) }
    }
}

/// Outputs computed side by side in the interior of the signal.
const LANES: usize = 8;
/// Below this many outputs a single thread is faster than spawning workers.
const PARALLEL_MIN_OUTPUTS: usize = 200_000;
const MAX_THREADS: usize = 8;

/// `fma(w, x, acc)` rounded once to float32: the product of two float32 values is exact in
/// float64, so adding it there and rounding to float32 is a fused multiply-add (up to a double
/// rounding that needs a 2^-29 coincidence).
fn fma_f32(acc: f32, w: f64, x: f32) -> f32 {
    (f64::from(acc) + w * f64::from(x)) as f32
}

/// Sequential float32 accumulation with a fused multiply-add per tap, in tap order. This is what
/// torch's float32 convolution does bit for bit (CPU and CUDA alike, on 12 of the 13 ratios
/// tested; the exception, 8000 -> 16000, differs by one sample in 24000), and what the float16
/// CUDA convolution does to within a float16 step. The fma is evaluated in float64 (the product of
/// two float32 values is exact there), rounded once to float32.
fn dot_f32(taps: &[f64], x: &[f32]) -> f32 {
    taps.iter().zip(x).fold(0.0_f32, |acc, (&w, &s)| fma_f32(acc, w, s))
}

fn dot_f64(taps: &[f64], x: &[f32]) -> f64 {
    taps.iter().zip(x).fold(0.0_f64, |acc, (&w, &s)| acc + w * f64::from(s))
}

/// One-shot resample of a single channel (builds the kernel each call).
pub fn resample(input: &[f32], orig_freq: u32, new_freq: u32, precision: Precision) -> Result<Vec<f32>> {
    if orig_freq == new_freq {
        return Ok(input.to_vec());
    }
    Ok(Resampler::new(orig_freq, new_freq, precision)?.process(input))
}
