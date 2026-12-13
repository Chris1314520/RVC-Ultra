//! The polyphase sinc kernel of `torchaudio.transforms.Resample`
//! (`_get_sinc_resample_kernel` in `torchaudio/functional/functional.py`, torchaudio 2.7.1),
//! with the defaults `sinc_interp_hann`, `lowpass_filter_width=6`, `rolloff=0.99`.
//!
//! torchaudio builds the kernel with plain tensor arithmetic, so *which dtype each step runs in
//! decides the result*. Three flavours are reproduced, all verified bit for bit against the
//! kernels torchaudio produces in the RVC kit runtime:
//!
//! * [`Precision::F32`]: `Resample(o, n)`. The index grid is float64, but the first phase term
//!   `arange(0, -new, -1) / new` is an *int64 tensor divided by an int*, i.e. computed in
//!   **float32** (the default dtype) before it is promoted and added to the float64 grid. That
//!   rounding is visible (up to ~6e-6 in a tap) and is reproduced. The finished kernel is cast
//!   to float32.
//! * [`Precision::F64`]: `Resample(o, n, dtype=torch.float64)`; every step in float64.
//! * [`Precision::Fp16Compat`]: `Resample(o, n, dtype=torch.float16)` as Ultra builds it. The
//!   kernel is built on the CPU (before `.to(cuda)`), **entirely in float16 arithmetic**: every
//!   elementary operation rounds its result to float16 (computed in float32 internally, the
//!   CPU's opmath). Nothing is computed in float64 and rounded once at the end.

use super::Precision;
use anyhow::{Result, bail};
use half::f16;

pub(crate) const LOWPASS_FILTER_WIDTH: u32 = 6;
pub(crate) const ROLLOFF: f64 = 0.99;
/// Taps smaller than this at the ends of a row are dropped. They only occur where torchaudio's
/// clamp saturates (weight ~1e-17 in float32, exactly 0 in float16), so the result changes by
/// less than 1e-12 of the input level.
const TRIM_BELOW: f64 = 1e-12;
/// Refuse ratios whose dense kernel would take unreasonably long to build (torchaudio would
/// allocate the same dense tensor).
const MAX_KERNEL_EVALUATIONS: u64 = 600_000_000;

/// One output phase: the non-negligible taps and where they start in the dense kernel.
#[derive(Clone, Debug)]
pub(crate) struct Row {
    pub start: usize,
    pub taps: Vec<f64>,
}

/// The kernel for one `(orig, new)` ratio, already divided by their gcd.
#[derive(Clone, Debug)]
pub struct Kernel {
    /// Input hop per output block (`orig_freq // gcd`).
    pub orig: usize,
    /// Output samples per block, the number of phases (`new_freq // gcd`).
    pub new: usize,
    /// Left/right reach of the filter in input samples.
    pub width: usize,
    /// Dense kernel length per phase, `2 * width + orig`.
    pub len: usize,
    pub(crate) rows: Vec<Row>,
}

impl Kernel {
    /// Build the kernel for resampling `orig_freq` -> `new_freq` Hz.
    pub fn build(orig_freq: u32, new_freq: u32, precision: Precision) -> Result<Self> {
        if orig_freq == 0 || new_freq == 0 {
            bail!("sample rates must be positive ({orig_freq} -> {new_freq})");
        }
        let g = gcd(orig_freq, new_freq);
        let (orig, new) = ((orig_freq / g) as usize, (new_freq / g) as usize);
        let base_freq = orig.min(new) as f64 * ROLLOFF;
        let width = ((f64::from(LOWPASS_FILTER_WIDTH) * orig as f64) / base_freq).ceil() as usize;
        let len = 2 * width + orig;
        if (new as u64).saturating_mul(len as u64) > MAX_KERNEL_EVALUATIONS {
            bail!("resampling {orig_freq} -> {new_freq} Hz needs a {new} x {len} kernel; refusing");
        }
        let tap = TapFn::new(orig, new, base_freq, precision);
        let rows = (0..new)
            .map(|phase| {
                let dense: Vec<f64> = (0..len).map(|k| tap.eval(phase, k as i64 - width as i64)).collect();
                let first = dense.iter().position(|v| v.abs() >= TRIM_BELOW).unwrap_or(0);
                let last = dense.iter().rposition(|v| v.abs() >= TRIM_BELOW).map_or(0, |p| p + 1);
                Row { start: first, taps: dense[first..last.max(first)].to_vec() }
            })
            .collect();
        Ok(Self { orig, new, width, len, rows })
    }

    /// The dense `[new][len]` kernel (zeros where taps were trimmed), row-major, as torchaudio
    /// returns it. Values are exactly representable in the precision's own type.
    pub fn dense(&self) -> Vec<f64> {
        let mut out = vec![0.0; self.new * self.len];
        for (phase, row) in self.rows.iter().enumerate() {
            let at = phase * self.len + row.start;
            out[at..at + row.taps.len()].copy_from_slice(&row.taps);
        }
        out
    }
}

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// Evaluates single kernel taps for a fixed ratio and precision.
struct TapFn {
    orig: usize,
    new: usize,
    base_freq: f64,
    scale: f64,
    precision: Precision,
}

impl TapFn {
    fn new(orig: usize, new: usize, base_freq: f64, precision: Precision) -> Self {
        Self { orig, new, base_freq, scale: base_freq / orig as f64, precision }
    }

    /// Tap `i` (input offset, `-width ..`) of output phase `phase`.
    fn eval(&self, phase: usize, i: i64) -> f64 {
        match self.precision {
            Precision::F32 => f64::from(self.wide(phase, i, true) as f32),
            Precision::F64 => self.wide(phase, i, false),
            Precision::Fp16Compat => f64::from(self.half(phase, i).to_f32()),
        }
    }

    /// float64 pipeline. `phase_in_f32` reproduces `arange(0, -new, -1) / new` being float32.
    fn wide(&self, phase: usize, i: i64, phase_in_f32: bool) -> f64 {
        use std::f64::consts::PI;
        let lw = f64::from(LOWPASS_FILTER_WIDTH);
        let idx = i as f64 / self.orig as f64;
        let phase_term = if phase_in_f32 {
            f64::from((-(phase as i64)) as f32 / self.new as f32)
        } else {
            (-(phase as i64)) as f64 / self.new as f64
        };
        let t = ((phase_term + idx) * self.base_freq).clamp(-lw, lw);
        let c = (t * PI / lw / 2.0).cos();
        let window = c * c;
        let t = t * PI;
        let sinc = if t == 0.0 { 1.0 } else { t.sin() / t };
        sinc * (window * self.scale)
    }

    /// float16 pipeline: every torch op is float32 arithmetic rounded to float16.
    fn half(&self, phase: usize, i: i64) -> f16 {
        use std::f32::consts::PI;
        let h = f16::from_f32;
        let lw = LOWPASS_FILTER_WIDTH as f32;
        let idx = h(h(i as f32).to_f32() / self.orig as f32);
        let phase_term = h(h(-(phase as f32)).to_f32() / self.new as f32);
        let t = h(phase_term.to_f32() + idx.to_f32());
        let t = h(t.to_f32() * self.base_freq as f32);
        let t = h(t.to_f32().clamp(-lw, lw));
        let a = h(t.to_f32() * PI);
        let a = h(a.to_f32() / lw);
        let a = h(a.to_f32() / 2.0);
        let c = h(a.to_f32().cos());
        let window = h(c.to_f32() * c.to_f32());
        let t = h(t.to_f32() * PI);
        let sinc = if t.to_f32() == 0.0 { h(1.0) } else { h(h(t.to_f32().sin()).to_f32() / t.to_f32()) };
        let ws = h(window.to_f32() * self.scale as f32);
        h(sinc.to_f32() * ws.to_f32())
    }
}
