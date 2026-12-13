//! The NSF vocoder's sine source and the window arithmetic of centre-only vocoding,
//! mirroring `infer/module/models.py` (`SineGen`, `GeneratorNSF.forward`).
//!
//! # Why an exact `f64` phase is legitimate
//!
//! `SineGen` (harmonic_num = 0, so there is one component and its random initial phase is
//! always 0: `rand_ini[:, 0] = 0`) builds the phase of sample `o` as
//!
//! ```text
//! rad_values   = (f0 / sr) % 1                              # per frame, nearest-upsampled by upp
//! tmp_over_one = cumsum(rad_values over frames) * upp       # per frame, linearly interpolated
//! tmp_over_one %= 1
//! cumsum_shift = -1 wherever tmp_over_one drops from one sample to the next
//! sine         = sin(2 pi * cumsum(rad_values_upsampled + cumsum_shift))
//! ```
//!
//! `cumsum_shift` is a whole number at every sample (0 or -1), so the argument of `sin`
//! differs from `2 pi * cumsum(rad_values_upsampled)` by a whole number of cycles, and
//! `sin(2 pi (x + n)) = sin(2 pi x)` for every integer `n`. The shift exists only to keep
//! the running sum small, because it is accumulated in `f32`, where a sum of several
//! thousand cycles would lose the fractional part. The same holds for the `% 1` on
//! `rad_values` (it removes whole cycles from each increment). Neither changes the value
//! of the sine, so the result is the same function of `f0` whether or not they are
//! applied, and an exact `f64` phase computes it without them and without their `f32`
//! rounding. (The interpolated `tmp_over_one` only decides where the shifts fall; being
//! integers they cancel whatever the decision. The test `matches_the_f32_algorithm_with_wrap_shifts`
//! runs the Python algorithm in `f32` and compares.)
//!
//! Because every frame's increment is constant, the cumulative sum has a closed form, so
//! the sine of any window of samples needs no pass over the samples before it:
//! `phase(o) = upp * sum(rad[m'] for m' < m) + (j + 1) * rad[m]` for `o = m * upp + j`.

use std::f64::consts::TAU;

/// `SineGen`'s `sine_amp`: amplitude of the sine in voiced frames.
pub const SINE_AMP: f32 = 0.1;
/// `SineGen`'s `noise_std`: standard deviation of the additive noise in voiced frames.
/// (In unvoiced frames the noise has standard deviation `SINE_AMP / 3`.)
pub const NOISE_STD: f32 = 0.003;

/// Fewest samples worth a thread of their own.
const PARALLEL_MIN: usize = 1 << 17;

/// The sine source for one sample rate and upsampling factor (the product of the vocoder's
/// upsample rates).
#[derive(Clone, Copy, Debug)]
pub struct SineGen {
    sample_rate: f64,
    upp: usize,
}

impl SineGen {
    pub fn new(sample_rate: u32, upp: usize) -> Self {
        assert!(upp > 0, "upsampling factor must be positive");
        Self { sample_rate: f64::from(sample_rate), upp }
    }

    pub fn upp(&self) -> usize {
        self.upp
    }

    /// Cycles accumulated before each frame: `before[m] = sum(rad[m'] for m' < m)`, with
    /// `rad = (f0 / sr) % 1`.
    fn cycles_before(&self, f0: &[f32]) -> Vec<f64> {
        let mut before = Vec::with_capacity(f0.len());
        let mut total = 0.0f64;
        for &f in f0 {
            before.push(total);
            total += self.rad(f);
        }
        before
    }

    fn rad(&self, f0: f32) -> f64 {
        (f64::from(f0) / self.sample_rate).rem_euclid(1.0)
    }

    /// The whole source, `f0.len() * upp` samples. `noise` is the `randn_like` draw over all of
    /// them (`noise.1` of a recording). Output is `SineGen.forward`'s `sine_waves`.
    pub fn generate(&self, f0: &[f32], noise: &[f32]) -> Vec<f32> {
        self.generate_window(f0, 0, noise)
    }

    /// Samples `first .. first + noise.len()` of the source, identical to the same slice of
    /// [`generate`](Self::generate) given the matching slice of the full noise draw. The phase
    /// still accumulates over every frame before the window (cheaply, per frame). Every sample is
    /// computed on its own from the per-frame table, so long windows are split over the available
    /// cores without changing a single value.
    pub fn generate_window(&self, f0: &[f32], first: usize, noise: &[f32]) -> Vec<f32> {
        assert!(first + noise.len() <= f0.len() * self.upp, "window runs past the end of f0");
        let before = self.cycles_before(f0);
        let mut out = vec![0.0f32; noise.len()];
        crate::par::rows_mut(&mut out, 1, PARALLEL_MIN, |start, block| {
            self.fill(f0, &before, first + start, &noise[start..start + block.len()], block);
        });
        out
    }

    /// `out[k]` = source sample `first + k`.
    fn fill(&self, f0: &[f32], before: &[f64], first: usize, noise: &[f32], out: &mut [f32]) {
        let unvoiced_noise = SINE_AMP / 3.0;
        for (k, (&n, slot)) in noise.iter().zip(out).enumerate() {
            let o = first + k;
            let (frame, step) = (o / self.upp, o % self.upp);
            *slot = if f0[frame] > 0.0 {
                let cycles = before[frame] * self.upp as f64 + (step + 1) as f64 * self.rad(f0[frame]);
                let sine = (TAU * cycles.rem_euclid(1.0)).sin() as f32;
                sine * SINE_AMP + NOISE_STD * n
            } else {
                unvoiced_noise * n
            };
        }
    }
}

/// What centre-only vocoding does to one chunk: `GeneratorNSF.forward` with `offline_pad_samples`.
///
/// The caller wants `offline_pad_samples` (RVC's `t_pad_tgt`) dropped from both ends of the
/// audio. Instead of vocoding the margins and throwing them away, the vocoder is given only the
/// frames `skip_frames .. frames - skip_frames` (and the matching source samples) and trims
/// `trim_samples` from both ends of what it produces. In both cases the part kept is the same
/// samples; `skip_frames` is chosen so that the cut cannot reach them (`center_halo_frames`
/// in `infer/module/center_halo.py` proves how far a cut spreads).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CenterPlan {
    /// Frames dropped from each end before the vocoder (0: vocode everything).
    pub skip_frames: usize,
    /// Samples dropped from each end of the vocoder's output.
    pub trim_samples: usize,
}

impl CenterPlan {
    /// Source samples dropped from each end with the skipped frames.
    pub fn skipped_samples(&self, upp: usize) -> usize {
        self.skip_frames * upp
    }

    /// Frames the vocoder sees.
    pub fn vocoder_frames(&self, frames: usize) -> usize {
        frames - 2 * self.skip_frames
    }

    /// Length of the final audio, or `None` if the margins eat all of it.
    pub fn output_len(&self, frames: usize, upp: usize) -> Option<usize> {
        (self.vocoder_frames(frames) * upp).checked_sub(2 * self.trim_samples).filter(|&n| n > 0)
    }
}

/// The window arithmetic of `GeneratorNSF.forward`:
///
/// ```python
/// skip = offline_pad_samples // self.upp - self.offline_center_halo
/// if skip > 0 and 2 * offline_pad_samples < x.size(-1) * self.upp:
///     skipped_samples = skip * self.upp           # x[:, :, skip:-skip], har_source[skipped:-skipped]
/// remaining = offline_pad_samples - skipped_samples
/// if remaining > 0: x = x[:, :, remaining:-remaining]
/// ```
///
/// `halo` is the voice's `offline_center_halo` (`None` for -1: the decoder graph was not admitted,
/// or the voice has no pitch and uses the plain `Generator`, which has no centre-only path), and
/// `pad` is `offline_pad_samples` (0: no margins to drop).
pub fn center_plan(frames: usize, upp: usize, pad: usize, halo: Option<usize>) -> CenterPlan {
    let skip = halo.and_then(|h| (pad / upp).checked_sub(h)).filter(|&s| s > 0 && 2 * pad < frames * upp);
    let skip_frames = skip.unwrap_or(0);
    CenterPlan { skip_frames, trim_samples: pad - skip_frames * upp }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::noise::Rng;

    /// f0 with pitch glides, one value per 10 ms frame, and silent gaps if `gaps`.
    fn test_f0(frames: usize, seed: u64, gaps: bool) -> Vec<f32> {
        let mut rng = Rng::seeded(seed);
        let mut f0 = Vec::with_capacity(frames);
        let (mut hz, mut voiced) = (180.0f64, true);
        for _ in 0..frames {
            if gaps && rng.next_f64() < 0.03 {
                voiced = !voiced;
            }
            hz = (hz + 6.0 * rng.next_normal()).clamp(60.0, 900.0);
            f0.push(if voiced { hz as f32 } else { 0.0 });
        }
        f0
    }

    /// `SineGen.forward` as PyTorch runs it, in `f32`: wrap shifts, linear interpolation with
    /// `align_corners=True`, sequential cumsum. (The model draws `rand_ini[:, 0] = 0`.)
    fn python_f32(f0: &[f32], upp: usize, sr: f32, noise: &[f32]) -> Vec<f32> {
        let frames = f0.len();
        let len = frames * upp;
        let rad: Vec<f32> = f0.iter().map(|&f| (f / sr) % 1.0).collect();
        let mut frame_cumsum = Vec::with_capacity(frames);
        let mut total = 0.0f32;
        for &r in &rad {
            total += r;
            frame_cumsum.push(total * upp as f32);
        }
        let scale = (frames - 1) as f32 / (len - 1) as f32;
        let over_one: Vec<f32> = (0..len)
            .map(|o| {
                let src = o as f32 * scale;
                let i0 = (src as usize).min(frames - 1);
                let i1 = (i0 + 1).min(frames - 1);
                let lambda = src - i0 as f32;
                ((1.0 - lambda) * frame_cumsum[i0] + lambda * frame_cumsum[i1]) % 1.0
            })
            .collect();
        let mut phase = 0.0f32;
        let mut out = Vec::with_capacity(len);
        for o in 0..len {
            let shift = if o > 0 && over_one[o] - over_one[o - 1] < 0.0 { -1.0 } else { 0.0 };
            phase += rad[o / upp] + shift;
            let sine = (phase * 2.0 * std::f32::consts::PI).sin() * SINE_AMP;
            let voiced = f0[o / upp] > 0.0;
            let amp = if voiced { NOISE_STD } else { SINE_AMP / 3.0 };
            out.push(if voiced { sine } else { 0.0 } + amp * noise[o]);
        }
        out
    }

    // Voiced frames only. In silent frames the interpolated `tmp_over_one` is constant, so its
    // rounding jitter (one f32 ulp, about 1e-3 at these magnitudes) decides the sign of the
    // difference at random and the f32 algorithm places spurious wrap shifts; they are whole
    // numbers and change nothing mathematically, but the large running sum then rounds coarsely.
    // The exact phase is the more accurate one there, so only voiced runs are compared tightly.
    #[test]
    fn matches_the_f32_algorithm_with_wrap_shifts() {
        let (upp, sr) = (40, 16_000);
        let f0 = test_f0(800, 3, false);
        let noise = Rng::seeded(4).normal_f32(f0.len() * upp);
        let ours = SineGen::new(sr, upp).generate(&f0, &noise);
        let theirs = python_f32(&f0, upp, sr as f32, &noise);
        let worst = ours.iter().zip(&theirs).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        // amplitude 0.1: the f32 algorithm's rounding drifts by about 1e-5 cycles over this length
        assert!(worst < 2e-4, "worst difference {worst}");
        assert!(ours.iter().any(|&x| x.abs() > 0.09), "the source should reach its amplitude");
    }

    #[test]
    fn closed_form_equals_the_per_sample_cumulative_sum() {
        let (upp, sr) = (48, 40_000u32);
        let f0 = test_f0(500, 5, true);
        let zeros = vec![0.0f32; f0.len() * upp];
        let ours = SineGen::new(sr, upp).generate(&f0, &zeros);
        let mut cycles = 0.0f64;
        for (o, &value) in ours.iter().enumerate() {
            let f = f0[o / upp];
            cycles += (f64::from(f) / f64::from(sr)) % 1.0;
            let expected = if f > 0.0 { ((TAU * cycles).sin() * 0.1) as f32 } else { 0.0 };
            assert!((value - expected).abs() < 2e-7, "sample {o}: {value} vs {expected}");
        }
    }

    #[test]
    fn a_window_equals_the_same_slice_of_the_whole() {
        let (upp, sr) = (40, 40_000);
        let f0 = test_f0(300, 9, true);
        let noise = Rng::seeded(10).normal_f32(f0.len() * upp);
        let gen_ = SineGen::new(sr, upp);
        let whole = gen_.generate(&f0, &noise);
        for (first, len) in [(0, 17), (123, 4000), (f0.len() * upp - 500, 500)] {
            let window = gen_.generate_window(&f0, first, &noise[first..first + len]);
            assert_eq!(window, whole[first..first + len]);
        }
    }

    #[test]
    fn unvoiced_frames_are_pure_noise_and_voiced_ones_carry_a_sine() {
        let upp = 10;
        let f0 = [0.0f32, 200.0];
        let noise = vec![1.0f32; 2 * upp];
        let out = SineGen::new(16_000, upp).generate(&f0, &noise);
        assert!(out[..upp].iter().all(|&x| (x - SINE_AMP / 3.0).abs() < 1e-7));
        // first voiced sample: phase 200/16000 cycles
        let first = (TAU * 200.0 / 16_000.0).sin() as f32 * 0.1 + NOISE_STD;
        assert!((out[upp] - first).abs() < 1e-6);
    }

    #[test]
    fn a_high_pitch_never_loses_its_phase_over_a_long_chunk() {
        // 60 s at 40 kHz, steady 997 Hz: after 2.4M samples the phase is 59 820 cycles
        let (upp, sr) = (400, 40_000);
        let f0 = vec![997.0f32; 6000];
        let tail = f0.len() * upp - 5;
        let noise = vec![0.0f32; 5];
        let out = SineGen::new(sr, upp).generate_window(&f0, tail, &noise);
        for (k, &value) in out.iter().enumerate() {
            let cycles = (tail + k + 1) as f64 * (997.0 / 40_000.0);
            assert!((f64::from(value) - 0.1 * (TAU * cycles.rem_euclid(1.0)).sin()).abs() < 1e-7);
        }
    }

    #[test]
    fn center_plan_reproduces_the_recorded_lengths() {
        // youzhan (48 kHz, upp 480, halo 10), 1098 frames, pad 144000: recorded output 239040
        let plan = center_plan(1098, 480, 144_000, Some(10));
        assert_eq!(plan, CenterPlan { skip_frames: 290, trim_samples: 4800 });
        assert_eq!(plan.output_len(1098, 480), Some(239_040));
        // kiki (40 kHz, upp 400, halo 11): recorded 199200
        let plan = center_plan(1098, 400, 120_000, Some(11));
        assert_eq!(plan, CenterPlan { skip_frames: 289, trim_samples: 4400 });
        assert_eq!(plan.output_len(1098, 400), Some(199_200));
    }

    #[test]
    fn center_plan_falls_back_to_full_vocoding() {
        // no halo (plain Generator or a decoder that was not admitted)
        assert_eq!(center_plan(1098, 400, 120_000, None), CenterPlan { skip_frames: 0, trim_samples: 120_000 });
        // chunk no longer than the margins: 2 * pad < length fails
        assert_eq!(center_plan(600, 400, 120_000, Some(11)).skip_frames, 0);
        // halo as wide as the margin: skip would be 0
        assert_eq!(center_plan(1098, 400, 120_000, Some(300)).skip_frames, 0);
        assert_eq!(center_plan(1098, 400, 120_000, Some(400)).skip_frames, 0);
        // no pad: nothing to drop
        assert_eq!(center_plan(1098, 400, 0, Some(11)), CenterPlan { skip_frames: 0, trim_samples: 0 });
    }

    #[test]
    fn output_length_is_none_when_the_margins_eat_the_chunk() {
        let plan = center_plan(600, 400, 120_000, None);
        assert_eq!(plan.output_len(600, 400), None); // 240000 samples, 2 * 120000 trimmed
    }
}
