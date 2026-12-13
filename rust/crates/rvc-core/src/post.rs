//! What RVC does with pitch, features and loudness between the networks
//! (`infer/vc/pipeline.py`): the f0 clean-up and quantisation at the end of
//! `Pipeline.get_f0`, the x2 feature upsampling and `protect` mix in `Pipeline.vc`, and
//! the loudness blend `change_rms`.
//!
//! The Python's dtypes decide the rounding, so they are kept: f0 is float64, features
//! and pitch fed to the synthesiser are float32, and `change_rms` runs entirely in float32
//! (`librosa.feature.rms` returns float32 whatever it is given).

use std::cmp::Ordering;

mod curve;
pub use curve::PitchCurve;

// --------------------------------------------------------------------------- f0

/// `f0_min` / `f0_max` of `Pipeline.get_f0`, in Hz.
pub const F0_MIN: f64 = 50.0;
pub const F0_MAX: f64 = 1100.0;

/// `1127 * np.log(1 + f / 700)`.
fn hz_to_mel(f: f64) -> f64 {
    1127.0 * (1.0 + f / 700.0).ln()
}

/// Pitch as the synthesiser takes it: the coarse 1..=255 bins and the continuous f0.
#[derive(Debug, Clone, PartialEq)]
pub struct Pitch {
    /// `f0_coarse` (the Python `int32`, widened).
    pub coarse: Vec<i64>,
    /// `f0bak`: the shifted f0 in Hz, which the pipeline casts to float32 (`pitchf`).
    pub continuous: Vec<f32>,
}

/// Fills unvoiced (`f0 == 0`) frames from the voiced ones, as
/// `f0[uv] = np.interp(np.where(uv)[0], np.where(~uv)[0], f0[~uv])`: linear in the frame
/// index between voiced frames, the nearest voiced value beyond the first and last.
/// With no voiced frame at all, `np.interp` raises and `get_f0` swallows it, so the
/// (all-zero) input stays unchanged.
pub fn interpolate_unvoiced(f0: &mut [f64]) {
    let n = f0.len();
    let mut prev: Option<usize> = None; // last voiced frame before the gap
    let mut i = 0;
    while i < n {
        if f0[i] != 0.0 {
            prev = Some(i);
            i += 1;
            continue;
        }
        // Unvoiced run i..end, bounded by the voiced frames `prev` and `end` (if any).
        let end = (i..n).find(|&k| f0[k] != 0.0);
        let (lo, hi) = (prev, end);
        if lo.is_none() && hi.is_none() {
            return; // nothing voiced: np.interp raises, get_f0 swallows it
        }
        for k in i..end.unwrap_or(n) {
            f0[k] = match (lo, hi) {
                (Some(l), Some(h)) => {
                    // NumPy: `slope * (x - xp[j]) + fp[j]`, `slope = (fp[j+1] - fp[j]) / (xp[j+1] - xp[j])`.
                    let slope = (f0[h] - f0[l]) / (h - l) as f64;
                    slope * (k - l) as f64 + f0[l]
                }
                (Some(l), None) => f0[l],
                (None, Some(h)) => f0[h],
                (None, None) => unreachable!(),
            };
        }
        i = end.unwrap_or(n);
    }
}

/// `np.rint` (half to even), then `.astype(np.int32)` of a value already clamped to 1..=255.
fn rint_to_coarse(mel: f64) -> i64 {
    if mel.is_nan() {
        return i32::MIN as i64; // what NumPy's cast of NaN gives on x86
    }
    mel.round_ties_even() as i64
}

/// The quantisation at the end of `get_f0`: mel-scale the (already shifted) f0, map
/// `[f0_min, f0_max]` onto 1..=255 and round half to even.
pub fn coarse_from_f0(f0: &[f64]) -> Vec<i64> {
    quantize(f0, hz_to_mel)
}

fn quantize(f0: &[f64], to_mel: impl Fn(f64) -> f64) -> Vec<i64> {
    let mel_min = to_mel(F0_MIN);
    let mel_max = to_mel(F0_MAX);
    f0.iter()
        .map(|&f| {
            let mut mel = to_mel(f);
            if mel > 0.0 {
                mel = (mel - mel_min) * 254.0 / (mel_max - mel_min) + 1.0;
            }
            // `f0_mel[f0_mel <= 1] = 1; f0_mel[f0_mel > 255] = 255` (NaN passes through both).
            rint_to_coarse(mel.clamp(1.0, 255.0))
        })
        .collect()
}

/// Everything `Pipeline.get_f0` does after the raw f0 (RMVPE, thresholded to 0 when
/// unvoiced): fill unvoiced frames, shift by `f0_up_key` semitones, quantise.
///
/// `raw` is float64 as RMVPE and parselmouth produce it. FCPE returns float32, which would make
/// the Python do its arithmetic in float32; that variant is not reproduced here.
pub fn process_f0(raw: &[f64], f0_up_key: f64) -> Pitch {
    let f0 = shifted_f0(raw, f0_up_key);
    Pitch { coarse: coarse_from_f0(&f0), continuous: f0.iter().map(|&v| v as f32).collect() }
}

fn shifted_f0(raw: &[f64], f0_up_key: f64) -> Vec<f64> {
    let mut f0 = raw.to_vec();
    interpolate_unvoiced(&mut f0);
    let shift = 2f64.powf(f0_up_key / 12.0);
    for v in &mut f0 {
        *v *= shift;
    }
    f0
}

// --------------------------------------------------------------------------- features

/// `F.interpolate(feats.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)` on frame-major
/// `[frames][dim]` data: nearest-neighbour, so every frame is repeated twice.
pub fn upsample2x(feats: &[f32], dim: usize) -> Vec<f32> {
    if dim == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(feats.len() * 2);
    for frame in feats.chunks_exact(dim) {
        out.extend_from_slice(frame);
        out.extend_from_slice(frame);
    }
    out
}

/// The `protect` blend of `Pipeline.vc` (applied when `protect < 0.5` and f0 is in use):
///
/// ```text
/// pitchff = pitchf.clone(); pitchff[pitchf > 0] = 1; pitchff[pitchf < 1] = protect
/// feats = feats * pitchff + feats0 * (1 - pitchff)
/// ```
///
/// Voiced frames keep the retrieved features, unvoiced ones fall back towards the raw
/// features `feats0`. Note that the second mask reads the *original* `pitchf`, so a pitch
/// strictly between 0 and 1 gets `protect`, not 1. `protect` is rounded to float32, as when
/// it is assigned into the float32 tensor.
///
/// `feats` and `feats0` are `[frames][dim]`, `pitchf` has one value per frame. The Python
/// fails to broadcast when the frame counts differ, so this returns `None` then.
pub fn protect_mix(feats: &[f32], feats0: &[f32], pitchf: &[f32], protect: f64, dim: usize) -> Option<Vec<f32>> {
    if dim == 0 || feats.len() != feats0.len() || feats.len() != pitchf.len() * dim {
        return None;
    }
    let protect = protect as f32;
    let mut out = Vec::with_capacity(feats.len());
    for ((a, b), &pf) in feats.chunks_exact(dim).zip(feats0.chunks_exact(dim)).zip(pitchf) {
        let weight = protect_weight(pf, protect);
        let rest = 1.0 - weight;
        out.extend(a.iter().zip(b).map(|(&x, &y)| x * weight + y * rest));
    }
    Some(out)
}

/// The `pitchff` weight of one frame in [`protect_mix`]: 1 when voiced, `protect` otherwise.
pub fn protect_weight(pf: f32, protect: f32) -> f32 {
    if pf >= 1.0 {
        1.0
    } else if pf < 1.0 {
        protect
    } else {
        pf // NaN stays NaN
    }
}

// --------------------------------------------------------------------------- change_rms

/// numpy's `pairwise_sum` for float32 (`loops_utils.h.src`): eight interleaved accumulators
/// up to 128 elements, otherwise split in two at a multiple of eight.
fn pairwise_sum(a: &[f32]) -> f32 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.0f32;
        for &v in a {
            res += v;
        }
        res
    } else if n <= 128 {
        let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
        let mut i = 8;
        while i < n - n % 8 {
            for j in 0..8 {
                r[j] += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let mut half = n / 2;
        half -= half % 8;
        pairwise_sum(&a[..half]) + pairwise_sum(&a[half..])
    }
}

/// `np.sum` of a contiguous float32 array: NumPy's iterator hands the reduction loop at most
/// 8192 elements at a time (its buffer size), each chunk is summed pairwise and the chunk sums are
/// accumulated left to right. (Found by experiment: a plain pairwise sum differs for n > 8192.)
fn numpy_sum(a: &[f32]) -> f32 {
    const BUFFER: usize = 8192;
    a.chunks(BUFFER).fold(0.0f32, |acc, chunk| acc + pairwise_sum(chunk))
}

/// `librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop)[0]` with its defaults
/// (`center=True`, `pad_mode="constant"`, `dtype=float32`): the signal is zero-padded by half a
/// frame on both sides, each frame's squares are computed and averaged in float32, then the
/// square root. A float64 `y` is first rounded to float32 (that is what `dtype` does).
pub fn librosa_rms<T: Copy + Into<f64> + Sync>(y: &[T], frame_length: usize, hop: usize) -> Vec<f32> {
    let pad = frame_length / 2;
    let frames = 1 + y.len() / hop;
    let mut out = vec![0.0f32; frames];
    // frames are independent: split them over the threads, each with its own scratch
    crate::par::rows_mut(&mut out, 1, (1 << 20) / frame_length.max(1) + 1, |first, block| {
        let mut squares = vec![0.0f32; frame_length];
        for (k, o) in (first..).zip(block.iter_mut()) {
            // Frame k covers padded[k*hop .. k*hop + frame_length], padded[i] = y[i - pad].
            let start = (k * hop) as isize - pad as isize;
            for (i, s) in squares.iter_mut().enumerate() {
                let idx = start + i as isize;
                *s = if idx >= 0 && (idx as usize) < y.len() {
                    let v = y[idx as usize].into() as f32;
                    v * v
                } else {
                    0.0
                };
            }
            *o = (numpy_sum(&squares) / frame_length as f32).sqrt();
        }
    });
    out
}

/// `F.interpolate(x.unsqueeze(0), size=out_len, mode="linear")` in float32 (`align_corners=False`),
/// following ATen's CPU kernel: the scale is `in/out` in float32, the source position
/// `scale * (dst + 0.5) - 0.5` clamped at 0, and the two neighbours are weighted in float32.
pub fn linear_resize(src: &[f32], out_len: usize) -> Vec<f32> {
    let scale = n_over(src.len(), out_len);
    (0..out_len).map(|dst| linear_at(src, scale, dst)).collect()
}

/// `in / out` in float32, the scale of [`linear_resize`].
fn n_over(n: usize, out_len: usize) -> f32 {
    n as f32 / out_len as f32
}

/// Output `dst` of [`linear_resize`] with `scale` from [`n_over`].
#[inline]
fn linear_at(src: &[f32], scale: f32, dst: usize) -> f32 {
    let n = src.len();
    let pos = scale * (dst as f32 + 0.5) - 0.5;
    let pos = if pos < 0.0 { 0.0 } else { pos };
    let i0 = pos as usize;
    let i1 = if i0 + 1 < n { i0 + 1 } else { i0 };
    let l1 = (pos - i0 as f32).clamp(0.0, 1.0);
    let l0 = 1.0 - l1;
    l0 * src[i0] + l1 * src[i1]
}

/// `change_rms(data1, sr1, data2, sr2, rate)` of `infer/vc/pipeline.py`: scales the converted
/// audio `data2` so its loudness follows the source `data1` (`rate` is data2's share:
/// 0 = follow the source completely, 1 = leave it alone).
///
/// Loudness is `librosa.feature.rms` with `frame_length = sr // 2 * 2` and `hop = sr // 2`
/// (one value per half second), stretched linearly to `data2`'s length; the gain is
/// `rms1^(1-rate) * max(rms2, 1e-6)^(rate-1)`. `data1` is the float64 high-passed input,
/// `data2` the float32 synthesis, and the result is float32 like the Python's in-place update.
///
/// Returns `None` where the Python raises: a sample rate below 2 or empty `data2`.
pub fn change_rms(data1: &[f64], sr1: usize, data2: &[f32], sr2: usize, rate: f64) -> Option<Vec<f32>> {
    if sr1 < 2 || sr2 < 2 || data2.is_empty() {
        return None;
    }
    let rms1 = librosa_rms(data1, sr1 / 2 * 2, sr1 / 2);
    let rms2 = librosa_rms(data2, sr2 / 2 * 2, sr2 / 2);
    // `torch.tensor(1 - rate)` is a float32 scalar.
    let e1 = (1.0 - rate) as f32;
    let e2 = (rate - 1.0) as f32;
    let floor = 1e-6f32;
    let (s1, s2) = (n_over(rms1.len(), data2.len()), n_over(rms2.len(), data2.len()));
    // both envelopes stretched to data2's length on the fly ([`linear_resize`] value by value)
    // and two powers per output sample: split over the threads
    let mut out = data2.to_vec();
    crate::par::rows_mut(&mut out, 1, 65_536, |first, block| {
        for (dst, d) in (first..).zip(block.iter_mut()) {
            let (r1, r2) = (linear_at(&rms1, s1, dst), linear_at(&rms2, s2, dst));
            let r2 = match r2.partial_cmp(&floor) {
                Some(Ordering::Less) => floor,
                _ => r2,
            };
            *d *= r1.powf(e1) * r2.powf(e2);
        }
    });
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interpolation_fills_gaps_and_holds_edges() {
        let mut f = [0.0, 0.0, 100.0, 0.0, 0.0, 400.0, 0.0];
        interpolate_unvoiced(&mut f);
        assert_eq!(f, [100.0, 100.0, 100.0, 200.0, 300.0, 400.0, 400.0]);
        let mut z = [0.0; 5];
        interpolate_unvoiced(&mut z);
        assert_eq!(z, [0.0; 5]);
        let mut e: [f64; 0] = [];
        interpolate_unvoiced(&mut e);
    }

    #[test]
    fn coarse_rounds_half_to_even_and_clamps() {
        assert_eq!(rint_to_coarse(2.5), 2);
        assert_eq!(rint_to_coarse(3.5), 4);
        assert_eq!(rint_to_coarse(254.5), 254);
        assert_eq!(rint_to_coarse(1.5), 2);
        assert_eq!(coarse_from_f0(&[0.0, 1.0, 50.0, 1100.0, 5000.0]), [1, 1, 1, 255, 255]);
    }

    #[test]
    fn shift_by_an_octave_doubles_f0() {
        let p = process_f0(&[220.0, 0.0, 440.0], 12.0);
        assert_eq!(p.continuous, [440.0, 660.0, 880.0]);
    }

    #[test]
    fn upsampling_repeats_each_frame() {
        assert_eq!(upsample2x(&[1.0, 2.0, 3.0, 4.0], 2), [1.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 4.0]);
    }

    #[test]
    fn protect_uses_the_original_pitch_for_the_second_mask() {
        let feats = [10.0, 10.0, 10.0];
        let raw = [0.0, 0.0, 0.0];
        // pitchf = 0.5 is in (0, 1): protect applies, not 1.
        let out = protect_mix(&feats, &raw, &[0.0, 0.5, 100.0], 0.25, 1).unwrap();
        assert_eq!(out, [2.5, 2.5, 10.0]);
        assert!(protect_mix(&feats, &raw, &[1.0, 2.0], 0.25, 1).is_none());
    }

    #[test]
    fn pairwise_sum_matches_exact_small_sums() {
        let ones = vec![1.0f32; 20000];
        assert_eq!(pairwise_sum(&ones[..1000]), 1000.0);
        assert_eq!(pairwise_sum(&ones[..7]), 7.0);
        assert_eq!(numpy_sum(&ones), 20000.0);
    }

    #[test]
    fn rate_one_leaves_audio_unchanged() {
        let d1: Vec<f64> = (0..20000).map(|i| (i as f64 * 0.01).sin()).collect();
        let d2: Vec<f32> = (0..40000).map(|i| (i as f32 * 0.02).sin() * 0.5).collect();
        let out = change_rms(&d1, 16000, &d2, 40000, 1.0).unwrap();
        assert_eq!(out, d2);
        assert!(change_rms(&d1, 16000, &[], 40000, 0.5).is_none());
    }
}
