//! RVC's input conditioning (`infer/vc/pipeline.py`, `Pipeline.pipeline`): a 48 Hz
//! high-pass applied with `scipy.signal.filtfilt`, and `np.pad(..., mode="reflect")`.
//!
//! Everything is in `f64` like the Python (`filtfilt` returns float64 even for float32 input).

/// Numerator of `bh, ah = signal.butter(N=5, Wn=48, btype="high", fs=16000)`,
/// copied from SciPy 1.17 (`repr` of the float64 values, so bit-identical).
pub const HIGHPASS_B: [f64; 6] = [
    0.9699606451838447,
    -4.849803225919223,
    9.699606451838447,
    -9.699606451838447,
    4.849803225919223,
    -0.9699606451838447,
];

/// Denominator of the same filter (`a[0]` is exactly 1).
pub const HIGHPASS_A: [f64; 6] = [
    1.0,
    -4.939001819168364,
    9.757863526739543,
    -9.639544849413458,
    4.761506797356209,
    -0.9408236532054606,
];

/// `scipy.signal.lfilter_zi(bh, ah)`: the filter state at the steady state of a unit step.
/// Hard-coded from SciPy; recomputing it needs a badly conditioned 5x5 solve whose
/// rounding would otherwise differ in the last digits.
pub const HIGHPASS_ZI: [f64; 5] = [
    -0.9699604796995847,
    3.8798419288925783,
    -5.819762908173043,
    3.879841948472456,
    -0.9699604894923387,
];

/// `filtfilt`'s default `padlen`: `3 * max(len(a), len(b))`.
pub const HIGHPASS_PADLEN: usize = 3 * HIGHPASS_A.len();

const ORDER: usize = HIGHPASS_A.len() - 1;

/// `scipy.signal.filtfilt(bh, ah, audio)` for RVC's high-pass, with SciPy's defaults
/// (`padtype="odd"`, `padlen=3*max(len(a), len(b))`, `method="pad"`): odd extension of
/// `padlen` samples at each end, then the filter forward and backward, each started from
/// the steady state of the edge sample, then the extension is cut off.
///
/// The extension is computed in `f32`, as NumPy does for float32 input (`2*edge - x`
/// rounds to float32); the filtering itself runs in `f64`.
///
/// SciPy raises `ValueError` unless `audio.len() > padlen` (18); this returns `None` then.
pub fn highpass(audio: &[f32]) -> Option<Vec<f64>> {
    let n = audio.len();
    if n <= HIGHPASS_PADLEN {
        return None;
    }
    let pad = HIGHPASS_PADLEN;
    // scipy.signal.odd_ext: left = 2*x[0] - x[pad..1 reversed], right = 2*x[-1] - x[-2..-pad-1].
    let (first, last) = (audio[0], audio[n - 1]);
    let mut ext: Vec<f64> = Vec::with_capacity(n + 2 * pad);
    ext.extend((1..=pad).rev().map(|i| (2.0 * first - audio[i]) as f64));
    ext.extend(audio.iter().map(|&v| v as f64));
    ext.extend((1..=pad).map(|i| (2.0 * last - audio[n - 1 - i]) as f64));

    // Forward pass, state scaled by the first extended sample.
    let mut state = HIGHPASS_ZI.map(|z| z * ext[0]);
    lfilter(&mut ext, &mut state);
    // Backward pass, state scaled by the last forward output.
    let y_last = ext[ext.len() - 1];
    ext.reverse();
    let mut state = HIGHPASS_ZI.map(|z| z * y_last);
    lfilter(&mut ext, &mut state);
    ext.reverse();

    ext.truncate(n + pad);
    ext.drain(..pad);
    Some(ext)
}

/// `scipy.signal.lfilter` with the high-pass coefficients, in place (transposed direct
/// form II, same order of operations as SciPy's C loop).
fn lfilter(x: &mut [f64], z: &mut [f64; ORDER]) {
    let (b, a) = (&HIGHPASS_B, &HIGHPASS_A);
    for sample in x.iter_mut() {
        let xi = *sample;
        let y = z[0] + b[0] * xi;
        for k in 0..ORDER - 1 {
            z[k] = z[k + 1] + xi * b[k + 1] - y * a[k + 1];
        }
        z[ORDER - 1] = xi * b[ORDER] - y * a[ORDER];
        *sample = y;
    }
}

/// `np.pad(x, (left, right), mode="reflect")`, including NumPy's iterative behaviour when a
/// pad is longer than the signal: each round reflects around the outermost samples written
/// so far (not a periodic extension of the original), and a one-sample signal is
/// repeated (NumPy's legacy rule for that case).
///
/// NumPy raises `ValueError` for an empty `x` with any padding; this returns an empty vector.
pub fn reflect_pad(x: &[f64], left: usize, right: usize) -> Vec<f64> {
    let n = x.len();
    if left == 0 && right == 0 {
        return x.to_vec();
    }
    if n == 0 {
        return Vec::new();
    }
    let total = left + n + right;
    let mut buf = vec![0.0; total];
    buf[left..left + n].copy_from_slice(x);
    if n == 1 {
        buf.fill(x[0]);
        return buf;
    }
    // `_set_reflect_both`: the pending pad on each side shrinks as chunks are filled.
    let (mut left, mut right) = (left, right);
    while left > 0 || right > 0 {
        let known = total - right - left - 1; // samples reflected around: all but the edge itself
        if left > 0 {
            let chunk = known.min(left);
            for j in 0..chunk {
                buf[left - chunk + j] = buf[left + chunk - j];
            }
            left -= chunk;
        }
        if right > 0 {
            let chunk = known.min(right);
            let start = total - right;
            for j in 0..chunk {
                buf[start + j] = buf[start - 2 - j];
            }
            right -= chunk;
        }
    }
    buf
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reflect_matches_numpy_examples() {
        // np.pad([1,2,3,4], (2,3), "reflect") == [3,2,1,2,3,4,3,2,1]
        assert_eq!(reflect_pad(&[1.0, 2.0, 3.0, 4.0], 2, 3), [3.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 2.0, 1.0]);
        // A pad longer than the signal reflects again around the outermost sample written so far:
        // np.pad([1,2,3], (5,0), "reflect") == [2,1,2,3,2,1,2,3]
        assert_eq!(reflect_pad(&[1.0, 2.0, 3.0], 5, 0), [2.0, 1.0, 2.0, 3.0, 2.0, 1.0, 2.0, 3.0]);
        assert_eq!(reflect_pad(&[1.0, 2.0, 3.0], 0, 5), [1.0, 2.0, 3.0, 2.0, 1.0, 2.0, 3.0, 2.0]);
        assert_eq!(reflect_pad(&[1.0, 2.0], 4, 5), [1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0]);
        assert_eq!(reflect_pad(&[7.0], 2, 3), [7.0; 6]);
        assert_eq!(reflect_pad(&[1.0, 2.0], 0, 0), [1.0, 2.0]);
        assert!(reflect_pad(&[], 2, 2).is_empty());
    }

    #[test]
    fn highpass_rejects_inputs_not_longer_than_padlen() {
        assert!(highpass(&[0.0; 18]).is_none());
        assert!(highpass(&[]).is_none());
        assert_eq!(highpass(&[0.5; 19]).map(|v| v.len()), Some(19));
    }

    #[test]
    fn highpass_removes_a_constant() {
        // Residual ~1e-8: the zi the filter starts from is ill-conditioned; SciPy has the same residue.
        let y = highpass(&vec![0.37; 500]).unwrap();
        assert!(y.iter().all(|v| v.abs() < 1e-7), "max {}", y.iter().fold(0.0f64, |m, v| m.max(v.abs())));
    }

    #[test]
    fn coefficients_have_unit_dc_gain_zero() {
        // A high-pass has zero gain at DC: sum(b) ~ 0, and a[0] is exactly 1.
        assert_eq!(HIGHPASS_A[0], 1.0);
        assert!(HIGHPASS_B.iter().sum::<f64>().abs() < 1e-12);
    }
}
