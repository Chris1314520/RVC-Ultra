//! Where RVC cuts a long recording into chunks (`Pipeline.pipeline` in
//! `infer/vc/pipeline.py`): every `center` samples it looks `query` samples to
//! either side for the quietest `window`-sample stretch and cuts there.
//!
//! Ported from RVC-Ultra's `native/rvc-studio-kernels`, which already matches
//! the original NumPy result exactly, ties and all.

/// Split points (in samples of `audio`) for a recording of `audio_len` samples.
/// `padded` is the audio reflect-padded by `window / 2` on both sides, i.e.
/// `audio_len + window` values. Returns `None` on invalid sizes or non-finite
/// audio, where the caller must not split.
pub fn split_points(padded: &[f64], audio_len: usize, window: usize, center: usize, query: usize) -> Option<Vec<i64>> {
    if window == 0 || window % 2 != 0 || center == 0 || query == 0 || query > center || audio_len <= center {
        return None;
    }
    if padded.len() != audio_len.checked_add(window)? {
        return None;
    }
    let mut out = vec![0i64; (audio_len - 1) / center];
    splits(padded, audio_len, window, center, query, &mut out).then_some(out)
}

fn splits_reference(audio: &[f64], audio_len: usize, window: usize, center: usize, query: usize, out: &mut [i64]) -> bool {
    // Only the queried samples influence a split. Accumulate in the original
    // ascending offset order to preserve floating-point ties and earliest-minimum behavior.
    let Some(span) = query.checked_mul(2).map(|n| n.min(audio_len)) else { return false };
    let mut sums = vec![0.0_f64; span];
    for (dst, t) in out.iter_mut().zip((center..audio_len).step_by(center)) {
        let left = t - query;
        let right = t.saturating_add(query).min(audio_len);
        let len = right - left;
        let sums = &mut sums[..len];
        sums.fill(0.0);
        for offset in 0..window {
            for (dst, &sample) in sums.iter_mut().zip(&audio[left + offset..right + offset]) {
                *dst += sample.abs();
            }
        }
        let mut min_at = 0;
        for (i, &v) in sums.iter().enumerate() {
            if !v.is_finite() {
                return false;
            }
            if v < sums[min_at] {
                min_at = i
            }
        }
        *dst = (left + min_at) as i64;
    }
    true
}

// Running sums nominate candidates; exact ascending-order sums decide the split.
// Blocks keep cumulative cancellation error bounded even on long recordings.
const REBASE: usize = 1024;

fn exact_sum(window: &[f64]) -> f64 {
    window.iter().fold(0.0, |sum, &sample| sum + sample.abs())
}

fn fast_window_min(audio: &[f64], count: usize, window: usize, sums: &mut [f64]) -> Option<usize> {
    let mut max_abs = 0.0_f64;
    for &x in audio {
        if !x.is_finite() {
            return None;
        }
        max_abs = max_abs.max(x.abs());
    }
    if max_abs == 0.0 {
        return Some(0);
    }
    let w = window as f64;
    if max_abs > f64::MAX / (8.0 * w) {
        return None;
    }
    // All exact sums contain window nonnegative terms. A rebased running sum
    // has at most window + 2*REBASE rounded operations before the next rebase.
    // This deliberately loose forward-error envelope also covers subnormals.
    let steps = w + 2.0 * REBASE as f64;
    let err = (max_abs * (w + 2.0)) * (64.0 * f64::EPSILON * steps) + 64.0 * steps * f64::MIN_POSITIVE;
    if !err.is_finite() || steps * f64::EPSILON > 0.001 {
        return None;
    }
    let mut best_approx = f64::INFINITY;
    let mut running = 0.0;
    for i in 0..count {
        running = if i % REBASE == 0 {
            exact_sum(&audio[i..i + window])
        } else {
            (running - audio[i - 1].abs()) + audio[i + window - 1].abs()
        };
        if !running.is_finite() {
            return None;
        }
        sums[i] = running;
        best_approx = best_approx.min(running);
    }
    let mut best_exact = f64::INFINITY;
    let mut first = None;
    for (i, &estimate) in sums[..count].iter().enumerate() {
        // An exact winner cannot be farther than two error bounds from the
        // smallest estimate. Recompute ties and preserve the earliest position.
        if estimate - best_approx <= 2.0 * err {
            let exact = exact_sum(&audio[i..i + window]);
            if !exact.is_finite() {
                return None;
            }
            if exact < best_exact {
                best_exact = exact;
                first = Some(i);
            }
        }
    }
    first
}

fn splits(audio: &[f64], audio_len: usize, window: usize, center: usize, query: usize, out: &mut [i64]) -> bool {
    let Some(span) = query.checked_mul(2).map(|n| n.min(audio_len)) else { return false };
    let mut sums = vec![0.0_f64; span];
    for (dst, t) in out.iter_mut().zip((center..audio_len).step_by(center)) {
        let left = t - query;
        let right = t.saturating_add(query).min(audio_len);
        let Some(i) = fast_window_min(&audio[left..right + window - 1], right - left, window, &mut sums) else {
            return splits_reference(audio, audio_len, window, center, query, out);
        };
        *dst = (left + i) as i64;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ties_select_first_and_clipped_last_query() {
        let v = [1.0; 13];
        assert_eq!(split_points(&v, 11, 2, 5, 2), Some(vec![3, 8]));
    }

    #[test]
    fn rolling_min_preserves_exact_near_ties_and_scale() {
        let mut seed = 1_u64;
        for (scale, noise) in [(1.0, 1.0), (1.0, 1e-12), (1e-304, 1e-12), (1e294, 1e-12)] {
            for window in [2, 12, 160, 300] {
                let n = 4097;
                let samples: Vec<_> = (0..n + window)
                    .map(|_| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                        (1.0 + (seed >> 32) as f64 / u32::MAX as f64 * noise) * scale
                    })
                    .collect();
                let mut a = [0; 4];
                let mut b = a;
                assert!(splits(&samples, n, window, 1024, 511, &mut a));
                assert!(splits_reference(&samples, n, window, 1024, 511, &mut b));
                assert_eq!(a, b);
            }
        }
    }

    #[test]
    fn split_fails_closed_on_nonfinite_query() {
        let mut v = [1.0; 13];
        v[4] = f64::NAN;
        assert_eq!(split_points(&v, 11, 2, 5, 2), None);
    }
}
