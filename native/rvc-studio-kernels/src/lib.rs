#![deny(unsafe_op_in_unsafe_fn)]

use std::{mem, slice};

fn array_size<T>(ptr: *const T, n: usize) -> bool {
    !ptr.is_null() && ptr.is_aligned() && n <= isize::MAX as usize / mem::size_of::<T>()
}

#[no_mangle]
pub extern "C" fn rvc_kernels_abi() -> u32 {
    1
}

fn mix(
    vectors: &[f32], dim: usize, ids: &[i64], weights: &[f32], k: usize, out: &mut [f32],
) -> bool {
    let rows = vectors.len() / dim;
    for ((frame, ids), weights) in out.chunks_exact_mut(dim).zip(ids.chunks_exact(k)).zip(weights.chunks_exact(k)) {
        frame.fill(0.0);
        for (&id, &weight) in ids.iter().zip(weights) {
            // Reject FAISS's -1 sentinel and let the original NumPy path handle it.
            let Ok(row) = usize::try_from(id) else { return false };
            if row >= rows || !weight.is_finite() {
                return false;
            }
            let offset = row * dim;
            for (dst, &src) in frame.iter_mut().zip(&vectors[offset..offset + dim]) {
                *dst += src * weight;
            }
        }
    }
    true
}

/// # Safety
/// All pointers must denote initialized arrays of the lengths indicated by the
/// dimensions. The writable output cannot overlap inputs. Calls are synchronous.
#[no_mangle]
pub unsafe extern "C" fn rvc_weighted_mix(
    vectors: *const f32, rows: usize, dim: usize, ids: *const i64, weights: *const f32,
    frames: usize, k: usize, out: *mut f32,
) -> i32 {
    let (Some(vector_len), Some(index_len), Some(out_len)) =
        (rows.checked_mul(dim), frames.checked_mul(k), frames.checked_mul(dim))
    else { return 0 };
    if rows == 0 || frames == 0 || k == 0 || dim == 0 || !array_size(vectors, vector_len)
        || !array_size(ids, index_len) || !array_size(weights, index_len) || !array_size(out, out_len) {
        return 0;
    }
    let vectors = unsafe { slice::from_raw_parts(vectors, vector_len) };
    let ids = unsafe { slice::from_raw_parts(ids, index_len) };
    let weights = unsafe { slice::from_raw_parts(weights, index_len) };
    let out = unsafe { slice::from_raw_parts_mut(out, out_len) };
    // Each destination is initialized by Python using zeroed memory.
    mix(vectors, dim, ids, weights, k, out) as i32
}

fn splits_reference(audio: &[f64], audio_len: usize, window: usize, center: usize, query: usize, out: &mut [i64]) -> bool {
    // Only the queried samples influence a split. Accumulate in the original
    // ascending offset order to preserve floating-point ties and earliest-minimum behavior.
    let Some(span) = query.checked_mul(2).map(|n| n.min(audio_len)) else { return false };
    let mut sums = Vec::new();
    if sums.try_reserve_exact(span).is_err() { return false }
    sums.resize(span, 0.0_f64);
    for (dst, t) in out.iter_mut().zip((center..audio_len).step_by(center)) {
        let left = t - query;
        let right = t.saturating_add(query).min(audio_len);
        let len = right - left;
        let sums = &mut sums[..len];
        sums.fill(0.0);
        for offset in 0..window {
            for (dst, &sample) in sums.iter_mut().zip(&audio[left+offset..right+offset]) {
                *dst += sample.abs();
            }
        }
        let mut min_at = 0;
        for (i, &v) in sums.iter().enumerate() {
            if !v.is_finite() { return false }
            if v < sums[min_at] { min_at = i }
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
        if !x.is_finite() { return None; }
        max_abs = max_abs.max(x.abs());
    }
    if max_abs == 0.0 { return Some(0); }
    let w = window as f64;
    if max_abs > f64::MAX / (8.0 * w) { return None; }
    // All exact sums contain window nonnegative terms. A rebased running sum
    // has at most window + 2*REBASE rounded operations before the next rebase.
    // This deliberately loose forward-error envelope also covers subnormals.
    let steps = w + 2.0 * REBASE as f64;
    let err = (max_abs * (w + 2.0)) * (64.0 * f64::EPSILON * steps)
        + 64.0 * steps * f64::MIN_POSITIVE;
    if !err.is_finite() || steps * f64::EPSILON > 0.001 { return None; }
    let mut best_approx = f64::INFINITY;
    let mut running = 0.0;
    for i in 0..count {
        running = if i % REBASE == 0 {
            exact_sum(&audio[i..i + window])
        } else {
            (running - audio[i-1].abs()) + audio[i+window-1].abs()
        };
        if !running.is_finite() { return None; }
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
            if !exact.is_finite() { return None; }
            if exact < best_exact {
                best_exact = exact;
                first = Some(i);
            }
        }
    }
    first
}

fn splits(audio: &[f64], audio_len: usize, window: usize, center: usize, query: usize, out: &mut [i64]) -> bool {
    let Some(span) = query.checked_mul(2).map(|n| n.min(audio_len)) else { return false; };
    let mut sums = Vec::new();
    if sums.try_reserve_exact(span).is_err() { return false; }
    sums.resize(span, 0.0_f64);
    for (dst, t) in out.iter_mut().zip((center..audio_len).step_by(center)) {
        let left = t - query;
        let right = t.saturating_add(query).min(audio_len);
        let Some(i) = fast_window_min(&audio[left..right + window - 1], right-left, window, &mut sums) else {
            return splits_reference(audio,audio_len,window,center,query,out);
        };
        *dst = (left + i) as i64;
    }
    true
}

/// # Safety
/// The padded audio consists of audio_len+window initialized f64 values, and
/// output consists of count initialized i64 values that do not overlap audio.
#[no_mangle]
pub unsafe extern "C" fn rvc_split_points(
    audio: *const f64, audio_len: usize, window: usize, center: usize,
    query: usize, output: *mut i64, count: usize,
) -> i32 {
    let Some(total) = audio_len.checked_add(window) else { return 0 };
    if window == 0 || window % 2 != 0 || center == 0 || query == 0 || query > center
        || audio_len <= center || count != (audio_len-1) / center
        || !array_size(audio,total) || !array_size(output,count) {
        return 0;
    }
    let a = unsafe { slice::from_raw_parts(audio,total) };
    let out = unsafe { slice::from_raw_parts_mut(output,count) };
    splits(a,audio_len,window,center,query,out) as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weighted_features_match_and_bad_ids_fall_back() {
        let mut out = [0.0_f32; 4];
        let v = [2.0, 4.0, 6.0, 8.0];
        assert!(mix(&v,2,&[1,0,0,1],&[0.25,0.75,0.0,1.0],2,&mut out));
        assert_eq!(out,[3.0,5.0,6.0,8.0]);
        assert!(!mix(&v,2,&[-1,0,0,1],&[1.0;4],2,&mut out));
        assert!(!mix(&v,2,&[2,0,0,1],&[1.0;4],2,&mut out));
    }

    #[test]
    fn ties_select_first_and_clipped_last_query() {
        let v = [1.0; 13];
        let mut out = [0; 2];
        assert!(splits(&v,11,2,5,2,&mut out));
        assert_eq!(out,[3,8]);
    }

    #[test]
    fn rolling_min_preserves_exact_near_ties_and_scale() {
        let mut seed = 1_u64;
        for (scale,noise) in [(1.0,1.0), (1.0,1e-12), (1e-304,1e-12), (1e294,1e-12)] {
            for window in [2, 12, 160, 300] {
                let n = 4097;
                let samples: Vec<_> = (0..n+window).map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    (1.0 + (seed >> 32) as f64 / u32::MAX as f64 * noise) * scale
                }).collect();
                let mut a = [0; 4]; let mut b = a;
                assert!(splits(&samples,n,window,1024,511,&mut a));
                assert!(splits_reference(&samples,n,window,1024,511,&mut b));
                assert_eq!(a,b);
            }
        }
    }

    #[test]
    fn split_fails_closed_on_nonfinite_query() {
        let mut v = [1.0; 13];
        v[4] = f64::NAN;
        assert!(!splits(&v,11,2,5,2,&mut [0;2]));
    }
}
