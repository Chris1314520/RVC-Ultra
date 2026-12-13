//! Pitch across blocks, as `rtrvc.RVC` keeps it: each step measures only the newest audio and
//! appends it to a cache of past frames, and the synthesizer reads the last `p_len` of them.

use crate::layout::PITCH_CACHE;
use rvc_core::post::{F0_MAX, F0_MIN, interpolate_unvoiced};

/// Frames at each end of a pitch measurement that are not trusted (the model's padding edges):
/// three at the start, one at the end.
const EDGE_HEAD: usize = 3;
const EDGE_TAIL: usize = 1;

pub struct PitchCache {
    coarse: Vec<i64>,
    hz: Vec<f32>,
}

impl Default for PitchCache {
    fn default() -> Self {
        Self::new()
    }
}

impl PitchCache {
    pub fn new() -> Self {
        Self { coarse: vec![0; PITCH_CACHE], hz: vec![0.0; PITCH_CACHE] }
    }

    pub fn reset(&mut self) {
        self.coarse.fill(0);
        self.hz.fill(0.0);
    }

    /// Append one measurement. `raw` is RMVPE's Hz per 10 ms of the newest audio (0 unvoiced),
    /// `key` the shift in semitones, `advance` how many frames the block moved the buffer.
    pub fn push(&mut self, raw: &[f64], key: f64, advance: usize) {
        let (coarse, hz) = post_f0(raw, key);
        let advance = advance.min(PITCH_CACHE);
        self.coarse.copy_within(advance.., 0);
        self.hz.copy_within(advance.., 0);
        let usable = coarse.len().saturating_sub(EDGE_HEAD + EDGE_TAIL).min(PITCH_CACHE);
        if usable == 0 {
            return;
        }
        let end = coarse.len() - EDGE_TAIL;
        let at = PITCH_CACHE - usable;
        self.coarse[at..].copy_from_slice(&coarse[end - usable..end]);
        self.hz[at..].copy_from_slice(&hz[end - usable..end]);
    }

    /// The last `frames` coarse bins (1..=255) and frequencies.
    pub fn last(&self, frames: usize) -> (&[i64], &[f32]) {
        let at = PITCH_CACHE - frames.min(PITCH_CACHE);
        (&self.coarse[at..], &self.hz[at..])
    }
}

/// `get_f0_rmvpe` after the network: fill unvoiced frames, shift by the key (float64), then
/// quantise in float32 as `get_f0_post` does on the GPU.
fn post_f0(raw: &[f64], key: f64) -> (Vec<i64>, Vec<f32>) {
    let mut f0 = raw.to_vec();
    interpolate_unvoiced(&mut f0);
    let shift = 2f64.powf(key / 12.0);
    let hz: Vec<f32> = f0.iter().map(|&v| (v * shift) as f32).collect();
    let mel = |f: f64| 1127.0 * (1.0 + f / 700.0).ln();
    let (low, high) = (mel(F0_MIN), mel(F0_MAX));
    let (low32, span) = (low as f32, (high - low) as f32);
    let coarse = hz
        .iter()
        .map(|&f| {
            let mut m = 1127.0f32 * (1.0 + f / 700.0).ln();
            if m > 0.0 {
                m = (m - low32) * 254.0 / span + 1.0;
            }
            m.clamp(1.0, 255.0).round_ties_even() as i64
        })
        .collect();
    (coarse, hz)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn appends_the_trusted_middle_and_shifts_by_the_block() {
        let mut cache = PitchCache::new();
        // 10 frames: the three first and the last are dropped, 6 are written at the end
        let raw: Vec<f64> = (0..10).map(|i| 100.0 + f64::from(i)).collect();
        cache.push(&raw, 0.0, 4);
        let (_, hz) = cache.last(7);
        assert_eq!(hz, [0.0, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0]);
        // the next step moves them 4 frames into the past; the new frames overwrite the newest 4
        let raw: Vec<f64> = (0..8).map(|i| 200.0 + f64::from(i)).collect();
        cache.push(&raw, 0.0, 4);
        let (_, hz) = cache.last(8);
        assert_eq!(hz, [105.0, 106.0, 107.0, 108.0, 203.0, 204.0, 205.0, 206.0]);
    }

    #[test]
    fn key_shifts_and_unvoiced_frames_are_filled() {
        let mut cache = PitchCache::new();
        cache.push(&[0.0, 0.0, 0.0, 220.0, 0.0, 220.0, 0.0], 12.0, 3);
        let (coarse, hz) = cache.last(3);
        assert_eq!(hz, [440.0; 3]);
        assert!(coarse.iter().all(|&c| c == rvc_core::post::coarse_from_f0(&[440.0])[0]));
    }

    #[test]
    fn silence_quantises_to_the_lowest_bin() {
        let mut cache = PitchCache::new();
        cache.push(&[0.0; 12], 0.0, 4);
        let (coarse, hz) = cache.last(8);
        assert!(coarse.iter().all(|&c| c == 1) && hz.iter().all(|&f| f == 0.0));
    }
}
