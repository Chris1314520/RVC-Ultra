//! The response threshold (`threhold`): 10 ms pieces quieter than it are silenced before they
//! enter the buffers, so room noise is not turned into mumbling.

use crate::layout::BlockLayout;
use rvc_core::post::librosa_rms;

/// At or below this the gate is off.
pub const OFF_DB: f64 = -60.0;

pub struct Gate {
    threshold_db: f64,
    zc: usize,
    /// The last 40 ms of the previous block, so the loudness window has a past.
    history: Vec<f32>,
}

impl Gate {
    pub fn new(layout: &BlockLayout, threshold_db: f64) -> Self {
        Self { threshold_db, zc: layout.zc, history: vec![0.0; 4 * layout.zc] }
    }

    pub fn reset(&mut self) {
        self.history.fill(0.0);
    }

    /// A new threshold, taking effect from the next block.
    pub fn set_threshold(&mut self, threshold_db: f64) {
        self.threshold_db = threshold_db;
    }

    /// What goes into the input buffer for this block: the block itself when the gate is off,
    /// otherwise the last 20 ms of the previous block (rewritten, gated) followed by the block.
    pub fn apply(&mut self, block: &[f32]) -> Vec<f32> {
        if self.threshold_db <= OFF_DB {
            return block.to_vec();
        }
        let zc = self.zc;
        let mut joined = [&self.history[..], block].concat();
        let rms = librosa_rms(&joined, 4 * zc, zc);
        self.history.copy_from_slice(&joined[joined.len() - 4 * zc..]);
        let db: Vec<f64> = rms.iter().skip(2).map(|&v| 20.0 * f64::from(v).max(1e-5).log10()).collect();
        // librosa.amplitude_to_db clips everything more than 80 dB below the loudest value
        let floor = db.iter().copied().fold(f64::NEG_INFINITY, f64::max) - 80.0;
        let mut out = joined.split_off(2 * zc - zc / 2);
        for (i, &level) in db.iter().enumerate() {
            if level.max(floor) < self.threshold_db {
                let from = (i * zc).min(out.len());
                let to = (from + zc).min(out.len());
                out[from..to].fill(0.0);
            }
        }
        out.drain(..zc / 2);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::BlockTiming;

    fn layout() -> BlockLayout {
        BlockLayout::new(48000, &BlockTiming::default()).unwrap()
    }

    #[test]
    fn off_hands_the_block_through() {
        let layout = layout();
        let block = vec![1e-6; layout.block];
        assert_eq!(Gate::new(&layout, -60.0).apply(&block), block);
    }

    #[test]
    fn silences_quiet_pieces_and_keeps_loud_ones() {
        let layout = layout();
        let mut gate = Gate::new(&layout, -30.0);
        // 100 ms of speech-level tone, then 150 ms of faint noise
        let block: Vec<f32> = (0..layout.block)
            .map(|i| if i < 4800 { 0.5 * (i as f32 * 0.03).sin() } else { 1e-4 * (i as f32 * 1.7).sin() })
            .collect();
        let out = gate.apply(&block);
        assert_eq!(out.len(), layout.block + 2 * layout.zc);
        let body = &out[2 * layout.zc..];
        assert_eq!(&body[960..3840], &block[960..3840]);
        assert!(body[7200..layout.block - 960].iter().all(|&v| v == 0.0));
    }
}
