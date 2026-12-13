//! How long every buffer of the realtime path is, derived as `realtime_gui.py`'s `start_vc` does.
//! Everything is a whole number of `zc` (10 ms) pieces, so the device-rate buffer and the 16 kHz
//! buffer stay aligned.

use anyhow::{Result, ensure};

/// Samples of 16 kHz audio in one 10 ms frame.
pub const FRAME_16K: usize = 160;
/// The pitch cache of `rtrvc.RVC` holds this many frames: the whole buffer must fit.
pub const PITCH_CACHE: usize = 1024;

/// The timing knobs, in seconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockTiming {
    /// New audio converted per step. Longer: more stable on a busy card, more delay.
    pub block: f64,
    /// Overlap of consecutive outputs; at most 40 ms of it is faded (`sola_buffer_frame`).
    pub crossfade: f64,
    /// Past audio the networks see before the new block.
    pub extra: f64,
}

impl Default for BlockTiming {
    /// The dubbing workbench's values.
    fn default() -> Self {
        Self { block: 0.25, crossfade: 0.05, extra: 2.5 }
    }
}

impl BlockTiming {
    pub const BLOCK_RANGE: (f64, f64) = (0.08, 1.0);
    pub const CROSSFADE_RANGE: (f64, f64) = (0.01, 0.15);
    pub const EXTRA_RANGE: (f64, f64) = (0.5, 5.0);

    pub fn check(&self) -> Result<()> {
        for (name, value, (low, high)) in [
            ("block", self.block, Self::BLOCK_RANGE),
            ("crossfade", self.crossfade, Self::CROSSFADE_RANGE),
            ("extra", self.extra, Self::EXTRA_RANGE),
        ] {
            ensure!((low..=high).contains(&value), "{name} time must be between {low} and {high} s, not {value}");
        }
        Ok(())
    }
}

/// Frame counts at the device's sample rate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockLayout {
    pub sample_rate: u32,
    /// 10 ms in samples.
    pub zc: usize,
    pub block: usize,
    pub crossfade: usize,
    /// Faded part of the crossfade.
    pub sola_buffer: usize,
    /// How far SOLA may shift a block to line it up.
    pub sola_search: usize,
    pub extra: usize,
}

impl BlockLayout {
    pub fn new(sample_rate: u32, timing: &BlockTiming) -> Result<Self> {
        timing.check()?;
        ensure!(sample_rate >= 8000 && sample_rate.is_multiple_of(100), "a device at {sample_rate} Hz is not supported (a multiple of 100 Hz is needed)");
        let zc = sample_rate as usize / 100;
        // Python's int(np.round(seconds * sr / zc)) * zc: half to even
        let frames = |seconds: f64| (seconds * f64::from(sample_rate) / zc as f64).round_ties_even() as usize * zc;
        let (block, crossfade, extra) = (frames(timing.block), frames(timing.crossfade), frames(timing.extra));
        let layout = Self { sample_rate, zc, block, crossfade, sola_buffer: crossfade.min(4 * zc), sola_search: zc, extra };
        ensure!(layout.frames() <= PITCH_CACHE, "block + crossfade + extra time is too long for the pitch cache");
        Ok(layout)
    }

    /// Length of the rolling input at the device rate.
    pub fn input_len(&self) -> usize {
        self.extra + self.crossfade + self.sola_search + self.block
    }

    /// Length of the rolling 16 kHz buffer the networks see.
    pub fn input_16k_len(&self) -> usize {
        FRAME_16K * self.input_len() / self.zc
    }

    /// The new block in 16 kHz samples.
    pub fn block_16k(&self) -> usize {
        FRAME_16K * self.block / self.zc
    }

    /// Frames (10 ms) in the whole buffer: the synthesizer's `p_len`.
    pub fn frames(&self) -> usize {
        self.input_len() / self.zc
    }

    /// Frames of the buffer the synthesizer skips: the past it only listens to.
    pub fn skip_head(&self) -> usize {
        self.extra / self.zc
    }

    /// Frames the synthesizer produces: the block, the part to fade and the part to search.
    pub fn return_length(&self) -> usize {
        (self.block + self.sola_buffer + self.sola_search) / self.zc
    }

    pub fn seconds(&self, samples: usize) -> f64 {
        samples as f64 / f64::from(self.sample_rate)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_realtime_gui_for_the_workbench_defaults() {
        let layout = BlockLayout::new(48000, &BlockTiming::default()).unwrap();
        assert_eq!((layout.zc, layout.block, layout.crossfade), (480, 12000, 2400));
        assert_eq!((layout.sola_buffer, layout.sola_search, layout.extra), (1920, 480, 120000));
        assert_eq!(layout.input_len(), 120000 + 2400 + 480 + 12000);
        assert_eq!(layout.input_16k_len(), layout.input_len() / 3);
        assert_eq!((layout.block_16k(), layout.skip_head(), layout.return_length()), (4000, 250, 30));
        assert_eq!(layout.frames(), 281);
    }

    #[test]
    fn times_round_half_to_even_frames() {
        // 0.125 s = 12.5 frames: Python's np.round gives 12
        let timing = BlockTiming { block: 0.125, ..BlockTiming::default() };
        assert_eq!(BlockLayout::new(48000, &timing).unwrap().block, 12 * 480);
        let layout = BlockLayout::new(44100, &BlockTiming::default()).unwrap();
        assert_eq!((layout.zc, layout.block), (441, 25 * 441));
        assert_eq!(layout.input_16k_len(), 160 * layout.frames());
    }

    #[test]
    fn refuses_what_the_path_cannot_handle() {
        assert!(BlockLayout::new(22050, &BlockTiming::default()).is_err());
        assert!(BlockLayout::new(48000, &BlockTiming { block: 2.0, ..BlockTiming::default() }).is_err());
        assert!(BlockLayout::new(48000, &BlockTiming { extra: 0.1, ..BlockTiming::default() }).is_err());
    }
}
