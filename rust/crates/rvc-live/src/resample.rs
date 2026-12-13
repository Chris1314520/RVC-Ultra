//! The two sample-rate conversions of `audio_callback` (torchaudio's float32 `Resample`) and how
//! their results are placed into the rolling buffers.

use crate::layout::{BlockLayout, FRAME_16K};
use anyhow::Result;
use rvc_audio::{Precision, Resampler};

/// torchaudio's `Resample`, which hands the input back unchanged when the rates are equal.
pub struct Converter(Option<Resampler>);

impl Converter {
    pub fn new(from: u32, to: u32) -> Result<Self> {
        Ok(Self(if from == to { None } else { Some(Resampler::new(from, to, Precision::F32)?) }))
    }

    pub fn process(&self, input: &[f32]) -> Vec<f32> {
        match &self.0 {
            Some(resampler) => resampler.process(input),
            None => input.to_vec(),
        }
    }
}

/// Keeps the rolling 16 kHz buffer up to date with the rolling device-rate input.
pub struct ToModelRate {
    converter: Converter,
    zc: usize,
}

impl ToModelRate {
    pub fn new(layout: &BlockLayout) -> Result<Self> {
        Ok(Self { converter: Converter::new(layout.sample_rate, 16000)?, zc: layout.zc })
    }

    /// The newest `fresh` samples of `input` are new (or rewritten). They are resampled with
    /// 20 ms of the audio before them, the first 10 ms of the result (the filter's run-in) are
    /// dropped, and the rest replaces the end of `buffer`.
    pub fn update(&self, input: &[f32], fresh: usize, buffer: &mut [f32]) {
        let zc = self.zc;
        let segment = &input[input.len() - fresh - 2 * zc..];
        let out = self.converter.process(segment);
        let keep = (FRAME_16K * (fresh / zc + 1)).min(buffer.len());
        let start = buffer.len() - keep;
        let tail = &out[FRAME_16K.min(out.len())..];
        let n = keep.min(tail.len());
        buffer[start..start + n].copy_from_slice(&tail[..n]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::BlockTiming;

    /// Feeding a tone block by block gives the same 16 kHz buffer as resampling it in one piece,
    /// apart from the newest few samples, which the next block rewrites.
    #[test]
    fn block_by_block_matches_one_piece() {
        for rate in [48000u32, 44100] {
            let layout = BlockLayout::new(rate, &BlockTiming { block: 0.1, extra: 0.5, ..BlockTiming::default() }).unwrap();
            let to_16k = ToModelRate::new(&layout).unwrap();
            let total = 8 * layout.block;
            let tone: Vec<f32> = (0..total).map(|i| (i as f32 * 440.0 * std::f32::consts::TAU / rate as f32).sin()).collect();
            let mut input = vec![0.0; layout.input_len()];
            let mut buffer = vec![0.0; layout.input_16k_len()];
            for block in tone.chunks(layout.block) {
                input.copy_within(block.len().., 0);
                let at = input.len() - block.len();
                input[at..].copy_from_slice(block);
                buffer.copy_within(layout.block_16k().., 0);
                to_16k.update(&input, block.len(), &mut buffer);
            }
            let whole = Converter::new(rate, 16000).unwrap().process(&tone);
            let expected = &whole[whole.len() - buffer.len()..];
            let settled = buffer.len() - FRAME_16K;
            let worst = buffer[..settled].iter().zip(&expected[..settled]).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert!(worst < 2e-3, "{rate} Hz: {worst}");
        }
    }

    #[test]
    fn equal_rates_pass_through() {
        let converter = Converter::new(16000, 16000).unwrap();
        assert_eq!(converter.process(&[0.25, -0.5]), vec![0.25, -0.5]);
    }
}
