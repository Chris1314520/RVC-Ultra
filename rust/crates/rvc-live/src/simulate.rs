//! A file through the realtime path, block by block, as the microphone would deliver it: the same
//! [`Processor::process`], timed per block. Optionally paced to real time, because a graphics card
//! that idles between blocks runs them slower than back to back.

use crate::{
    model::{BlockModel, ModelTiming},
    processor::Processor,
};
use anyhow::Result;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug)]
pub struct BlockRecord {
    pub compute: Duration,
    pub offset: usize,
    pub model: ModelTiming,
}

pub struct Simulation {
    /// The converted stream at the device rate, one block per input block (including the tail
    /// blocks of silence that flush the last words out).
    pub output: Vec<f32>,
    pub blocks: Vec<BlockRecord>,
    /// How late the converted audio is against the input, in samples, on average: the crossfade
    /// and search margin less the SOLA shift. Sound card buffering comes on top of this.
    pub delay: usize,
}

impl Simulation {
    /// The output shifted back onto the input's timeline, `len` samples long.
    pub fn aligned(&self, len: usize) -> Vec<f32> {
        let start = self.delay.min(self.output.len());
        let mut out = self.output[start..self.output.len().min(start + len)].to_vec();
        out.resize(len, 0.0);
        out
    }
}

/// Run `input` (mono, at the processor's device rate). `timing` reads what the model measured for
/// the block just processed; `paced` waits for each block's audio to "arrive" before converting it.
pub fn simulate<M: BlockModel>(
    processor: &mut Processor<M>,
    input: &[f32],
    paced: bool,
    timing: impl Fn(&M) -> ModelTiming,
) -> Result<Simulation> {
    let layout = *processor.layout();
    let flush = (layout.crossfade + layout.sola_search).div_ceil(layout.block);
    let blocks = input.len().div_ceil(layout.block) + flush;
    let period = Duration::from_secs_f64(layout.seconds(layout.block));
    let mut output = Vec::with_capacity(blocks * layout.block);
    let mut records = Vec::with_capacity(blocks);
    let mut block = vec![0.0; layout.block];
    let start = Instant::now();
    for k in 0..blocks {
        block.fill(0.0);
        let from = (k * layout.block).min(input.len());
        let part = &input[from..input.len().min(from + layout.block)];
        block[..part.len()].copy_from_slice(part);
        if paced {
            let arrives = period.mul_f64((k + 1) as f64);
            if let Some(wait) = arrives.checked_sub(start.elapsed()) {
                std::thread::sleep(wait);
            }
        }
        output.extend(processor.process(&block)?);
        let stats = processor.stats();
        records.push(BlockRecord { compute: stats.total, offset: stats.offset, model: timing(processor.model()) });
    }
    let mean_offset = records.iter().map(|r| r.offset).sum::<usize>() / records.len().max(1);
    let delay = (layout.crossfade + layout.sola_search).saturating_sub(mean_offset);
    Ok(Simulation { output, blocks: records, delay })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{model::BlockRequest, processor::PathSettings};

    struct Echo;

    impl BlockModel for Echo {
        fn sample_rate(&self) -> u32 {
            16000
        }
        fn infer(&mut self, request: &BlockRequest) -> Result<Vec<f32>> {
            let from = request.skip_head * 160;
            Ok(request.audio[from..from + request.return_length * 160].to_vec())
        }
        fn reset(&mut self) {}
    }

    #[test]
    fn aligned_output_lines_up_with_the_input() {
        let settings = PathSettings { rms_mix_rate: 1.0, ..PathSettings::default() };
        let mut path = Processor::new(Echo, 16000, &settings).unwrap();
        let input: Vec<f32> = (0..50_000).map(|i| 0.4 * (i as f32 * 0.03 + (i as f32 * 0.0013).powi(2)).sin()).collect();
        let run = simulate(&mut path, &input, false, |_| ModelTiming::default()).unwrap();
        let out = run.aligned(input.len());
        let error: f32 = out.iter().zip(&input).skip(8000).map(|(a, b)| (a - b).abs()).sum::<f32>() / (input.len() - 8000) as f32;
        // the mean alignment is within a few milliseconds of every block's
        assert!(error < 0.1, "{error}");
        assert_eq!(run.blocks.len(), 50_000usize.div_ceil(4000) + 1);
        assert!(run.delay <= 960);
    }
}
