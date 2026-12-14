//! One block through the whole path (`audio_callback`), independent of where the block came
//! from: the sound card ([`crate::stream`]) and a file ([`crate::simulate`]) both call
//! [`Processor::process`].

use crate::{
    envelope,
    gate::{self, Gate},
    layout::{BlockLayout, BlockTiming},
    model::{BlockModel, BlockRequest},
    resample::{Converter, ToModelRate},
    sola::Sola,
};
use anyhow::{Result, ensure};
use std::time::{Duration, Instant};

/// The knobs of the audio path (the models have their own, [`crate::model::Settings`]).
#[derive(Clone, Copy, Debug)]
pub struct PathSettings {
    pub timing: BlockTiming,
    /// The response threshold in dB; -60 and below: off.
    pub threshold_db: f64,
    /// Share of the voice's own loudness envelope; 1 leaves it, 0 takes the input's.
    pub rms_mix_rate: f64,
}

impl Default for PathSettings {
    /// The dubbing workbench's values.
    fn default() -> Self {
        Self { timing: BlockTiming::default(), threshold_db: gate::OFF_DB, rms_mix_rate: 0.25 }
    }
}

/// What happened in the last block.
#[derive(Clone, Copy, Debug, Default)]
pub struct BlockStats {
    pub total: Duration,
    /// Where SOLA started the block, in samples (0..=10 ms).
    pub offset: usize,
}

pub struct Processor<M: BlockModel> {
    layout: BlockLayout,
    model: M,
    rms_mix_rate: f64,
    /// Pass the (gated) input through instead of converting it.
    bypass: bool,
    /// The newest input at the device rate, oldest first.
    input: Vec<f32>,
    /// The same at 16 kHz, what the networks see.
    input_16k: Vec<f32>,
    gate: Gate,
    to_model: ToModelRate,
    to_device: Converter,
    sola: Sola,
    stats: BlockStats,
}

impl<M: BlockModel> Processor<M> {
    pub fn new(mut model: M, sample_rate: u32, settings: &PathSettings) -> Result<Self> {
        ensure!((0.0..=1.0).contains(&settings.rms_mix_rate), "the loudness mix must be between 0 and 1");
        let layout = BlockLayout::new(sample_rate, &settings.timing)?;
        model.reset();
        Ok(Self {
            input: vec![0.0; layout.input_len()],
            input_16k: vec![0.0; layout.input_16k_len()],
            gate: Gate::new(&layout, settings.threshold_db),
            to_model: ToModelRate::new(&layout)?,
            to_device: Converter::new(model.sample_rate(), sample_rate)?,
            sola: Sola::new(&layout),
            stats: BlockStats::default(),
            rms_mix_rate: settings.rms_mix_rate,
            bypass: false,
            layout,
            model,
        })
    }

    pub fn layout(&self) -> &BlockLayout {
        &self.layout
    }

    pub fn model(&self) -> &M {
        &self.model
    }

    pub fn model_mut(&mut self) -> &mut M {
        &mut self.model
    }

    /// The voice back, for a later path (another device rate, other timing).
    pub fn into_model(self) -> M {
        self.model
    }

    /// Change the response threshold while running.
    pub fn set_threshold(&mut self, threshold_db: f64) {
        self.gate.set_threshold(threshold_db);
    }

    /// Change the loudness mix while running (clamped to 0..=1).
    pub fn set_rms_mix_rate(&mut self, rate: f64) {
        self.rms_mix_rate = rate.clamp(0.0, 1.0);
    }

    /// Hear the microphone itself, through the same buffers and crossfade (no model call).
    pub fn set_bypass(&mut self, bypass: bool) {
        self.bypass = bypass;
    }

    /// The microphone segment aligned with the most recently joined block.
    pub fn original(&self) -> &[f32] {
        let start = self.layout.extra;
        &self.input[start..start+self.layout.block]
    }

    pub fn stats(&self) -> BlockStats {
        self.stats
    }

    /// The 16 kHz buffer as it stands (for comparison with Ultra).
    pub fn input_16k(&self) -> &[f32] {
        &self.input_16k
    }

    /// Run the networks once on a probe tone so that the first real block is not the one that
    /// waits for ONNX Runtime and the graphics driver to set up; returns how long it took.
    pub fn prewarm(&mut self) -> Result<Duration> {
        let t = Instant::now();
        let probe: Vec<f32> = (0..self.layout.block).map(|i| 0.05 * (i as f32 * std::f32::consts::TAU * 220.0 / self.layout.sample_rate as f32).sin()).collect();
        for _ in 0..2 {
            self.process(&probe)?;
        }
        self.reset();
        Ok(t.elapsed())
    }

    /// Forget everything heard so far.
    pub fn reset(&mut self) {
        self.input.fill(0.0);
        self.input_16k.fill(0.0);
        self.gate.reset();
        self.sola.reset();
        self.model.reset();
        self.stats = BlockStats::default();
    }

    /// One block of input (`layout().block` mono samples) in, one block of converted audio out.
    pub fn process(&mut self, block: &[f32]) -> Result<Vec<f32>> {
        let start = Instant::now();
        let layout = self.layout;
        ensure!(block.len() == layout.block, "a block has {} samples, got {}", layout.block, block.len());

        // the input buffers move by one block; the gate may rewrite the last 20 ms
        let fresh = self.gate.apply(block);
        roll(&mut self.input, layout.block);
        let at = self.input.len() - fresh.len();
        self.input[at..].copy_from_slice(&fresh);
        roll(&mut self.input_16k, layout.block_16k());
        self.to_model.update(&self.input, fresh.len(), &mut self.input_16k);

        let request = BlockRequest {
            audio: &self.input_16k,
            block: layout.block_16k(),
            skip_head: layout.skip_head(),
            return_length: layout.return_length(),
        };
        let segment = if self.bypass {
            // as realtime_gui.py: the input past the extra time stands in for the voice
            self.input[layout.extra..].to_vec()
        } else {
            let mut segment = self.to_device.process(&self.model.infer(&request)?);
            ensure!(
                segment.len() >= self.sola.segment_len(),
                "the model returned {} samples, {} are needed",
                segment.len(),
                self.sola.segment_len()
            );
            envelope::mix(&mut segment, &self.input[layout.extra..], layout.zc, self.rms_mix_rate);
            segment
        };
        let joined = self.sola.join(&segment);
        ensure!(joined.audio.iter().all(|v| v.is_finite()), "the conversion produced non-finite samples");
        self.stats = BlockStats { total: start.elapsed(), offset: joined.offset };
        Ok(joined.audio)
    }
}

/// Drop the oldest `n` samples, leaving room for `n` new ones at the end.
fn roll(buffer: &mut [f32], n: usize) {
    buffer.copy_within(n.., 0);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A "voice" that returns the input it was asked about, at 16 kHz.
    struct Echo;

    impl BlockModel for Echo {
        fn sample_rate(&self) -> u32 {
            16000
        }
        fn infer(&mut self, request: &BlockRequest) -> Result<Vec<f32>> {
            let from = request.skip_head * 160;
            Ok(request.audio[from..(from + request.return_length * 160).min(request.audio.len())].to_vec())
        }
        fn reset(&mut self) {}
    }

    /// With a model that changes nothing, the path returns the input, late by the crossfade and
    /// search margin less the SOLA shift: that is the delay the path itself adds.
    #[test]
    fn an_echo_model_gives_the_input_back_late_by_the_margin() {
        let settings = PathSettings { rms_mix_rate: 1.0, ..PathSettings::default() };
        let mut path = Processor::new(Echo, 16000, &settings).unwrap();
        let layout = *path.layout();
        // a chirp, so that only one alignment fits
        let signal: Vec<f32> = (0..20 * layout.block).map(|i| 0.5 * (i as f32 * 0.02 + (i as f32 * 0.002).powi(2)).sin()).collect();
        let mut out = Vec::new();
        for (k, block) in signal.chunks(layout.block).enumerate() {
            out.extend(path.process(block).unwrap());
            if k > 1 {
                // output sample i of this block is input sample i - delay
                let delay = layout.crossfade + layout.sola_search - path.stats().offset;
                let start = k * layout.block;
                for i in (0..layout.block).skip(layout.sola_buffer) {
                    let (a, b) = (out[start + i], signal[start + i - delay]);
                    assert!((a - b).abs() < 2e-3, "block {k} sample {i}: {a} vs {b} (delay {delay})");
                }
            }
        }
    }

    #[test]
    fn a_block_of_the_wrong_length_is_refused() {
        let mut path = Processor::new(Echo, 16000, &PathSettings::default()).unwrap();
        assert!(path.process(&[0.0; 10]).is_err());
    }
}
