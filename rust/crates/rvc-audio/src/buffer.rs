//! Channel-first audio, the layout every function in `infer/audio.py` passes around
//! (`[C, T]` tensors; `_channel_first_tensor`).

/// Decoded audio: one `Vec<f32>` per channel, all the same length, nominally in [-1, 1].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AudioBuffer {
    pub sample_rate: u32,
    pub channels: Vec<Vec<f32>>,
}

impl AudioBuffer {
    /// Build from channel vectors. Panics if the channels differ in length (a programming error).
    pub fn new(sample_rate: u32, channels: Vec<Vec<f32>>) -> Self {
        assert!(
            channels.windows(2).all(|pair| pair[0].len() == pair[1].len()),
            "all channels must have the same number of frames"
        );
        Self { sample_rate, channels }
    }

    pub fn mono(sample_rate: u32, samples: Vec<f32>) -> Self {
        Self { sample_rate, channels: vec![samples] }
    }

    pub fn channel_count(&self) -> usize {
        self.channels.len()
    }

    /// Samples per channel.
    pub fn frames(&self) -> usize {
        self.channels.first().map_or(0, Vec::len)
    }

    /// `frames / sample_rate` in seconds.
    pub fn duration_secs(&self) -> f64 {
        if self.sample_rate == 0 { 0.0 } else { self.frames() as f64 / f64::from(self.sample_rate) }
    }

    /// Frame-interleaved samples (`L R L R ...`), the layout WAV files use.
    pub fn interleaved(&self) -> Vec<f32> {
        let channels = self.channels.len();
        let mut out = vec![0.0; channels * self.frames()];
        for (c, channel) in self.channels.iter().enumerate() {
            for (frame, &sample) in channel.iter().enumerate() {
                out[frame * channels + c] = sample;
            }
        }
        out
    }
}
