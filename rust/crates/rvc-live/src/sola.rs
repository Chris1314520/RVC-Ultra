//! SOLA crossfade (from DDSP-SVC, as `realtime_gui.py` does it): each converted segment starts
//! with a little more than the block needs; it is shifted by up to 10 ms to where its waveform
//! lines up best with the tail of the previous block, then faded into that tail.

use crate::layout::BlockLayout;

pub struct Sola {
    /// Tail of the previous output, to be faded out over the start of the next.
    tail: Vec<f32>,
    fade_in: Vec<f32>,
    fade_out: Vec<f32>,
    search: usize,
    block: usize,
}

/// One block out and where it was taken from.
pub struct Joined {
    pub audio: Vec<f32>,
    /// How far into the segment the block starts (0..=search).
    pub offset: usize,
}

impl Sola {
    pub fn new(layout: &BlockLayout) -> Self {
        Self::with(layout.block, layout.sola_buffer, layout.sola_search)
    }

    fn with(block: usize, overlap: usize, search: usize) -> Self {
        // torch.sin(0.5 * pi * torch.linspace(0, 1, n)) ** 2, in float32
        let fade_in: Vec<f32> = (0..overlap)
            .map(|i| {
                let ramp = if overlap > 1 { i as f32 / (overlap - 1) as f32 } else { 0.0 };
                (0.5 * std::f32::consts::PI * ramp).sin().powi(2)
            })
            .collect();
        let fade_out = fade_in.iter().map(|w| 1.0 - w).collect();
        Self { tail: vec![0.0; overlap], fade_in, fade_out, search, block }
    }

    /// Samples a segment must have.
    pub fn segment_len(&self) -> usize {
        self.block + self.tail.len() + self.search
    }

    pub fn reset(&mut self) {
        self.tail.fill(0.0);
    }

    /// Cut one block out of `segment` (at least [`segment_len`](Self::segment_len) samples),
    /// joined to the previous one.
    pub fn join(&mut self, segment: &[f32]) -> Joined {
        assert!(segment.len() >= self.segment_len(), "segment too short for SOLA");
        let offset = self.best_offset(segment);
        let overlap = self.tail.len();
        let mut audio = segment[offset..offset + self.block].to_vec();
        for (i, sample) in audio.iter_mut().take(overlap).enumerate() {
            *sample = *sample * self.fade_in[i] + self.tail[i] * self.fade_out[i];
        }
        // What follows the block becomes the next tail. When the block is shorter than the
        // overlap the tail starts inside the faded part, so take it from the faded segment.
        let next = offset + self.block;
        let mut tail = segment[next..next + overlap].to_vec();
        for (i, sample) in tail.iter_mut().enumerate() {
            let at = self.block + i;
            if at < overlap {
                *sample = *sample * self.fade_in[at] + self.tail[at] * self.fade_out[at];
            }
        }
        self.tail = tail;
        Joined { audio, offset }
    }

    /// The first offset with the largest normalised cross-correlation with the tail.
    fn best_offset(&self, segment: &[f32]) -> usize {
        let overlap = self.tail.len();
        let mut best = (0, f32::NEG_INFINITY);
        for offset in 0..=self.search {
            let window = &segment[offset..offset + overlap];
            let (mut dot, mut energy) = (0.0f32, 0.0f32);
            for (&x, &t) in window.iter().zip(&self.tail) {
                dot += x * t;
                energy += x * x;
            }
            let score = dot / (energy + 1e-8).sqrt();
            if score > best.1 {
                best = (offset, score);
            }
        }
        best.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(from: usize, len: usize) -> Vec<f32> {
        (from..from + len).map(|i| (i as f32 * 0.05).sin()).collect()
    }

    /// Segments of one steady tone, each starting `shift` samples off: SOLA finds the shift back
    /// and the output is the tone without a seam.
    #[test]
    fn realigns_shifted_segments_into_a_seamless_tone() {
        let (block, overlap, search) = (1000, 320, 160);
        let mut sola = Sola::with(block, overlap, search);
        let first = sola.join(&tone(0, sola.segment_len()));
        assert_eq!(first.offset, 0, "an empty tail takes the first offset");
        let mut out = first.audio;
        for (step, shift) in [(1usize, 40usize), (2, 100), (3, 7), (4, 125)] {
            // the model hands a segment that begins `shift` samples before where the output is
            let segment = tone(step * block - shift, sola.segment_len());
            let joined = sola.join(&segment);
            assert_eq!(joined.offset, shift);
            out.extend(joined.audio);
        }
        let expected = tone(0, out.len());
        // the very start fades in from silence
        for (a, b) in out[overlap..].iter().zip(&expected[overlap..]) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }
    }

    #[test]
    fn fades_add_to_one() {
        let sola = Sola::with(100, 40, 10);
        assert_eq!(sola.fade_in[0], 0.0);
        assert!((sola.fade_in[39] - 1.0).abs() < 1e-6);
        for (a, b) in sola.fade_in.iter().zip(&sola.fade_out) {
            assert!((a + b - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn matches_the_reference_when_the_block_is_shorter_than_the_overlap() {
        // realtime_gui fades the segment in place and then copies the tail out of it
        let (block, overlap, search) = (30, 40, 10);
        let mut sola = Sola::with(block, overlap, search);
        sola.join(&tone(0, 80));
        let tail = sola.tail.clone();
        let segment = tone(500, 80);
        let joined = sola.join(&segment);
        let mut faded = segment[joined.offset..].to_vec();
        for i in 0..overlap {
            faded[i] = faded[i] * sola.fade_in[i] + tail[i] * sola.fade_out[i];
        }
        assert_eq!(joined.audio, faded[..block]);
        assert_eq!(sola.tail, faded[block..block + overlap]);
    }
}
