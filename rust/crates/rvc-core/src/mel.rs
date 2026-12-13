//! RMVPE's log-mel input, as RVC computes it in `infer/rmvpe.py` (`MelSpectrogram`):
//! a centred, reflect-padded STFT (1024-point periodic Hann window, hop 160),
//! magnitudes, 128 HTK-scale mel filters from 30 Hz to 8 kHz with librosa's default
//! Slaney normalisation, then log(max(mel, 1e-5)).

use rustfft::{Fft, FftPlanner, num_complex::Complex};
use std::sync::Arc;

pub const N_MELS: usize = 128;
const N_FFT: usize = 1024;
const HOP: usize = 160;
const N_BINS: usize = N_FFT / 2 + 1;
const F_MIN: f64 = 30.0;
const F_MAX: f64 = 8000.0;
const CLAMP: f32 = 1e-5;

/// One mel filter: its first FFT bin and its non-zero weights from there on.
struct Filter {
    start: usize,
    weights: Vec<f32>,
}

pub struct MelExtractor {
    window: Vec<f32>,
    fft: Arc<dyn Fft<f32>>,
    filters: Vec<Filter>,
}

/// Log-mel frames, mel-major (`[N_MELS][frames]`), the layout the network takes.
pub struct LogMel {
    pub data: Vec<f32>,
    pub frames: usize,
}

impl MelExtractor {
    pub fn new() -> Self {
        let window = (0..N_FFT)
            .map(|n| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / N_FFT as f64).cos()) as f32)
            .collect();
        let fft = FftPlanner::new().plan_fft_forward(N_FFT);
        Self { window, fft, filters: mel_filters() }
    }

    /// `half` rounds the mel energies to FP16 before the log and the log to FP16 after,
    /// as RVC does when it runs RMVPE in half precision.
    pub fn log_mel(&self, audio: &[f32], half: bool) -> LogMel {
        let padded = reflect_pad(audio, N_FFT / 2);
        let frames = 1 + audio.len() / HOP;
        let mut data = vec![0.0f32; N_MELS * frames];
        let mut buffer = vec![Complex::new(0.0f32, 0.0); N_FFT];
        let mut scratch = vec![Complex::new(0.0f32, 0.0); self.fft.get_inplace_scratch_len()];
        let mut magnitude = vec![0.0f32; N_BINS];
        let floor = if half { half::f16::from_f32(CLAMP).to_f32() } else { CLAMP };
        for frame in 0..frames {
            let chunk = &padded[frame * HOP..frame * HOP + N_FFT];
            for ((slot, &x), &w) in buffer.iter_mut().zip(chunk).zip(&self.window) {
                *slot = Complex::new(x * w, 0.0);
            }
            self.fft.process_with_scratch(&mut buffer, &mut scratch);
            for (m, c) in magnitude.iter_mut().zip(&buffer[..N_BINS]) {
                *m = (c.re * c.re + c.im * c.im).sqrt();
            }
            for (mel, filter) in self.filters.iter().enumerate() {
                let bins = &magnitude[filter.start..filter.start + filter.weights.len()];
                let energy: f32 = bins.iter().zip(&filter.weights).map(|(m, w)| m * w).sum();
                data[mel * frames + frame] = if half {
                    let energy = half::f16::from_f32(energy).to_f32().max(floor);
                    half::f16::from_f32(energy.ln()).to_f32()
                } else {
                    energy.max(floor).ln()
                };
            }
        }
        LogMel { data, frames }
    }
}

/// torch.stft(center=True) pads by reflection, without repeating the edge sample.
fn reflect_pad(audio: &[f32], pad: usize) -> Vec<f32> {
    assert!(audio.len() > pad, "audio shorter than {pad} samples");
    let n = audio.len();
    let mut out = Vec::with_capacity(n + 2 * pad);
    out.extend((1..=pad).rev().map(|i| audio[i]));
    out.extend_from_slice(audio);
    out.extend((n - pad - 1..n - 1).rev().map(|i| audio[i]));
    out
}

fn hz_to_mel(hz: f64) -> f64 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

fn mel_to_hz(mel: f64) -> f64 {
    700.0 * (10f64.powf(mel / 2595.0) - 1.0)
}

/// librosa.filters.mel(sr=16000, n_fft=1024, n_mels=128, fmin=30, fmax=8000, htk=True),
/// computed in f64 and stored as f32 like librosa, keeping only the non-zero span.
fn mel_filters() -> Vec<Filter> {
    let (lo, hi) = (hz_to_mel(F_MIN), hz_to_mel(F_MAX));
    let edges: Vec<f64> = (0..N_MELS + 2)
        .map(|i| mel_to_hz(lo + (hi - lo) * i as f64 / (N_MELS + 1) as f64))
        .collect();
    let freqs: Vec<f64> = (0..N_BINS).map(|k| 8000.0 * k as f64 / (N_BINS - 1) as f64).collect();
    (0..N_MELS)
        .map(|i| {
            let norm = 2.0 / (edges[i + 2] - edges[i]);
            let dense: Vec<f32> = freqs
                .iter()
                .map(|&f| {
                    let lower = (f - edges[i]) / (edges[i + 1] - edges[i]);
                    let upper = (edges[i + 2] - f) / (edges[i + 2] - edges[i + 1]);
                    (lower.min(upper).max(0.0) * norm) as f32
                })
                .collect();
            let start = dense.iter().position(|&w| w != 0.0).unwrap_or(0);
            let end = dense.iter().rposition(|&w| w != 0.0).map_or(start, |e| e + 1);
            Filter { start, weights: dense[start..end].to_vec() }
        })
        .collect()
}
