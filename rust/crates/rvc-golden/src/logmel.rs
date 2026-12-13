//! The log-mel distance `tools/py/golden_dump.py` records between two RVC-Ultra runs
//! (`log_mel_distance`), so that an rvc-rs result can be put on the same scale:
//!
//! ```python
//! mel = lambda y: np.log(np.maximum(librosa.feature.melspectrogram(
//!     y=y, sr=sr, n_fft=2048, hop_length=sr // 100, n_mels=80), 1e-5))
//! mean(abs(mel(a) - mel(b)))
//! ```
//!
//! librosa 0.10 defaults: Hann window (periodic), zero padding at both ends (`center=True`,
//! `pad_mode="constant"`), power spectrogram, Slaney mel scale and Slaney area normalisation
//! from 0 Hz to `sr / 2`. The FFT is a plain radix-2 one in f64 so the crate needs no
//! dependency; the 1e-5 floor is applied to the f64 energies (librosa uses f32).

use std::f64::consts::TAU;

const N_FFT: usize = 2048;
const N_MELS: usize = 80;
const FLOOR: f64 = 1e-5;
const N_BINS: usize = N_FFT / 2 + 1;

/// Mean absolute difference of the natural-log mel spectrograms of the first `min(len)` samples.
pub fn log_mel_l1(a: &[f32], b: &[f32], sample_rate: u32) -> f64 {
    let n = a.len().min(b.len());
    let spec = LogMel::new(sample_rate);
    let (ma, mb) = (spec.compute(&a[..n]), spec.compute(&b[..n]));
    ma.iter().zip(&mb).map(|(x, y)| (x - y).abs()).sum::<f64>() / ma.len() as f64
}

struct LogMel {
    hop: usize,
    window: Vec<f64>,
    /// Per mel band: first bin and weights.
    filters: Vec<(usize, Vec<f64>)>,
    twiddles: Vec<(f64, f64)>,
}

impl LogMel {
    fn new(sample_rate: u32) -> Self {
        let window = (0..N_FFT).map(|n| 0.5 - 0.5 * (TAU * n as f64 / N_FFT as f64).cos()).collect();
        let twiddles = (0..N_FFT / 2).map(|k| (-TAU * k as f64 / N_FFT as f64).sin_cos()).map(|(s, c)| (c, s)).collect();
        Self { hop: sample_rate as usize / 100, window, filters: mel_filters(f64::from(sample_rate)), twiddles }
    }

    /// Log-mel values, frame-major.
    fn compute(&self, y: &[f32]) -> Vec<f64> {
        let frames = 1 + y.len() / self.hop;
        let mut out = Vec::with_capacity(frames * N_MELS);
        let (mut re, mut im) = (vec![0.0; N_FFT], vec![0.0; N_FFT]);
        let mut power = vec![0.0; N_BINS];
        for frame in 0..frames {
            for i in 0..N_FFT {
                // centre=True: frame f is centred on sample f * hop; outside the signal is zero
                let at = (frame * self.hop + i).checked_sub(N_FFT / 2).filter(|&p| p < y.len());
                re[i] = at.map_or(0.0, |p| f64::from(y[p]) * self.window[i]);
                im[i] = 0.0;
            }
            fft(&mut re, &mut im, &self.twiddles);
            for (p, (r, i)) in power.iter_mut().zip(re.iter().zip(&im)) {
                *p = r * r + i * i;
            }
            for (start, weights) in &self.filters {
                let energy: f64 = weights.iter().zip(&power[*start..]).map(|(w, p)| w * p).sum();
                out.push(energy.max(FLOOR).ln());
            }
        }
        out
    }
}

/// In-place iterative radix-2 FFT (forward).
fn fft(re: &mut [f64], im: &mut [f64], twiddles: &[(f64, f64)]) {
    let n = re.len();
    let bits = n.trailing_zeros();
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - bits);
        if j > i {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let step = n / len;
        for start in (0..n).step_by(len) {
            for k in 0..len / 2 {
                let (wr, wi) = twiddles[k * step];
                let (a, b) = (start + k, start + k + len / 2);
                let (tr, ti) = (re[b] * wr - im[b] * wi, re[b] * wi + im[b] * wr);
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
        }
        len *= 2;
    }
}

/// Slaney mel scale (`librosa.hz_to_mel(htk=False)`): linear below 1 kHz, logarithmic above.
fn hz_to_mel(hz: f64) -> f64 {
    let (f_sp, min_log_hz) = (200.0 / 3.0, 1000.0);
    let (min_log_mel, log_step) = (min_log_hz / f_sp, 6.4f64.ln() / 27.0);
    if hz >= min_log_hz { min_log_mel + (hz / min_log_hz).ln() / log_step } else { hz / f_sp }
}

fn mel_to_hz(mel: f64) -> f64 {
    let (f_sp, min_log_hz) = (200.0 / 3.0, 1000.0);
    let (min_log_mel, log_step) = (min_log_hz / f_sp, 6.4f64.ln() / 27.0);
    if mel >= min_log_mel { min_log_hz * (log_step * (mel - min_log_mel)).exp() } else { f_sp * mel }
}

/// `librosa.filters.mel(sr, n_fft=2048, n_mels=80)` (fmin 0, fmax sr/2, Slaney norm).
fn mel_filters(sample_rate: f64) -> Vec<(usize, Vec<f64>)> {
    let top = hz_to_mel(sample_rate / 2.0);
    let edges: Vec<f64> = (0..N_MELS + 2).map(|i| mel_to_hz(top * i as f64 / (N_MELS + 1) as f64)).collect();
    let freqs: Vec<f64> = (0..N_BINS).map(|k| sample_rate / 2.0 * k as f64 / (N_BINS - 1) as f64).collect();
    (0..N_MELS)
        .map(|i| {
            let norm = 2.0 / (edges[i + 2] - edges[i]);
            let dense: Vec<f64> = freqs
                .iter()
                .map(|&f| {
                    let lower = (f - edges[i]) / (edges[i + 1] - edges[i]);
                    let upper = (edges[i + 2] - f) / (edges[i + 2] - edges[i + 1]);
                    lower.min(upper).max(0.0) * norm
                })
                .collect();
            let start = dense.iter().position(|&w| w != 0.0).unwrap_or(0);
            let end = dense.iter().rposition(|&w| w != 0.0).map_or(start, |e| e + 1);
            (start, dense[start..end].to_vec())
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn fft_of_a_sinusoid_peaks_at_its_bin() {
        let twiddles: Vec<(f64, f64)> = (0..N_FFT / 2).map(|k| (-TAU * k as f64 / N_FFT as f64).sin_cos()).map(|(s, c)| (c, s)).collect();
        let (mut re, mut im): (Vec<f64>, Vec<f64>) = ((0..N_FFT).map(|n| (2.0 * PI * 37.0 * n as f64 / N_FFT as f64).cos()).collect(), vec![0.0; N_FFT]);
        fft(&mut re, &mut im, &twiddles);
        let mag: Vec<f64> = re.iter().zip(&im).map(|(r, i)| r.hypot(*i)).collect();
        assert!((mag[37] - N_FFT as f64 / 2.0).abs() < 1e-6);
        assert!(mag[38] < 1e-6 && mag[36] < 1e-6);
    }

    #[test]
    fn a_signal_is_at_distance_zero_from_itself_and_doubling_it_adds_ln_4() {
        // broadband noise puts every band far above the 1e-5 floor, so the power (amplitude squared)
        // of every band grows by 4
        let y: Vec<f32> = rvc_core::noise::Rng::seeded(1).normal_f32(16_000).iter().map(|v| v * 0.1).collect();
        let louder: Vec<f32> = y.iter().map(|&v| v * 2.0).collect();
        assert_eq!(log_mel_l1(&y, &y, 16_000), 0.0);
        let d = log_mel_l1(&y, &louder, 16_000);
        assert!((d - 4f64.ln()).abs() < 1e-6, "distance {d}");
    }

    #[test]
    fn slaney_mel_scale_round_trips_and_is_linear_below_one_khz() {
        for hz in [0.0, 100.0, 999.0, 1000.0, 4321.0, 20_000.0] {
            assert!((mel_to_hz(hz_to_mel(hz)) - hz).abs() < 1e-9);
        }
        assert!((hz_to_mel(1000.0) - 15.0).abs() < 1e-12);
    }
}
