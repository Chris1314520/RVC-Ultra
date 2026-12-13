//! `rms_mix_rate`: pull the loudness of the converted audio towards the input's.
//! 1 keeps the voice's own loudness, 0 takes the input's envelope completely.

use rvc_core::post::librosa_rms;

/// Scale `audio` (converted) by `(rms(source) / rms(audio)) ^ (1 - rate)`, with both envelopes
/// measured over 40 ms windows every 10 ms. `source` is the input aligned with `audio`.
pub fn mix(audio: &mut [f32], source: &[f32], zc: usize, rate: f64) {
    if rate >= 1.0 || audio.is_empty() || source.is_empty() {
        return;
    }
    let n = audio.len();
    let envelope = |signal: &[f32]| stretch(&librosa_rms(signal, 4 * zc, zc), n);
    let wanted = envelope(&source[..source.len().min(n)]);
    let current = envelope(audio);
    let power = (1.0 - rate) as f32;
    for ((sample, &w), &c) in audio.iter_mut().zip(&wanted).zip(&current) {
        *sample *= (w / c.max(1e-3)).powf(power);
    }
}

/// `F.interpolate(x, size=n + 1, mode="linear", align_corners=True)[:-1]`.
fn stretch(values: &[f32], n: usize) -> Vec<f32> {
    let last = values.len() - 1;
    let step = last as f32 / n as f32;
    (0..n)
        .map(|i| {
            let at = i as f32 * step;
            let low = (at as usize).min(last);
            let high = (low + 1).min(last);
            let t = at - low as f32;
            values[low] * (1.0 - t) + values[high] * t
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(level: f32, n: usize) -> Vec<f32> {
        (0..n).map(|i| level * (i as f32 * 0.2).sin()).collect()
    }

    #[test]
    fn takes_the_inputs_loudness_at_rate_zero_and_leaves_it_at_one() {
        let source = tone(0.1, 9600);
        let mut kept = tone(0.4, 9600);
        mix(&mut kept, &source, 480, 1.0);
        assert_eq!(kept, tone(0.4, 9600));
        let mut matched = tone(0.4, 9600);
        mix(&mut matched, &source, 480, 0.0);
        let rms = |x: &[f32]| (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt();
        // away from the zero-padded ends both envelopes are steady
        let (a, b) = (rms(&matched[2000..7000]), rms(&source[2000..7000]));
        assert!((a / b - 1.0).abs() < 0.02, "{a} vs {b}");
    }

    #[test]
    fn stretch_hits_the_ends_like_align_corners() {
        assert_eq!(stretch(&[0.0, 1.0, 2.0], 4), vec![0.0, 0.5, 1.0, 1.5]);
    }
}
