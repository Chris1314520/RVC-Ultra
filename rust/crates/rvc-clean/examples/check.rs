//! Offline quality probe, accepts pairs of PCM24 WAVs.
use anyhow::{Result, ensure};
use rustfft::{FftPlanner, num_complex::Complex32 as C};
use std::f32::consts::PI;
fn read(path: &str) -> Result<(hound::WavSpec, Vec<f32>)> {
    let mut file = hound::WavReader::open(path)?;
    let spec = file.spec();
    ensure!(
        spec.sample_rate == 48000 && spec.bits_per_sample == 24,
        "WAV format mismatch"
    );
    let pcm = file
        .samples::<i32>()
        .map(|v| v.map(|x| x as f32 / 8388608.))
        .collect::<Result<Vec<_>, _>>()?;
    Ok((spec, pcm))
}
fn log_mel(x: &[f32], ch: usize) -> Vec<f32> {
    const N: usize = 2048;
    let mut fft = FftPlanner::new();
    let plan = fft.plan_fft_forward(N);
    let mut buf = vec![C::default(); N];
    let win: Vec<_> = (0..N)
        .map(|i| 0.5 - 0.5 * (2. * PI * i as f32 / N as f32).cos())
        .collect();
    let mel = |hz: f32| (1. + hz / 700.).ln();
    let weights: Vec<_> = (0..=N / 2)
        .map(|i| mel(i as f32 * 48000. / N as f32) / mel(18000.) * 81.)
        .collect();
    let mut out = vec![];
    for c in 0..ch {
        for start in (0..(x.len() / ch).saturating_sub(N)).step_by(480) {
            for i in 0..N {
                buf[i] = C::new(x[(start + i) * ch + c] * win[i], 0.);
            }
            plan.process(&mut buf);
            let mut bands = [0f32; 82];
            for (&p, b) in weights.iter().zip(&buf) {
                let k = p as usize;
                if k >= 81 {
                    break;
                }
                bands[k] += (1. - p.fract()) * b.norm_sqr();
                bands[k + 1] += p.fract() * b.norm_sqr();
            }
            out.extend(bands[1..81].iter().map(|b| 10. * b.max(1e-6).log10()));
        }
    }
    out
}
fn main() -> Result<()> {
    let argv: Vec<_> = std::env::args().skip(1).collect();
    for args in argv.chunks_exact(2) {
        let (a, x) = read(&args[0])?;
        let (b, y) = read(&args[1])?;
        ensure!(a == b && x.len() == y.len(), "shape mismatch");
        let dot = |x: &[f32], y: &[f32]| {
            x.iter()
                .zip(y)
                .map(|(&a, &b)| a as f64 * b as f64)
                .sum::<f64>()
        };
        let xx = dot(&x, &x);
        let yy = dot(&y, &y);
        let xy = dot(&x, &y);
        let corr = xy / (xx * yy).sqrt();
        let snr = 10. * (xx / (xx + yy - 2. * xy)).log10();
        let ch = a.channels as usize;
        let p = log_mel(&x, ch);
        let q = log_mel(&y, ch);
        let mae = p
            .iter()
            .zip(&q)
            .map(|(a, b)| f64::from((a - b).abs()))
            .sum::<f64>()
            / p.len() as f64;
        println!(
            "{} {} frames={} ch={} corr={:.8} residual_snr={:.2}dB mel_mae={:.4}dB gain={:.3}dB peak={:.3}",
            args[0],
            args[1],
            x.len() / ch,
            ch,
            corr,
            snr,
            mae,
            10. * (yy / xx).log10(),
            y.iter().fold(0f32, |m, v| m.max(v.abs()))
        );
    }
    Ok(())
}
