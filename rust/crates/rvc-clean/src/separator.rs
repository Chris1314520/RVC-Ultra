//! BS-RoFormer 317 stereo STFT and inverse. The only accepted checkpoint
//! is the exact pre-existing local file, never downloaded by this worker.
mod graph;
use super::*;
use audio::Audio;
use ort::{ep, value::Tensor};
use rustfft::{FftPlanner, num_complex::Complex32 as C};
use std::f64::consts::PI;

const N: usize = 2048;
const H: usize = 441;
const BAND: usize = 1025;
const SR: usize = 44100;

fn session(env: &Environment, dir: &Path, cpu: bool) -> Result<Session> {
    let (model, weights) =
        graph::model(&dir.join("model_bs_roformer_ep_317_sdr_12.9755.ckpt"), cpu)?;
    let mut b = Session::builder(env)?
        .with_intra_threads(if cpu { 4 } else { 1 })
        .map_err(ort::Error::<()>::from)?;
    if !cpu {
        b = b
            .with_execution_providers([ep::CUDA::default()
                .with_arena_extend_strategy(ep::ArenaExtendStrategy::SameAsRequested)
                .build()
                .error_on_failure()])
            .map_err(ort::Error::<()>::from)?;
    }
    let mut b = b
        .with_external_initializer_file_in_memory("weights.bin", weights.into())
        .map_err(ort::Error::<()>::from)?;
    Ok(b.commit_from_memory(&model)?)
}

// Kaiser beta=5, half width 10*max(up,down), like scipy.signal.resample_poly.
fn bessel(x: f64) -> f64 {
    let (mut sum, mut term) = (1., 1.);
    for k in 1..=18 {
        term *= x * x / (4. * (k * k) as f64);
        sum += term;
    }
    sum
}
fn resample(x: &[f32], up: usize, down: usize) -> Vec<f32> {
    let rate = up.max(down);
    let half = rate * 10;
    let mut taps = (0..=2 * half)
        .map(|i| {
            let z = (i as f64 - half as f64) / half as f64;
            let t = z * 10. * PI;
            let sinc = if i == half { 1. } else { t.sin() / t };
            sinc * bessel(5. * (1. - z * z).sqrt())
        })
        .collect::<Vec<_>>();
    let scale = up as f64 / taps.iter().sum::<f64>();
    for v in &mut taps {
        *v *= scale;
    }
    let phases: Vec<_> = (0..up)
        .map(|p| {
            taps.iter()
                .skip(p)
                .step_by(up)
                .map(|v| *v as f32)
                .collect::<Vec<_>>()
        })
        .collect();
    (0..(x.len() * up).div_ceil(down))
        .map(|i| {
            let pos = i * down + half;
            let base = pos / up;
            let f = &phases[pos % up];
            let mut sum = 0.;
            for j in (base + 1).saturating_sub(f.len())..x.len().min(base + 1) {
                sum += x[j] * f[base - j];
            }
            sum
        })
        .collect()
}

fn block(model: &mut Session, x: &[&[f32]]) -> Result<Audio> {
    let n = x[0].len();
    let count = n / H + 1;
    let mut planner = FftPlanner::new();
    let fft = planner.plan_fft_forward(N);
    let ifft = planner.plan_fft_inverse(N);
    let win: Vec<f32> = (0..N)
        .map(|i| (0.5 - 0.5 * (2. * PI * i as f64 / N as f64).cos()) as f32)
        .collect();
    let mut work = vec![C::default(); N];
    let mut scratch = vec![
        C::default();
        fft.get_inplace_scratch_len()
            .max(ifft.get_inplace_scratch_len())
    ];
    let mut spec = vec![0f32; count * BAND * 4];
    for t in 0..count {
        for c in 0..2 {
            for i in 0..N {
                let j = (t * H + i).abs_diff(N / 2);
                let j = if j >= n { 2 * n - 2 - j } else { j };
                work[i] = C::new(x[c][j] * win[i], 0.);
            }
            fft.process_with_scratch(&mut work, &mut scratch);
            for f in 0..BAND {
                let idx = (t * BAND + f) * 4 + c * 2;
                spec[idx] = work[f].re;
                spec[idx + 1] = work[f].im;
            }
        }
    }
    let tensor = Tensor::from_array(([count, 4100], spec))?;
    let input = tensor.try_extract_tensor::<f32>()?.1;
    let result = model.run(ort::inputs![tensor.view()])?;
    let mask = result[0].try_extract_tensor::<f32>()?.1;
    ensure!(mask.len() == input.len(), "人声分离模型输出长度异常");
    let mut out = vec![vec![0f32; n]; 2];
    let mut denom = vec![0f32; n];
    for t in 0..count {
        for c in 0..2 {
            for f in 0..BAND {
                let idx = (t * BAND + f) * 4 + c * 2;
                work[f] = C::new(input[idx], input[idx + 1]) * C::new(mask[idx], mask[idx + 1]);
            }
            work[0].im = 0.;
            work[N / 2].im = 0.;
            for f in 1..N / 2 {
                work[N - f] = work[f].conj();
            }
            ifft.process_with_scratch(&mut work, &mut scratch);
            for i in 0..N {
                let j = (t * H + i).wrapping_sub(N / 2);
                if j < n {
                    out[c][j] += work[i].re * win[i];
                    if c == 0 {
                        denom[j] += win[i] * win[i] * N as f32;
                    }
                }
            }
        }
    }
    for v in &mut out {
        for (y, d) in v.iter_mut().zip(&denom) {
            *y /= d;
            ensure!(y.is_finite(), "人声分离出现无效采样");
        }
    }
    Ok(out)
}

pub fn run(
    env: &Environment,
    dir: &Path,
    cache: &mut Option<Session>,
    src: &Audio,
    cpu: bool,
) -> Result<Audio> {
    if cache.is_none() {
        *cache = Some(session(env, dir, cpu)?);
    }
    let model = cache.as_mut().unwrap();
    let x = src.iter().map(|v| resample(v, 147, 160)).collect::<Audio>();
    let n = x[0].len();
    let mut out = vec![vec![0.; n]; src.len()];
    let mut start = 0;
    loop {
        let end = n.min(start + 8 * SR);
        let y = block(model, &[&x[0][start..end], &x[x.len() - 1][start..end]])?;
        for i in 0..end - start {
            let w = if start != 0 && i < 2 * SR {
                audio::ramp(i, 2 * SR)
            } else {
                1.
            };
            for c in 0..out.len() {
                let z = if src.len() == 1 {
                    (y[0][i] + y[1][i]) * 0.5
                } else {
                    y[c][i]
                };
                out[c][start + i] = z * w + out[c][start + i] * (1. - w);
            }
        }
        if end == n {
            break;
        }
        start = end - 2 * SR;
    }
    for v in &mut out {
        *v = resample(v, 160, 147);
        v.truncate(src[0].len());
    }
    Ok(out)
}

#[test]
fn polyphase_timing_and_gain() {
    let x = vec![0.4; 4801];
    let y = resample(&x, 147, 160);
    assert_eq!(y.len(), 4411);
    let z = resample(&y, 160, 147);
    assert!(z[24..4777].iter().all(|v| (v - 0.4).abs() < 0.001));
}
