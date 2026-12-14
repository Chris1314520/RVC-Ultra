//! DeepFilterNet3, 48 kHz. Based on the installed MIT implementation by
//! Hendrik Schröter. Models and license live in 净音组件/assets.
use super::*;
use ort::value::Tensor;
use rustfft::{Fft, FftPlanner, num_complex::Complex32 as C};
use std::sync::Arc;
const N: usize = 960;
const H: usize = 480;
const F: usize = 481;
const LOW: usize = 96;
const MODEL: [(&str, &str); 3] = [
    (
        "enc.onnx",
        "7c5399d3da8a50ebef1c1a0ae421b33376aa5e45d0e92df16da7e83c9c131916",
    ),
    (
        "erb_dec.onnx",
        "ab669a1d10afe20911728b33053a452071042317a90581092b325da7b2f9d895",
    ),
    (
        "df_dec.onnx",
        "23114ce3b0f6464b763ee62f7bb8aab6b2a129a21eabd5bcfe59413db05f278a",
    ),
];
pub struct Filter {
    enc: Session,
    erb: Session,
    df: Session,
    win: Vec<f32>,
    edges: [usize; 33],
    fft: Arc<dyn Fft<f32>>,
    ifft: Arc<dyn Fft<f32>>,
}
impl Filter {
    pub fn load(env: &Environment, dir: &Path) -> Result<Self> {
        let load = |i: usize| -> Result<Session> {
            let (name, hash) = MODEL[i];
            let bytes = checked(&dir.join(name), 12_000_000, hash)?;
            let mut b = Session::builder(env)?
                .with_intra_threads(2)
                .map_err(ort::Error::<()>::from)?
                .with_intra_op_spinning(false)
                .map_err(ort::Error::<()>::from)?;
            Ok(b.commit_from_memory(&bytes)?)
        };
        let mut planner = FftPlanner::new();
        let pi = std::f64::consts::PI;
        let win = (0..N)
            .map(|i| (pi * 0.5 * (pi * (i as f64 + 0.5) / N as f64).sin().powi(2)).sin() as f32)
            .collect();
        let mut edges = [0; 33];
        let base = 24.7f64 * 9.265;
        for i in 1..32 {
            let f = base * ((24000. / base).ln_1p() * i as f64 / 32.).exp_m1();
            edges[i] = (edges[i - 1] + 2).max((f / 50.).round() as usize);
        }
        edges[32] = F;
        Ok(Self {
            enc: load(0)?,
            erb: load(1)?,
            df: load(2)?,
            win,
            edges,
            fft: planner.plan_fft_forward(N),
            ifft: planner.plan_fft_inverse(N),
        })
    }
    pub fn process(&mut self, x: &[f32]) -> Result<Vec<f32>> {
        let mut out = Vec::<f32>::with_capacity(x.len());
        let mut start = 0;
        loop {
            let end = (start + RATE * 20).min(x.len());
            let mut z = self.block(&x[start..end])?;
            for i in 0..out.len() - start {
                let w = audio::ramp(i, RATE * 2);
                z[i] = z[i] * w + out[start + i] * (1. - w);
            }
            out.truncate(start);
            out.extend(z);
            if end == x.len() {
                break;
            }
            start = end - RATE * 2;
        }
        Ok(out)
    }
    fn block(&mut self, x: &[f32]) -> Result<Vec<f32>> {
        let count = x.len() / H + 2;
        let mut spec = Vec::with_capacity(count * F);
        let mut work = vec![C::default(); N];
        let mut scratch = vec![
            C::default();
            self.fft
                .get_inplace_scratch_len()
                .max(self.ifft.get_inplace_scratch_len())
        ];
        let mut erb = vec![0f32; count * 32];
        let mut low = vec![0f32; count * LOW * 2];
        let mut avg = std::array::from_fn::<_, 32, _>(|i| (-60. - 30. * i as f64 / 31.) as f32);
        let mut mag = std::array::from_fn::<_, LOW, _>(|i| (1e-3 - 9e-4 * i as f64 / 95.) as f32);
        for t in 0..count {
            for (i, v) in work.iter_mut().enumerate() {
                let pos = (t * H + i).wrapping_sub(H);
                *v = C::new(x.get(pos).copied().unwrap_or_default() * self.win[i], 0.);
            }
            self.fft.process_with_scratch(&mut work, &mut scratch);
            for v in &mut work[..F] {
                *v /= N as f32;
            }
            spec.extend_from_slice(&work[..F]);
            for (b, mean) in avg.iter_mut().enumerate() {
                let band = &work[self.edges[b]..self.edges[b + 1]];
                let db = 10.
                    * (band.iter().map(C::norm_sqr).sum::<f32>() / band.len() as f32 + 1e-10)
                        .log10();
                *mean += (db - *mean) * 0.01;
                if t >= 2 {
                    erb[(t - 2) * 32 + b] = (db - *mean) / 40.;
                }
            }
            for i in 0..LOW {
                mag[i] += (work[i].norm() - mag[i]) * 0.01;
                if t >= 2 {
                    let z = work[i] / mag[i].max(1e-20).sqrt();
                    low[(t - 2) * LOW + i] = z.re;
                    low[(count + t - 2) * LOW + i] = z.im;
                }
            }
        }
        let e = self.enc.run(ort::inputs![
            "feat_erb"=>Tensor::from_array(([1,1,count,32],erb))?,
            "feat_spec"=>Tensor::from_array(([1,2,count,LOW],low))?
        ])?;
        let masks=self.erb.run(ort::inputs!["e0"=>e[0].view(),"e1"=>e[1].view(),"e2"=>e[2].view(),"e3"=>e[3].view(),"emb"=>e[4].view()])?;
        let coeffs = self
            .df
            .run(ort::inputs!["emb"=>e[4].view(),"c0"=>e[5].view()])?;
        let mask = masks[0].try_extract_tensor::<f32>()?.1;
        let coef = coeffs[0].try_extract_tensor::<f32>()?.1;
        ensure!(
            mask.len() == count * 32 && coef.len() == count * LOW * 10,
            "降噪模型输出维度异常"
        );
        let mut out = Vec::with_capacity(count * H);
        let mut tail = [0f32; H];
        for t in 0..count {
            for i in 0..LOW {
                let mut z = C::default();
                for k in 0..5 {
                    let r = (t + k).wrapping_sub(2);
                    if r < count {
                        let c = (t * LOW + i) * 10 + k * 2;
                        z += spec[r * F + i] * C::new(coef[c], coef[c + 1]);
                    }
                }
                work[i] = z;
            }
            for b in 0..32 {
                for i in self.edges[b].max(LOW)..self.edges[b + 1] {
                    work[i] = spec[t * F + i] * mask[t * 32 + b];
                }
            }
            work[0].im = 0.;
            work[H].im = 0.;
            for i in 1..H {
                work[N - i] = work[i].conj();
            }
            self.ifft.process_with_scratch(&mut work, &mut scratch);
            for i in 0..H {
                if t != 0 {
                    out.push(tail[i] + work[i].re * self.win[i]);
                }
                tail[i] = work[H + i].re * self.win[H + i];
            }
        }
        out.truncate(x.len());
        Ok(out)
    }
}
