//! The end of RMVPE on the CPU: its bidirectional GRU (one layer, 256 hidden units) and the linear
//! layer + sigmoid after it, given the GRU's input gates for every frame (the "split" RMVPE of
//! `tools/py/export_rmvpe_split.py`, which computes those on the GPU).
//!
//! On the GPU the recurrence is 97% of RMVPE's time: one small matrix-vector product per 10 ms
//! frame, each waiting for the last. On the CPU a step takes a few microseconds and the two
//! directions run on two threads. What bounds a step is reading the 768 x 256 recurrent weights
//! from the L2 cache: they are kept in FP16 (they are FP16 values to begin with, so nothing changes)
//! and widened in registers (F16C), which halves the bytes read.
//!
//! The arithmetic follows `torch.nn.GRU` (gates r, z, n; `n = tanh(W_in x + b_in + r * (W_hn h + b_hn))`).
//! With `half`, every value RVC's half-precision run keeps in FP16 is rounded to FP16 here too:
//! the hidden state after each step (it is the GRU's output, which cuDNN reads back for the next
//! step), the linear layer's output and the sigmoid. Sums run in float32, as cuDNN's do; the
//! exponentials are a polynomial accurate to about 1e-7 (cuDNN uses fast approximations too).

use anyhow::{Result, ensure};
use half::f16;

pub const HIDDEN: usize = 256;
const GATES: usize = 3 * HIDDEN;
/// Width of one frame of the GRU's output (forward state, then backward).
pub const OUTPUT: usize = 2 * HIDDEN;

/// The recurrent half of a bidirectional GRU.
pub struct BiGru {
    directions: [Direction; 2],
}

struct Direction {
    /// PyTorch's `weight_hh_l0` (or `_reverse`) transposed: `[HIDDEN][GATES]`, so a step adds
    /// `h[k]` times one contiguous row to all 768 gate sums at once.
    w_t: Vec<f32>,
    /// The same as FP16 bits, when every weight is exactly an FP16 value.
    w_t_half: Option<Vec<u16>>,
    b_hh: Vec<f32>,
}

impl Direction {
    fn new(w_hh: &[f32], b_hh: &[f32]) -> Self {
        let mut w_t = vec![0.0f32; GATES * HIDDEN];
        for (i, row) in w_hh.chunks_exact(HIDDEN).enumerate() {
            for (k, &x) in row.iter().enumerate() {
                w_t[k * GATES + i] = x;
            }
        }
        let exact = w_t.iter().all(|&x| f16::from_f32(x).to_f32() == x);
        let w_t_half = exact.then(|| w_t.iter().map(|&x| f16::from_f32(x).to_bits()).collect());
        Self { w_t, w_t_half, b_hh: b_hh.to_vec() }
    }

    /// One time step: `h` becomes the next hidden state. `gi` is `W_ih x + b_ih` for this frame.
    fn step(&self, kernel: Kernel, gi: &[f32], h: &mut [f32; HIDDEN], gh: &mut [f32; GATES], half: bool) {
        match kernel {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `Kernel::Avx2` is only chosen when the CPU has AVX2, FMA and F16C.
            Kernel::Avx2 => unsafe { simd::step(self, gi, h, gh, half) },
            Kernel::Portable => {
                gh.copy_from_slice(&self.b_hh);
                for (&hk, row) in h.iter().zip(self.w_t.chunks_exact(GATES)) {
                    for (o, &w) in gh.iter_mut().zip(row) {
                        *o += hk * w;
                    }
                }
                for j in 0..HIDDEN {
                    let r = sigmoid(gi[j] + gh[j]);
                    let z = sigmoid(gi[HIDDEN + j] + gh[HIDDEN + j]);
                    let n = (gi[2 * HIDDEN + j] + r * gh[2 * HIDDEN + j]).tanh();
                    let next = (1.0 - z) * n + z * h[j];
                    h[j] = if half { round_half(next) } else { next };
                }
            }
        }
    }
}

impl BiGru {
    /// `w_hh` is `[2][3 * HIDDEN][HIDDEN]`, `b_hh` is `[2][3 * HIDDEN]` (PyTorch's layout).
    pub fn new(w_hh: &[f32], b_hh: &[f32]) -> Result<Self> {
        ensure!(w_hh.len() == 2 * GATES * HIDDEN, "GRU recurrent weights have {} values, expected {}", w_hh.len(), 2 * GATES * HIDDEN);
        ensure!(b_hh.len() == 2 * GATES, "GRU recurrent biases have {} values, expected {}", b_hh.len(), 2 * GATES);
        let (wf, wb) = w_hh.split_at(GATES * HIDDEN);
        let (bf, bb) = b_hh.split_at(GATES);
        Ok(Self { directions: [Direction::new(wf, bf), Direction::new(wb, bb)] })
    }

    /// `gates` is `[frames][2 * 3 * HIDDEN]`: `W_ih x + b_ih` of the forward direction, then of the
    /// backward one. Returns `[frames][OUTPUT]`, the hidden states of both directions per frame.
    pub fn run(&self, gates: &[f32], frames: usize, half: bool) -> Result<Vec<f32>> {
        self.run_with(Kernel::best(), gates, frames, half)
    }

    fn run_with(&self, kernel: Kernel, gates: &[f32], frames: usize, half: bool) -> Result<Vec<f32>> {
        ensure!(gates.len() == frames * 2 * GATES, "GRU input has {} values for {frames} frames", gates.len());
        let (mut forward, mut backward) = (Vec::new(), Vec::new());
        crate::par::run_all(vec![
            Box::new(|| forward = self.direction(kernel, 0, gates, frames, half)),
            Box::new(|| backward = self.direction(kernel, 1, gates, frames, half)),
        ]);
        let mut out = vec![0.0f32; frames * OUTPUT];
        for ((row, f), b) in out.chunks_exact_mut(OUTPUT).zip(forward.chunks_exact(HIDDEN)).zip(backward.chunks_exact(HIDDEN)) {
            row[..HIDDEN].copy_from_slice(f);
            row[HIDDEN..].copy_from_slice(b);
        }
        Ok(out)
    }

    /// One direction over all frames: `[frames][HIDDEN]`, in frame order.
    fn direction(&self, kernel: Kernel, d: usize, gates: &[f32], frames: usize, half: bool) -> Vec<f32> {
        let dir = &self.directions[d];
        let mut out = vec![0.0f32; frames * HIDDEN];
        let mut h = [0.0f32; HIDDEN];
        let mut gh = [0.0f32; GATES];
        for step in 0..frames {
            let t = if d == 0 { step } else { frames - 1 - step };
            dir.step(kernel, &gates[t * 2 * GATES + d * GATES..][..GATES], &mut h, &mut gh, half);
            out[t * HIDDEN..(t + 1) * HIDDEN].copy_from_slice(&h);
        }
        out
    }
}

/// A linear layer followed by a sigmoid (RMVPE's `fc[1]` and `fc[3]`; the dropout between them does
/// nothing at inference).
pub struct LinearSigmoid {
    /// `[outputs][inputs]` row-major.
    weight: Vec<f32>,
    bias: Vec<f32>,
    inputs: usize,
}

/// Rows of the input computed together, so each weight row loaded serves this many products.
const ROWS: usize = 4;

impl LinearSigmoid {
    pub fn new(weight: &[f32], bias: &[f32]) -> Result<Self> {
        let outputs = bias.len();
        ensure!(outputs > 0 && weight.len() % outputs == 0, "linear layer: {} weights for {outputs} outputs", weight.len());
        let inputs = weight.len() / outputs;
        ensure!(inputs % 8 == 0, "linear layer: {inputs} inputs is not a multiple of 8");
        Ok(Self { weight: weight.to_vec(), bias: bias.to_vec(), inputs })
    }

    pub fn outputs(&self) -> usize {
        self.bias.len()
    }

    /// `x` is `[rows][inputs]`; returns `[rows][outputs]`, split over the CPU's threads.
    pub fn run(&self, x: &[f32], half: bool) -> Result<Vec<f32>> {
        self.run_with(Kernel::best(), x, half)
    }

    fn run_with(&self, kernel: Kernel, x: &[f32], half: bool) -> Result<Vec<f32>> {
        ensure!(x.len() % self.inputs == 0, "linear layer input has {} values, not rows of {}", x.len(), self.inputs);
        let (rows, outputs) = (x.len() / self.inputs, self.outputs());
        let mut out = vec![0.0f32; rows * outputs];
        crate::par::rows_mut(&mut out, outputs, 64, |first, os| {
            let xs = &x[first * self.inputs..][..os.len() / outputs * self.inputs];
            for (group, o) in xs.chunks(ROWS * self.inputs).zip(os.chunks_mut(ROWS * outputs)) {
                self.rows(kernel, group, o, half);
            }
        });
        Ok(out)
    }

    /// Up to [`ROWS`] rows of `x` into as many rows of `out`. A short group is padded with zero
    /// rows, so every row gets the same arithmetic wherever the work was split.
    fn rows(&self, kernel: Kernel, x: &[f32], out: &mut [f32], half: bool) {
        let (n, outputs) = (x.len() / self.inputs, self.outputs());
        let padded;
        let x = if n < ROWS && kernel != Kernel::Portable {
            padded = [x, &vec![0.0; (ROWS - n) * self.inputs]].concat();
            &padded[..]
        } else {
            x
        };
        let mut y = [0.0f32; ROWS];
        for (o, (w, &b)) in self.weight.chunks_exact(self.inputs).zip(&self.bias).enumerate() {
            match kernel {
                #[cfg(target_arch = "x86_64")]
                // SAFETY: as in `Direction::step`.
                Kernel::Avx2 => unsafe { simd::dots4(w, x, self.inputs, &mut y) },
                _ => {
                    for (r, slot) in y.iter_mut().take(n).enumerate() {
                        *slot = w.iter().zip(&x[r * self.inputs..(r + 1) * self.inputs]).map(|(a, b)| a * b).sum();
                    }
                }
            }
            for r in 0..n {
                let v = y[r] + b;
                out[r * outputs + o] = if half { round_half(sigmoid(round_half(v))) } else { sigmoid(v) };
            }
        }
    }
}

/// Which code runs the inner loops.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Kernel {
    #[cfg(target_arch = "x86_64")]
    Avx2,
    Portable,
}

impl Kernel {
    fn best() -> Self {
        #[cfg(target_arch = "x86_64")]
        if simd::available() {
            return Self::Avx2;
        }
        Self::Portable
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn round_half(x: f32) -> f32 {
    crate::fp16::round_to_f16(x)
}

#[cfg(target_arch = "x86_64")]
mod simd {
    use super::{Direction, GATES, HIDDEN};
    use std::arch::x86_64::*;

    pub fn available() -> bool {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") && std::is_x86_feature_detected!("f16c")
    }

    const LANES: usize = 8;
    /// Accumulators held in registers while the gate sums are built: 12 independent chains keep
    /// the FMA units busy, and the 96 outputs they cover need no horizontal sums.
    const REGS: usize = 12;
    const BLOCK: usize = LANES * REGS;
    const _: () = assert!(GATES % BLOCK == 0 && HIDDEN % LANES == 0);

    /// `gh = b + W h`, then the gate arithmetic, eight hidden units at a time.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn step(dir: &Direction, gi: &[f32], h: &mut [f32; HIDDEN], gh: &mut [f32; GATES], half: bool) {
        assert!(gi.len() == GATES && dir.b_hh.len() == GATES && dir.w_t.len() == GATES * HIDDEN);
        let b = dir.b_hh.as_ptr();
        for block in (0..GATES).step_by(BLOCK) {
            // SAFETY (every load and store in this function): offsets stay within the lengths
            // asserted above (GATES for gi, b, gh; GATES * HIDDEN for the weights; HIDDEN for h).
            let mut acc: [__m256; REGS] = std::array::from_fn(|j| unsafe { _mm256_loadu_ps(b.add(block + j * LANES)) });
            match &dir.w_t_half {
                Some(w) => {
                    let wp = w.as_ptr();
                    for (k, &hk) in h.iter().enumerate() {
                        let hv = _mm256_set1_ps(hk);
                        for (j, a) in acc.iter_mut().enumerate() {
                            let bits = unsafe { _mm_loadu_si128(wp.add(k * GATES + block + j * LANES).cast()) };
                            *a = _mm256_fmadd_ps(_mm256_cvtph_ps(bits), hv, *a);
                        }
                    }
                }
                None => {
                    let wp = dir.w_t.as_ptr();
                    for (k, &hk) in h.iter().enumerate() {
                        let hv = _mm256_set1_ps(hk);
                        for (j, a) in acc.iter_mut().enumerate() {
                            let wv = unsafe { _mm256_loadu_ps(wp.add(k * GATES + block + j * LANES)) };
                            *a = _mm256_fmadd_ps(wv, hv, *a);
                        }
                    }
                }
            }
            for (j, a) in acc.iter().enumerate() {
                unsafe { _mm256_storeu_ps(gh.as_mut_ptr().add(block + j * LANES), *a) };
            }
        }
        let one = _mm256_set1_ps(1.0);
        let (gi, gh, hp) = (gi.as_ptr(), gh.as_ptr(), h.as_mut_ptr());
        for j in (0..HIDDEN).step_by(LANES) {
            let load = |p: *const f32| unsafe { _mm256_loadu_ps(p.add(j)) };
            let r = sigmoid(_mm256_add_ps(load(gi), load(gh)));
            let z = sigmoid(_mm256_add_ps(load(unsafe { gi.add(HIDDEN) }), load(unsafe { gh.add(HIDDEN) })));
            let n = tanh(_mm256_add_ps(load(unsafe { gi.add(2 * HIDDEN) }), _mm256_mul_ps(r, load(unsafe { gh.add(2 * HIDDEN) }))));
            let prev = load(hp);
            let mut next = _mm256_add_ps(_mm256_mul_ps(_mm256_sub_ps(one, z), n), _mm256_mul_ps(z, prev));
            if half {
                next = _mm256_cvtph_ps(_mm256_cvtps_ph::<{ _MM_FROUND_TO_NEAREST_INT }>(next));
            }
            unsafe { _mm256_storeu_ps(hp.add(j), next) };
        }
    }

    /// `y[r] = w . x[r]` for four rows of `x`, each `inputs` long.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dots4(w: &[f32], x: &[f32], inputs: usize, y: &mut [f32; 4]) {
        assert!(w.len() == inputs && x.len() == 4 * inputs && inputs % LANES == 0);
        let mut acc = [_mm256_setzero_ps(); 4];
        for k in (0..inputs).step_by(LANES) {
            // SAFETY: k + LANES <= inputs, and row r of x is [r * inputs, (r + 1) * inputs)
            let wv = unsafe { _mm256_loadu_ps(w.as_ptr().add(k)) };
            for (r, a) in acc.iter_mut().enumerate() {
                *a = _mm256_fmadd_ps(wv, unsafe { _mm256_loadu_ps(x.as_ptr().add(r * inputs + k)) }, *a);
            }
        }
        for (slot, a) in y.iter_mut().zip(acc) {
            *slot = hsum(a);
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    fn hsum(v: __m256) -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps::<0b01>(s, s)))
    }

    /// e^x, Cephes' `expf`: x = n ln 2 + r with |r| <= ln 2 / 2, a degree-5 polynomial for e^r,
    /// times 2^n through the exponent bits. Inputs are clamped to where the result is a normal float.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub fn exp(x: __m256) -> __m256 {
        let x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.336_54)), _mm256_set1_ps(88.376_26));
        let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(x, _mm256_set1_ps(std::f32::consts::LOG2_E)));
        let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693_359_4), x);
        let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.121_944_4e-4), r);
        let mut p = _mm256_set1_ps(1.987_569_1e-4);
        for c in [1.398_199_9e-3, 8.333_452e-3, 4.166_579_6e-2, 1.666_666_5e-1, 5.000_000_1e-1] {
            p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c));
        }
        let e_r = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0)));
        let two_n = _mm256_slli_epi32::<23>(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)));
        _mm256_mul_ps(e_r, _mm256_castsi256_ps(two_n))
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    fn sigmoid(x: __m256) -> __m256 {
        let one = _mm256_set1_ps(1.0);
        _mm256_div_ps(one, _mm256_add_ps(one, exp(_mm256_sub_ps(_mm256_setzero_ps(), x))))
    }

    /// tanh x = 2 sigmoid(2x) - 1 (absolute error about 1e-7).
    #[target_feature(enable = "avx2,fma,f16c")]
    fn tanh(x: __m256) -> __m256 {
        let two = _mm256_set1_ps(2.0);
        _mm256_fmsub_ps(two, sigmoid(_mm256_mul_ps(two, x)), _mm256_set1_ps(1.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tiny deterministic generator for test weights.
    fn values(n: usize, seed: u32, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2654435761).max(1);
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s as f32 / u32::MAX as f32 - 0.5) * scale
            })
            .collect()
    }

    fn fp16_values(n: usize, seed: u32, scale: f32) -> Vec<f32> {
        values(n, seed, scale).into_iter().map(round_half).collect()
    }

    /// Straightforward float64 GRU, as torch.nn.GRU defines it.
    fn reference(w_hh: &[f32], b_hh: &[f32], gates: &[f32], frames: usize) -> Vec<f64> {
        let mut out = vec![0.0f64; frames * OUTPUT];
        for d in 0..2 {
            let (w, b) = (&w_hh[d * GATES * HIDDEN..][..GATES * HIDDEN], &b_hh[d * GATES..][..GATES]);
            let mut h = vec![0.0f64; HIDDEN];
            for step in 0..frames {
                let t = if d == 0 { step } else { frames - 1 - step };
                let gi = &gates[t * 2 * GATES + d * GATES..][..GATES];
                let gh: Vec<f64> =
                    (0..GATES).map(|i| (0..HIDDEN).map(|k| w[i * HIDDEN + k] as f64 * h[k]).sum::<f64>() + b[i] as f64).collect();
                let sig = |x: f64| 1.0 / (1.0 + (-x).exp());
                h = (0..HIDDEN)
                    .map(|j| {
                        let r = sig(gi[j] as f64 + gh[j]);
                        let z = sig(gi[HIDDEN + j] as f64 + gh[HIDDEN + j]);
                        let n = (gi[2 * HIDDEN + j] as f64 + r * gh[2 * HIDDEN + j]).tanh();
                        (1.0 - z) * n + z * h[j]
                    })
                    .collect();
                out[t * OUTPUT + d * HIDDEN..][..HIDDEN].copy_from_slice(&h);
            }
        }
        out
    }

    fn kernels() -> Vec<Kernel> {
        let mut k = vec![Kernel::Portable];
        if Kernel::best() != Kernel::Portable {
            k.push(Kernel::best());
        }
        k
    }

    #[test]
    fn gru_matches_float64_reference() {
        let frames = 37;
        // FP16-exact weights (the fast path) and arbitrary ones (the float32 path)
        for w_hh in [fp16_values(2 * GATES * HIDDEN, 1, 0.2), values(2 * GATES * HIDDEN, 1, 0.2)] {
            let b_hh = values(2 * GATES, 2, 0.5);
            let gru = BiGru::new(&w_hh, &b_hh).unwrap();
            let gates = values(frames * 2 * GATES, 3, 4.0);
            let want = reference(&w_hh, &b_hh, &gates, frames);
            for kernel in kernels() {
                let ours = gru.run_with(kernel, &gates, frames, false).unwrap();
                let worst = ours.iter().zip(&want).map(|(&a, &b)| (a as f64 - b).abs()).fold(0.0, f64::max);
                assert!(worst < 2e-5, "{kernel:?}: max difference {worst}");
                // the backward direction starts from the last frame: its state there has seen one input
                assert!(ours[(frames - 1) * OUTPUT + HIDDEN..].iter().any(|&x| x != 0.0));
            }
        }
        assert!(BiGru::new(&fp16_values(2 * GATES * HIDDEN, 1, 0.2), &values(2 * GATES, 2, 0.5)).unwrap().directions[0].w_t_half.is_some());
        assert!(BiGru::new(&values(2 * GATES * HIDDEN, 1, 0.2), &values(2 * GATES, 2, 0.5)).unwrap().directions[0].w_t_half.is_none());
    }

    #[test]
    fn half_rounds_every_state_to_fp16() {
        let frames = 9;
        let gru = BiGru::new(&fp16_values(2 * GATES * HIDDEN, 4, 0.2), &values(2 * GATES, 5, 0.5)).unwrap();
        let gates = values(frames * 2 * GATES, 6, 4.0);
        for kernel in kernels() {
            let out = gru.run_with(kernel, &gates, frames, true).unwrap();
            assert!(out.iter().all(|&x| round_half(x) == x), "{kernel:?}");
        }
    }

    #[test]
    fn linear_sigmoid_matches_direct_sum() {
        // 302 rows: groups of four and a remainder
        let (inputs, outputs, rows) = (512, 360, 302);
        let layer = LinearSigmoid::new(&values(inputs * outputs, 7, 0.1), &values(outputs, 8, 1.0)).unwrap();
        let x = values(rows * inputs, 9, 2.0);
        for kernel in kernels() {
            let ours = layer.run_with(kernel, &x, false).unwrap();
            for r in [0, 1, rows / 2, rows - 2, rows - 1] {
                for o in [0, 7, outputs - 1] {
                    let y: f64 = (0..inputs).map(|k| layer.weight[o * inputs + k] as f64 * x[r * inputs + k] as f64).sum::<f64>()
                        + layer.bias[o] as f64;
                    let want = 1.0 / (1.0 + (-y).exp());
                    assert!((ours[r * outputs + o] as f64 - want).abs() < 1e-5, "{kernel:?} row {r} output {o}");
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn vector_exp_is_accurate() {
        if !simd::available() {
            return;
        }
        use std::arch::x86_64::*;
        let mut worst = 0.0f64;
        // the whole range where e^x is a normal float (the clamp's)
        for i in -7900..8000 {
            let x = i as f32 * 0.011;
            // SAFETY: the CPU has the features (checked above)
            let got = unsafe {
                let mut out = [0.0f32; 8];
                _mm256_storeu_ps(out.as_mut_ptr(), simd::exp(_mm256_set1_ps(x)));
                out[0]
            };
            let want = (x as f64).exp();
            worst = worst.max((got as f64 - want).abs() / want);
        }
        assert!(worst < 3e-7, "relative error {worst}");
    }
}
