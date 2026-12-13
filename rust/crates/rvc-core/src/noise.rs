//! A small seedable Gaussian generator for the two random draws of synthesis: the
//! acoustic model's sampling noise (`torch.randn_like(m_p)`) and the sine source's
//! additive noise (`torch.randn_like(sine_waves)`).
//!
//! RVC-Ultra draws them from PyTorch's CUDA generator, which cannot be reproduced
//! here, so comparison runs feed the recorded draws in (`noise.0`, `noise.1` of a
//! recording) and normal runs use this generator. Nothing about the voice depends on
//! which stream the draws come from, only on their distribution: independent N(0, 1).
//!
//! xoshiro256++ (Blackman & Vigna, public domain) seeded through SplitMix64, and the
//! Box-Muller transform in `f64`. Written out here so the crate needs no dependency.

/// xoshiro256++ with a cached second Box-Muller value.
#[derive(Clone, Debug)]
pub struct Rng {
    state: [u64; 4],
    spare: Option<f64>,
}

/// SplitMix64, the recommended way to expand one seed into xoshiro's 256 bits of state.
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl Rng {
    pub fn seeded(seed: u64) -> Self {
        let mut s = seed;
        let state = [splitmix64(&mut s), splitmix64(&mut s), splitmix64(&mut s), splitmix64(&mut s)];
        Self { state, spare: None }
    }

    /// From an explicit xoshiro state (for tests against the reference implementation).
    pub fn from_state(state: [u64; 4]) -> Self {
        Self { state, spare: None }
    }

    pub fn next_u64(&mut self) -> u64 {
        let s = &mut self.state;
        let result = s[0].wrapping_add(s[3]).rotate_left(23).wrapping_add(s[0]);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        result
    }

    /// Uniform in `[0, 1)` with 53 random bits.
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// One standard normal value. Box-Muller makes two per round; the second is kept for the next call.
    pub fn next_normal(&mut self) -> f64 {
        if let Some(value) = self.spare.take() {
            return value;
        }
        let u1 = 1.0 - self.next_f64(); // (0, 1], so the logarithm is finite
        let u2 = self.next_f64();
        let radius = (-2.0 * u1.ln()).sqrt();
        let angle = std::f64::consts::TAU * u2;
        self.spare = Some(radius * angle.sin());
        radius * angle.cos()
    }

    /// The next `out.len()` values of [`next_normal`](Self::next_normal), as float32. The uniform
    /// draws are taken in order; turning each pair into two normal values (a logarithm, a square
    /// root, a sine and a cosine) is independent per pair and runs on all threads.
    pub fn fill_normal_f32(&mut self, out: &mut [f32]) {
        let out = match (self.spare.take(), out.split_first_mut()) {
            (Some(spare), Some((first, rest))) => {
                *first = spare as f32;
                rest
            }
            (spare, _) => {
                self.spare = spare;
                out
            }
        };
        let pairs: Vec<(f64, f64)> = (0..out.len().div_ceil(2))
            .map(|_| {
                let u1 = 1.0 - self.next_f64(); // (0, 1], so the logarithm is finite
                (u1, self.next_f64())
            })
            .collect();
        let box_muller = |(u1, u2): (f64, f64)| {
            let radius = (-2.0 * u1.ln()).sqrt();
            let angle = std::f64::consts::TAU * u2;
            (radius * angle.cos(), radius * angle.sin())
        };
        let whole = out.len() / 2;
        crate::par::rows_mut(&mut out[..2 * whole], 2, 16_384, |first, block| {
            for (slot, &pair) in block.chunks_exact_mut(2).zip(&pairs[first..]) {
                let (a, b) = box_muller(pair);
                slot[0] = a as f32;
                slot[1] = b as f32;
            }
        });
        if out.len() % 2 == 1 {
            let (a, b) = box_muller(pairs[whole]);
            out[2 * whole] = a as f32;
            self.spare = Some(b);
        }
    }

    pub fn normal_f32(&mut self, len: usize) -> Vec<f32> {
        let mut out = vec![0.0; len];
        self.fill_normal_f32(&mut out);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filling_gives_the_same_values_as_drawing_one_by_one() {
        // odd and even lengths, a spare carried between calls, and lengths past the threading cut
        let lengths = [0usize, 1, 2, 7, 100_000, 3, 65_537, 1];
        let (mut bulk, mut single) = (Rng::seeded(99), Rng::seeded(99));
        for len in lengths {
            let got = bulk.normal_f32(len);
            let want: Vec<f32> = (0..len).map(|_| single.next_normal() as f32).collect();
            assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "length {len}");
        }
        assert_eq!(bulk.next_u64(), single.next_u64());
    }

    #[test]
    fn splitmix64_matches_the_reference_sequence() {
        // first outputs of the reference splitmix64.c seeded with 0
        let mut s = 0u64;
        assert_eq!(splitmix64(&mut s), 0xE220_A839_7B1D_CDAF);
        assert_eq!(splitmix64(&mut s), 0x6E78_9E6A_A1B9_65F4);
    }

    #[test]
    fn xoshiro256pp_matches_the_reference_for_a_known_state() {
        // reference xoshiro256plusplus.c with s = {1, 2, 3, 4}: first output is rotl(1 + 4, 23) + 1
        let mut rng = Rng::from_state([1, 2, 3, 4]);
        assert_eq!(rng.next_u64(), 41_943_041);
        assert_eq!(rng.next_u64(), 58_720_359);
        assert_eq!(rng.next_u64(), 3_588_806_011_781_223);
    }

    #[test]
    fn the_same_seed_gives_the_same_stream_and_other_seeds_differ() {
        let a = Rng::seeded(7).normal_f32(1000);
        let b = Rng::seeded(7).normal_f32(1000);
        let c = Rng::seeded(8).normal_f32(1000);
        assert_eq!(a, b);
        assert_ne!(a, c);
    }

    #[test]
    fn uniform_values_stay_in_the_half_open_unit_interval() {
        let mut rng = Rng::seeded(1);
        for _ in 0..100_000 {
            let u = rng.next_f64();
            assert!((0.0..1.0).contains(&u));
        }
    }

    #[test]
    fn normal_moments_and_tails_match_the_standard_normal() {
        let n = 400_000;
        let x = Rng::seeded(2024).normal_f32(n);
        assert!(x.iter().all(|v| v.is_finite()));
        let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() / n as f64;
        let var = x.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum::<f64>() / n as f64;
        let kurt = x.iter().map(|&v| (f64::from(v) - mean).powi(4)).sum::<f64>() / n as f64 / (var * var);
        let beyond_2 = x.iter().filter(|v| v.abs() > 2.0).count() as f64 / n as f64;
        let beyond_3 = x.iter().filter(|v| v.abs() > 3.0).count() as f64 / n as f64;
        // standard errors at n = 400k: mean 0.0016, variance 0.0022, so these bounds are ~6 sigma
        assert!(mean.abs() < 0.01, "mean {mean}");
        assert!((var - 1.0).abs() < 0.015, "variance {var}");
        assert!((kurt - 3.0).abs() < 0.08, "kurtosis {kurt}");
        assert!((beyond_2 - 0.0455).abs() < 0.002, "P(|x|>2) = {beyond_2}");
        assert!((beyond_3 - 0.0027).abs() < 0.0005, "P(|x|>3) = {beyond_3}");
    }

    #[test]
    fn neighbouring_values_are_uncorrelated() {
        let n = 400_000;
        let x = Rng::seeded(99).normal_f32(n);
        for lag in [1usize, 2, 3] {
            let c = x.iter().zip(&x[lag..]).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum::<f64>() / (n - lag) as f64;
            assert!(c.abs() < 0.01, "lag {lag} correlation {c}");
        }
    }
}
