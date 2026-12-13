//! float16 rounding without leaving float32: the load path and the synthesizer input only need "what value does this
//! float32 become when stored as float16", and `half`'s software conversion is the slowest step
//! of the compat path.

use half::f16;

/// Round `x` to the nearest float16 (ties to even) and return it widened to float32.
/// Bit-identical to `f16::from_f32(x).to_f32()` for every input; verified exhaustively around
/// every rounding boundary in the tests.
#[inline]
pub fn round_to_f16(x: f32) -> f32 {
    let bits = x.to_bits();
    let magnitude = bits & 0x7FFF_FFFF;
    // Normal float16 range [2^-14, 65520): rounding is an add and a mask on the float32 bits.
    // 65520 (0x477FF000) is the first value that rounds to infinity; below 2^-14 float16 is
    // subnormal, NaN/inf and the overflow band take the generic path.
    if (0x3880_0000..0x477F_F000).contains(&magnitude) {
        let keep_even = (bits >> 13) & 1;
        f32::from_bits(bits.wrapping_add(0x0FFF + keep_even) & !0x1FFF)
    } else {
        f16::from_f32(x).to_f32()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn same(x: f32) {
        let (fast, slow) = (round_to_f16(x), f16::from_f32(x).to_f32());
        assert!(
            fast.to_bits() == slow.to_bits() || (fast.is_nan() && slow.is_nan()),
            "{x:e} ({:#x}): {fast:e} vs {slow:e}",
            x.to_bits()
        );
    }

    /// Every float16 value, its neighbours' midpoints and one float32 step either side of each
    /// midpoint: the places where rounding can go wrong.
    #[test]
    fn matches_half_at_every_rounding_boundary() {
        for h in 0..=u16::MAX {
            let v = f16::from_bits(h);
            if v.is_nan() {
                continue;
            }
            let x = v.to_f32();
            let next = f16::from_bits(h.wrapping_add(1)).to_f32();
            same(x);
            if next.is_finite() && x.is_finite() {
                let mid = (f64::from(x) + f64::from(next)) / 2.0;
                let mid = mid as f32;
                for step in [-2_i32, -1, 0, 1, 2] {
                    same(f32::from_bits((mid.to_bits() as i32 + step) as u32));
                }
            }
        }
    }

    #[test]
    fn matches_half_on_pseudo_random_bit_patterns() {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        for _ in 0..4_000_000 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            same(f32::from_bits((state >> 16) as u32));
        }
        for x in [0.0, -0.0, 1.0, 65504.0, 65519.99, 65520.0, 1e-8, 6.1e-5, f32::INFINITY, f32::NEG_INFINITY, f32::NAN]
        {
            same(x);
        }
    }
}
