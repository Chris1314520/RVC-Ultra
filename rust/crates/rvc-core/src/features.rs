//! The synthesizer's content input, built in `Pipeline.vc` (`infer/vc/pipeline.py`)
//! from HuBERT's features: blend in the retrieved neighbours, repeat every frame
//! twice, and pull unvoiced frames back towards the raw features (`protect`).
//!
//! ```python
//! feats0 = feats.clone()                                         # protect < 0.5 with f0
//! feats = torch.from_numpy(npy) * index_rate + (1 - index_rate) * feats
//! feats = F.interpolate(feats.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)
//! feats0 = F.interpolate(feats0.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)
//! feats = feats * pitchff + feats0 * (1 - pitchff)               # protect_mix
//! feats = feats.to(feats0.dtype)
//! ```
//!
//! On a GPU running half precision the features are float16 tensors, so every
//! step rounds to float16 where torch does; [`Precision`] says which applies.

use crate::{fp16::round_to_f16, post};

/// The precision RVC's synthesizer runs at (`config.is_half`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    Half,
    Single,
}

impl Precision {
    /// Round a value the way storing it in a tensor of this precision does.
    pub fn round(self, x: f32) -> f32 {
        match self {
            Precision::Half => round_to_f16(x),
            Precision::Single => x,
        }
    }
}

/// `npy * index_rate + (1 - index_rate) * feats` with the retrieved mix `npy`
/// (float32 from the index, cast to the pipeline precision first). torch computes
/// each scalar product in float32 and rounds it to the tensor's dtype, then the sum.
pub fn blend_retrieved(feats: &[f32], retrieved: &[f32], index_rate: f64, precision: Precision) -> Option<Vec<f32>> {
    if feats.len() != retrieved.len() {
        return None;
    }
    let rate = index_rate as f32; // the Python float becomes the kernel's float32 operand
    let keep = (1.0 - index_rate) as f32;
    let r = |x: f32| precision.round(x);
    Some(feats.iter().zip(retrieved).map(|(&f, &m)| r(r(r(m) * rate) + r(f * keep))).collect())
}

/// Everything between HuBERT and the synthesizer for one chunk: optional index
/// blend, x2 frame repeat, optional `protect` mix. `feats` and `retrieved` are
/// `[frames][dim]`; `pitchf` is the chunk's continuous pitch already cut to the
/// synthesizer's length (`2 * frames` or fewer: RVC trims pitch, never features).
/// `protect` applies only with pitch and when below 0.5, as in RVC.
pub fn synth_phone(
    feats: &[f32],
    retrieved: Option<(&[f32], f64)>,
    pitchf: Option<&[f32]>,
    protect: f64,
    dim: usize,
    precision: Precision,
) -> Option<Vec<f32>> {
    if dim == 0 || feats.len() % dim != 0 {
        return None;
    }
    let mix = match retrieved {
        Some((mix, rate)) if rate != 0.0 => {
            if mix.len() != feats.len() {
                return None;
            }
            Some((mix, rate as f32, (1.0 - rate) as f32))
        }
        _ => None,
    };
    let frames_in = feats.len() / dim;
    // protect mixes over the synthesizer's length; frames past it are kept as they are
    let protected = pitchf.filter(|_| protect < 0.5).map(|p| &p[..p.len().min(2 * frames_in)]);
    let protect = protect as f32;
    let r = |x: f32| precision.round(x);
    // One pass, frame by frame (each output pair of rows from one feature row), without the
    // intermediate tensors: the same operations in the same order as `blend_retrieved`,
    // `upsample2x` and `protect_mix`, so the same values.
    let mut out = vec![0.0f32; 2 * feats.len()];
    crate::par::rows_mut(&mut out, 2 * dim, 64, |first, block| {
        let mut raw = vec![0.0f32; dim];
        let mut blended = vec![0.0f32; dim];
        for (f, rows) in (first..).zip(block.chunks_exact_mut(2 * dim)) {
            let src = &feats[f * dim..(f + 1) * dim];
            for (slot, &x) in raw.iter_mut().zip(src) {
                *slot = r(x);
            }
            match mix {
                Some((mix, rate, keep)) => {
                    for ((slot, &m), &x) in blended.iter_mut().zip(&mix[f * dim..(f + 1) * dim]).zip(&raw) {
                        *slot = r(r(r(m) * rate) + r(x * keep));
                    }
                }
                None => blended.copy_from_slice(&raw),
            }
            for (half, row) in rows.chunks_exact_mut(dim).enumerate() {
                let i = 2 * f + half;
                match protected.and_then(|p| p.get(i)) {
                    Some(&pf) => {
                        let weight = post::protect_weight(pf, protect);
                        let rest = 1.0 - weight;
                        for ((slot, &a), &b) in row.iter_mut().zip(&blended).zip(&raw) {
                            *slot = r(a * weight + b * rest);
                        }
                    }
                    None => row.copy_from_slice(&blended),
                }
            }
        }
    });
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::f16;

    /// The step-by-step version (the Python's tensors one after another), to check the one-pass one.
    fn multi_pass(feats: &[f32], retrieved: Option<(&[f32], f64)>, pitchf: Option<&[f32]>, protect: f64, dim: usize, precision: Precision) -> Vec<f32> {
        let raw: Vec<f32> = feats.iter().map(|&x| precision.round(x)).collect();
        let blended = match retrieved {
            Some((mix, rate)) if rate != 0.0 => blend_retrieved(&raw, mix, rate, precision).unwrap(),
            _ => raw.clone(),
        };
        let up = post::upsample2x(&blended, dim);
        let Some(pitchf) = pitchf.filter(|_| protect < 0.5) else { return up };
        let frames = pitchf.len().min(up.len() / dim);
        let up0 = post::upsample2x(&raw, dim);
        let mut out = post::protect_mix(&up[..frames * dim], &up0[..frames * dim], &pitchf[..frames], protect, dim).unwrap();
        for x in &mut out {
            *x = precision.round(*x);
        }
        out.extend_from_slice(&up[frames * dim..]);
        out
    }

    #[test]
    fn one_pass_matches_the_step_by_step_version() {
        let mut s = 12345u32;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s as f32 / u32::MAX as f32 - 0.5) * 8.0
        };
        let (dim, frames) = (24, 301);
        let feats: Vec<f32> = (0..dim * frames).map(|_| next()).collect();
        let mix: Vec<f32> = (0..dim * frames).map(|_| next()).collect();
        // voiced, unvoiced, between 0 and 1, and a pitch shorter than the upsampled features
        let pitch: Vec<f32> = (0..2 * frames - 5).map(|i| [180.0, 0.0, 0.5, 1.0][i % 4]).collect();
        for precision in [Precision::Half, Precision::Single] {
            for retrieved in [None, Some((&mix[..], 0.75)), Some((&mix[..], 0.0))] {
                for (pitchf, protect) in [(None, 0.33), (Some(&pitch[..]), 0.33), (Some(&pitch[..]), 0.5)] {
                    let got = synth_phone(&feats, retrieved, pitchf, protect, dim, precision).unwrap();
                    let want = multi_pass(&feats, retrieved, pitchf, protect, dim, precision);
                    assert!(got.len() == want.len() && got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()));
                }
            }
        }
    }

    #[test]
    fn without_index_or_protect_frames_are_only_repeated() {
        let feats = [1.0, 2.0, 3.0, 4.0];
        let out = synth_phone(&feats, None, None, 0.5, 2, Precision::Single).unwrap();
        assert_eq!(out, vec![1.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 4.0]);
    }

    #[test]
    fn protect_pulls_unvoiced_frames_back_to_raw_features() {
        let feats = [0.0, 0.0];
        let mix = [1.0, 1.0];
        // frames 0,1 come from feature frame 0 (voiced, then unvoiced), 2,3 from frame 1
        let pitchf = [200.0, 0.0, 200.0, 0.0];
        let out = synth_phone(&feats, Some((&mix, 1.0)), Some(&pitchf), 0.25, 1, Precision::Single).unwrap();
        assert_eq!(out, vec![1.0, 0.25, 1.0, 0.25]);
    }

    #[test]
    fn half_precision_rounds_the_blend() {
        let out = blend_retrieved(&[0.1], &[0.3], 0.75, Precision::Half).unwrap();
        let r = |x: f32| f16::from_f32(x).to_f32();
        assert_eq!(out[0], r(r(r(0.3) * 0.75) + r(0.1 * 0.25)));
    }
}
