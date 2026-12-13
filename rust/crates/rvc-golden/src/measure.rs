//! How far an rvc-rs result is from RVC-Ultra's, as a few plain numbers.

use std::fmt;

/// Element-wise distance between two equally long float arrays.
#[derive(Clone, Copy, Debug)]
pub struct Diff {
    pub len: usize,
    pub max_abs: f64,
    /// Largest `|a - b|` relative to the reference's peak magnitude.
    pub max_rel_peak: f64,
    /// Root-mean-square of the difference relative to the reference's RMS.
    pub rel_rms: f64,
}

pub fn diff(ours: &[f64], reference: &[f64]) -> Option<Diff> {
    if ours.len() != reference.len() {
        return None;
    }
    let (mut max_abs, mut peak, mut err, mut energy) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (&a, &b) in ours.iter().zip(reference) {
        let d = (a - b).abs();
        max_abs = max_abs.max(d);
        peak = peak.max(b.abs());
        err += d * d;
        energy += b * b;
    }
    Some(Diff {
        len: ours.len(),
        max_abs,
        max_rel_peak: if peak > 0.0 { max_abs / peak } else { max_abs },
        rel_rms: if energy > 0.0 { (err / energy).sqrt() } else { err.sqrt() },
    })
}

impl fmt::Display for Diff {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "n={} max|d|={:.3e} max|d|/peak={:.3e} rms(d)/rms={:.3e}", self.len, self.max_abs, self.max_rel_peak, self.rel_rms)
    }
}

/// Cosine similarity of matching rows (`dim` values each): (min, mean).
pub fn row_cosine(ours: &[f32], reference: &[f32], dim: usize) -> Option<(f64, f64)> {
    if ours.len() != reference.len() || dim == 0 || ours.len() % dim != 0 || ours.is_empty() {
        return None;
    }
    let (mut min, mut sum, mut rows) = (f64::INFINITY, 0.0, 0usize);
    for (a, b) in ours.chunks_exact(dim).zip(reference.chunks_exact(dim)) {
        let dot: f64 = a.iter().zip(b).map(|(&x, &y)| f64::from(x) * f64::from(y)).sum();
        let na: f64 = a.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt();
        let nb: f64 = b.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt();
        let cos = if na > 0.0 && nb > 0.0 { dot / (na * nb) } else if na == nb { 1.0 } else { 0.0 };
        min = min.min(cos);
        sum += cos;
        rows += 1;
    }
    Some((min, sum / rows as f64))
}

/// Pitch agreement in cents over frames both sides call voiced, plus voicing flips.
#[derive(Clone, Debug)]
pub struct PitchDiff {
    pub frames: usize,
    pub voicing_flips: usize,
    pub median_cents: f64,
    pub max_cents: f64,
    pub over_10_cents: usize,
    /// Frames that flipped voicing or differ by more than 10 cents (the first few).
    pub off_frames: Vec<usize>,
}

pub fn pitch_diff(ours: &[f64], reference: &[f64]) -> Option<PitchDiff> {
    if ours.len() != reference.len() {
        return None;
    }
    let mut cents = Vec::new();
    let mut flips = 0;
    let mut off_frames = Vec::new();
    for (frame, (&a, &b)) in ours.iter().zip(reference).enumerate() {
        let off = match (a > 0.0, b > 0.0) {
            (true, true) => {
                let c = (1200.0 * (a / b).log2()).abs();
                cents.push(c);
                c > 10.0
            }
            (false, false) => false,
            _ => {
                flips += 1;
                true
            }
        };
        if off && off_frames.len() < 8 {
            off_frames.push(frame);
        }
    }
    cents.sort_by(f64::total_cmp);
    let median = if cents.is_empty() { 0.0 } else { cents[cents.len() / 2] };
    Some(PitchDiff {
        frames: ours.len(),
        voicing_flips: flips,
        median_cents: median,
        max_cents: cents.last().copied().unwrap_or(0.0),
        over_10_cents: cents.iter().filter(|&&c| c > 10.0).count(),
        off_frames,
    })
}

impl fmt::Display for PitchDiff {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "frames={} voicing flips={} median={:.4}c max={:.2}c >10c={}",
            self.frames, self.voicing_flips, self.median_cents, self.max_cents, self.over_10_cents
        )?;
        if self.off_frames.is_empty() { Ok(()) } else { write!(f, " off at {:?}", self.off_frames) }
    }
}

/// Count of positions where two integer arrays differ (None if lengths differ).
pub fn mismatches<T: PartialEq>(ours: &[T], reference: &[T]) -> Option<usize> {
    (ours.len() == reference.len()).then(|| ours.iter().zip(reference).filter(|(a, b)| a != b).count())
}
