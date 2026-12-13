//! Salience (360 pitch bins per 10 ms frame) to f0 in Hz, as `RMVPE.decode` in RVC:
//! a weighted average of the nine bins around each frame's peak, muted when the
//! peak is at or below the threshold.

pub const N_CLASSES: usize = 360;
pub const THRESHOLD: f64 = 0.03;

fn cents(bin: usize) -> f64 {
    20.0 * bin as f64 + 1997.3794084376191
}

pub fn f0_from_salience(salience: &[f32], threshold: f64) -> Vec<f64> {
    salience
        .chunks_exact(N_CLASSES)
        .map(|row| {
            // First index of the maximum, like NumPy's argmax.
            let peak = row.iter().enumerate().fold(0, |best, (i, &v)| if v > row[best] { i } else { best });
            // RVC pads each row with four zeros on both sides, so its maximum is never below zero.
            if (row[peak] as f64).max(0.0) <= threshold {
                return 0.0;
            }
            let (mut weighted, mut total) = (0.0f64, 0.0f64);
            for bin in peak.saturating_sub(4)..(peak + 5).min(N_CLASSES) {
                weighted += row[bin] as f64 * cents(bin);
                total += row[bin] as f64;
            }
            let f0 = 10.0 * 2f64.powf(weighted / total / 1200.0);
            if f0 == 10.0 { 0.0 } else { f0 }
        })
        .collect()
}
