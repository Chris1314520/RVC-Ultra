//! Dubbing workbench F0 edits: sparse, absolute Hz at seconds from the start of the
//! original take. Unlike a raw RMVPE trace, these apply *after* interpolation and shift.
use super::{Pitch, quantize, shifted_f0};
use anyhow::{Context, Result, ensure};
use std::{path::Path, str::FromStr};

#[derive(Clone, Debug)]
pub struct PitchCurve(Vec<(f64, f64)>);

impl FromStr for PitchCurve {
    type Err = anyhow::Error;

    fn from_str(text: &str) -> Result<Self> {
        let mut points = Vec::new();
        for (line, text) in text.trim_start_matches('\u{feff}').lines().enumerate() {
            let line = line + 1;
            let data = text.split('#').next().unwrap_or_default().trim();
            if data.is_empty() {
                continue;
            }
            let (time, hz) = data
                .split_once(',')
                .with_context(|| format!("line {line}: expected seconds,Hz"))?;
            let time: f64 = time
                .trim()
                .parse()
                .with_context(|| format!("line {line}: invalid seconds"))?;
            let hz: f64 = hz.trim().parse().with_context(|| format!("line {line}: invalid Hz"))?;
            ensure!(
                time.is_finite() && time >= 0.0 && (0.0..=f32::MAX as f64).contains(&hz),
                "line {line}: seconds and Hz must be finite and non-negative; Hz must fit in float32"
            );
            if let Some(&(previous, _)) = points.last() {
                ensure!(time > previous, "line {line}: times must be strictly increasing");
            }
            points.push((time, hz));
        }
        ensure!(!points.is_empty(), "empty F0 curve: expected seconds,Hz");
        Ok(Self(points))
    }
}

impl PitchCurve {
    pub fn read(path: &Path) -> Result<Self> {
        let ext = path.extension().and_then(|s| s.to_str()).unwrap_or_default();
        ensure!(
            ext.eq_ignore_ascii_case("txt") || ext.eq_ignore_ascii_case("csv"),
            "F0 curve must be .txt or .csv"
        );
        let text =
            std::fs::read_to_string(path).with_context(|| format!("reading UTF-8 F0 curve {}", path.display()))?;
        text.parse()
            .with_context(|| format!("invalid F0 curve {}", path.display()))
    }

    /// Apply to RMVPE output. The full raw array can include an extra analysis frame;
    /// only the interior of the padded audio (0..frames) is editable.
    pub fn process(&self, raw: &[f64], key: f64, frames: usize, pad: usize) -> Result<Pitch> {
        self.overlay(&mut shifted_f0(raw, key), frames, pad)
    }

    /// Same entry point as the workbench's pitch_with_overrides: input already shifted.
    pub fn overlay(&self, shifted: &mut [f64], frames: usize, pad: usize) -> Result<Pitch> {
        ensure!(
            frames <= shifted.len() && pad <= frames / 2,
            "invalid frame count or padding for F0 curve"
        );
        let active = &mut shifted[pad..frames - pad];
        // RVC's 16 kHz / 160 samples. Only a singleton rounds to the nearest (ties even).
        const FPS: f64 = 100.0;
        let points = &self.0;
        if let &[(time, hz)] = points.as_slice() {
            if let Some(value) = active.get_mut((time * FPS).round_ties_even() as usize) {
                *value = hz;
            }
        } else {
            let first = (points[0].0 * FPS - 1e-8).ceil() as usize;
            let last = (points[points.len() - 1].0 * FPS + 1e-8).floor() as usize;
            let end = active.len().min(last.saturating_add(1));
            let mut left = 0;
            for (i, value) in active[..end].iter_mut().enumerate().skip(first) {
                let t = i as f64 / FPS;
                while left + 1 < points.len() && points[left + 1].0 <= t {
                    left += 1;
                }
                let (x, y) = points[left];
                *value = if t <= x || left + 1 == points.len() {
                    y
                } else {
                    let (x1, y1) = points[left + 1];
                    let hz = (y1 - y) / (x1 - x) * (t - x) + y;
                    ensure!(hz.is_finite(), "non-finite interpolated F0 at frame {i}");
                    hz
                };
            }
        }
        // The desktop adapter re-quantizes with log1p before the cast to float32.
        Ok(Pitch {
            coarse: quantize(shifted, |hz| 1127.0 * (hz / 700.0).ln_1p()),
            continuous: shifted.iter().map(|&v| v as f32).collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curve_is_absolute_and_zero_stays_unvoiced() {
        let curve: PitchCurve = "0.01, 0\n0.03,220".parse().unwrap();
        let raw = [50., 100., 0., 0., 190., 80., 90., 91.];
        let pitch = curve.process(&raw, 12., 7, 1).unwrap();
        assert_eq!(pitch.continuous, [100., 200., 0., 110., 220., 160., 180., 182.]);
        assert_eq!(
            pitch.coarse,
            super::super::coarse_from_f0(&[100., 200., 0., 110., 220., 160., 180., 182.])
        );
    }

    #[test]
    fn curve_crosses_knot_and_stops_before_padding() {
        let curve: PitchCurve = "\u{feff}# Hz\r\n0,100\r\n0.02,200\r\n0.04,0 # end".parse().unwrap();
        let mut hz = [50.; 10];
        curve.overlay(&mut hz, 9, 2).unwrap();
        assert_eq!(hz, [50., 50., 100., 150., 200., 100.00000000000001, 0., 50., 50., 50.]);
    }

    #[test]
    fn empty_interior_and_out_of_range_times_do_not_touch_padding() {
        let mut hz = [1., 2., 3., 4., 5.];
        for text in ["0,75", "0,75\n1,85", "1e300,50", "1e100,50\n1e200,55"] {
            let curve: PitchCurve = text.parse().unwrap();
            curve.overlay(&mut hz, 4, 2).unwrap();
            assert_eq!(hz, [1., 2., 3., 4., 5.]);
        }
        let curve: PitchCurve = "1e100,50\n1e200,55".parse().unwrap();
        curve.overlay(&mut hz, 4, 1).unwrap();
        assert_eq!(hz, [1., 2., 3., 4., 5.]);
        assert!(curve.overlay(&mut hz, 6, 0).is_err());
        assert!(curve.overlay(&mut hz, 4, usize::MAX).is_err());
    }

    #[test]
    fn rejects_malformed_curves() {
        for text in [
            "",
            "\n#no data\n",
            "1",
            "0,",
            ",80",
            "0,1,2",
            "0,foo",
            "a,90",
            "0,150\n0,140",
            "1,170\n0,80",
            "-1,3",
            "inf,4",
            "1,NaN",
            "1,-1",
            "1,1e100",
        ] {
            assert!(text.parse::<PitchCurve>().is_err(), "accepted {text:?}");
        }
    }
}
