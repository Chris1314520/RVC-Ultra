//! How close several conversions of the same input are: log-mel distance and pitch track, each
//! file against the first. For realtime output, whose blocks were made with limited context and
//! land a few milliseconds early or late, so every file is first shifted (within ±25 ms) to where it
//! lines up best with the first.
//!
//! live_compare <onnxruntime.dll> <rmvpe.onnx> <reference.wav> <other.wav>...
//!
//! Log-mel: `log_mel_l1` (the measure `golden_dump.py` uses for Ultra's run-to-run distance), at the
//! lowest sample rate among the files. Pitch: RMVPE on every file at 16 kHz, compared over frames
//! both call voiced.

use anyhow::{Context, Result, ensure};
use rvc_audio::{LoadOptions, Precision, load_mono};
use rvc_engine::{Device, Engine, engine, rmvpe::Rmvpe};
use rvc_golden::{logmel::log_mel_l1, measure::pitch_diff};
use std::path::{Path, PathBuf};

/// Shifts tried when lining a file up with the reference.
const MAX_SHIFT_MS: i64 = 25;
/// Seconds of audio the shift is chosen on.
const PROBE_SECONDS: usize = 12;

fn rate_of(path: &Path) -> Result<u32> {
    Ok(hound::WavReader::open(path).with_context(|| format!("opening {}", path.display()))?.spec().sample_rate)
}

/// `x` delayed by `shift` samples (negative: advanced), same length.
fn shifted(x: &[f32], shift: i64) -> Vec<f32> {
    let n = x.len() as i64;
    (0..n).map(|i| i - shift).map(|j| if (0..n).contains(&j) { x[j as usize] } else { 0.0 }).collect()
}

/// The shift (in samples) that brings `other` closest to `reference`, judged on a stretch from
/// the middle of the file.
fn best_shift(reference: &[f32], other: &[f32], rate: u32) -> i64 {
    let n = reference.len().min(other.len());
    let probe = (PROBE_SECONDS * rate as usize).min(n);
    let from = (n - probe) / 2;
    let step = i64::from(rate / 1000);
    let reference = &reference[from..from + probe];
    (-MAX_SHIFT_MS..=MAX_SHIFT_MS)
        .map(|ms| ms * step)
        .map(|shift| {
            let moved = shifted(&other[..n], shift);
            (shift, log_mel_l1(reference, &moved[from..from + probe], rate))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map_or(0, |best| best.0)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    ensure!(args.len() >= 4, "live_compare <onnxruntime.dll> <rmvpe.onnx> <reference.wav> <other.wav>...");
    let engine = Engine::new(Path::new(&args[0]), Device::Cuda, engine::conv_search("heuristic")?)?;
    let mut rmvpe = Rmvpe::load(&engine, Path::new(&args[1]))?;
    let files: Vec<PathBuf> = args[2..].iter().map(PathBuf::from).collect();
    let rate = files.iter().map(|f| rate_of(f)).collect::<Result<Vec<_>>>()?.into_iter().min().context("no files")?;
    let load = |path: &Path, rate: u32| -> Result<Vec<f32>> {
        Ok(load_mono(path, rate, &LoadOptions::new(Precision::F32)).with_context(|| format!("reading {}", path.display()))?.audio)
    };

    let reference = load(&files[0], rate)?;
    let reference_16k = load(&files[0], 16000)?;
    let reference_pitch = rmvpe.extract(&reference_16k)?;
    println!("reference {} ({:.1} s, compared at {rate} Hz)", files[0].display(), reference.len() as f64 / f64::from(rate));
    for file in &files[1..] {
        let other = load(file, rate)?;
        let shift = best_shift(&reference, &other, rate);
        let n = reference.len().min(other.len());
        let moved = shifted(&other[..n], shift);
        let distance = log_mel_l1(&reference[..n], &moved, rate);
        // the same shift at 16 kHz for the pitch track
        let other_16k = load(file, 16000)?;
        let shift_16k = shift * 16000 / i64::from(rate);
        let m = reference_16k.len().min(other_16k.len());
        let pitch = rmvpe.extract(&shifted(&other_16k[..m], shift_16k))?;
        let k = reference_pitch.len().min(pitch.len());
        let diff = pitch_diff(&pitch[..k], &reference_pitch[..k]).context("pitch tracks differ in length")?;
        println!(
            "{}\n  shift {:+.1} ms  log-mel L1 {distance:.4}  pitch: {diff}",
            file.display(),
            shift as f64 * 1e3 / f64::from(rate)
        );
    }
    Ok(())
}
