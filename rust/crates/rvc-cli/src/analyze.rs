//! `rvc analyze`: the analysis half on its own, as a benchmark: pitch (RMVPE) and content
//! features (HuBERT) from 16 kHz audio. Rust does the audio, the mel spectrogram
//! and the pitch decoding; ONNX Runtime runs the two networks.
//!
//! rvc analyze --ort <onnxruntime.dll> [--pitch <rmvpe.onnx>] [--content <hubert.onnx>]
//!     [--device cuda|dml|cpu] [--conv-search heuristic|exhaustive|default]
//!     [--runs 5] [--out <dir>] <16 kHz wav>...
//!
//! Each file is analysed once (its first run, a new audio length) and then `--runs`
//! more times. Prints one JSON object with the timings. With --out, writes
//! `<stem>.f0` (little-endian f64 per 10 ms frame) and `<stem>.content`
//! (little-endian f32, 768 per 20 ms frame).

use rvc_core::audio;
use rvc_engine::{engine, hubert, rmvpe};

use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};
use std::time::Instant;

struct Args {
    ort: PathBuf,
    pitch: Option<PathBuf>,
    content: Option<PathBuf>,
    device: engine::Device,
    search: String,
    runs: usize,
    out: Option<PathBuf>,
    inputs: Vec<PathBuf>,
}

fn parse_args(args: impl Iterator<Item = String>) -> Result<Args> {
    let mut args = args;
    let (mut ort, mut pitch, mut content, mut out) = (None, None, None, None);
    let (mut device, mut search, mut runs) = (engine::Device::Cuda, String::from("heuristic"), 5);
    let mut inputs = Vec::new();
    while let Some(arg) = args.next() {
        let mut value = || args.next().with_context(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--ort" => ort = Some(PathBuf::from(value()?)),
            "--pitch" => pitch = Some(PathBuf::from(value()?)),
            "--content" => content = Some(PathBuf::from(value()?)),
            "--out" => out = Some(PathBuf::from(value()?)),
            "--device" => device = engine::Device::parse(&value()?)?,
            "--conv-search" => search = value()?,
            "--runs" => runs = value()?.parse()?,
            flag if flag.starts_with("--") => bail!("unknown option {flag}"),
            _ => inputs.push(PathBuf::from(arg)),
        }
    }
    if inputs.is_empty() {
        bail!("no input files");
    }
    if pitch.is_none() && content.is_none() {
        bail!("give --pitch, --content or both");
    }
    let ort = ort.context("--ort is required")?;
    Ok(Args { ort, pitch, content, device, search, runs, out, inputs })
}

fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

/// Runs `f` and returns its result with the time it took in ms.
fn timed<T>(f: impl FnOnce() -> Result<T>) -> Result<(T, f64)> {
    let start = Instant::now();
    let value = f()?;
    Ok((value, ms(start)))
}

fn json_list(values: &[f64]) -> String {
    let items: Vec<String> = values.iter().map(|v| format!("{v:.3}")).collect();
    format!("[{}]", items.join(","))
}

fn write_le<T: Copy, const N: usize>(dir: &Path, input: &Path, ext: &str, values: &[T], bytes: fn(T) -> [u8; N]) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let stem = input.file_stem().context("input has no file name")?;
    let data: Vec<u8> = values.iter().flat_map(|&v| bytes(v)).collect();
    std::fs::write(dir.join(stem).with_extension(ext), data)?;
    Ok(())
}

/// Timings of one part (pitch or content) on one file.
#[derive(Default)]
struct PartTimes {
    first: f64,
    runs: Vec<f64>,
    frames: usize,
}

impl PartTimes {
    fn json(&self, name: &str) -> String {
        format!("\"{name}\":{{\"frames\":{},\"first_ms\":{:.3},\"ms\":{}}}", self.frames, self.first, json_list(&self.runs))
    }
}

pub fn run(args: impl Iterator<Item = String>) -> Result<()> {
    let process = Instant::now();
    let args = parse_args(args)?;

    let (engine, init_ms) = timed(|| engine::Engine::new(&args.ort, args.device, engine::conv_search(&args.search)?))?;
    let (mut pitch, pitch_load) = timed(|| args.pitch.as_deref().map(|m| rmvpe::Rmvpe::load(&engine, m)).transpose())?;
    let (mut content, content_load) = timed(|| args.content.as_deref().map(|m| hubert::Hubert::load(&engine, m)).transpose())?;

    let mut files = Vec::new();
    let mut first_result_ms = None;
    for input in &args.inputs {
        let audio = audio::read_wav(input)?;
        let (mut p, mut c) = (PartTimes::default(), PartTimes::default());
        for run in 0..=args.runs {
            if let Some(model) = pitch.as_mut() {
                let (f0, t) = timed(|| model.extract(&audio))?;
                if run == 0 {
                    p.first = t;
                    p.frames = f0.len();
                    if let Some(dir) = &args.out {
                        write_le(dir, input, "f0", &f0, f64::to_le_bytes)?;
                    }
                } else {
                    p.runs.push(t);
                }
            }
            if let Some(model) = content.as_mut() {
                let (features, t) = timed(|| model.extract(&audio))?;
                if run == 0 {
                    c.first = t;
                    c.frames = features.frames;
                    if let Some(dir) = &args.out {
                        write_le(dir, input, "content", &features.data, f32::to_le_bytes)?;
                    }
                } else {
                    c.runs.push(t);
                }
            }
            first_result_ms.get_or_insert_with(|| ms(process));
        }
        let mut parts = vec![format!("\"seconds\":{:.3}", audio.len() as f64 / audio::SAMPLE_RATE as f64)];
        if pitch.is_some() {
            parts.push(p.json("pitch"));
        }
        if content.is_some() {
            parts.push(c.json("content"));
        }
        files.push(format!("\"{}\":{{{}}}", input.file_name().unwrap().to_string_lossy(), parts.join(",")));
    }
    println!(
        "{{\"device\":\"{:?}\",\"search\":\"{}\",\"init_ms\":{init_ms:.3},\"load_ms\":{{\"pitch\":{pitch_load:.3},\"content\":{content_load:.3}}},\"first_result_ms\":{:.3},\"files\":{{{}}}}}",
        args.device,
        args.search,
        first_result_ms.unwrap_or(0.0),
        files.join(",")
    );
    Ok(())
}
