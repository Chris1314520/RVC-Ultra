//! `rvc convert`: whole offline conversions, audio file in, WAV file out.
//!
//! rvc convert --ort <onnxruntime.dll> --voice <voice.pth> --hubert <hubert.onnx>
//!     [--templates <dir>] [--rmvpe <rmvpe.onnx>] [--f0-file <curve.csv>] [--index <voice.index>] [--key 0] [--index-rate 0.75]
//!     [--protect 0.33] [--rms-mix-rate 0.25] [--sid 0] [--format pcm24|pcm16] [--seed N]
//!     [--vocoder-window 1500] [--device cuda|dml|cpu] [--ffmpeg <ffmpeg.exe>] [--out <dir>]
//!     <input>...
//!
//! The voice is RVC's own `.pth` file, loaded into the template of its architecture from
//! `--templates` (default: a `templates` folder next to this program or in a folder above it, which
//! finds the repository's own from `target/release`; made by `tools/py/export_template.py`). The HuBERT must be the voice's version (v2: 768 values per
//! frame, v1: 256), and voices with pitch need RMVPE. The models are loaded once for all inputs.
//!
//! Each input is converted as RVC-Ultra's single conversion does it (`vc_single`, offline):
//! decoded and resampled to 16 kHz, scaled to peak 0.95 if louder, converted, then scaled down if
//! the result peaks above 0.99. `pcm24` (default) writes that float result as 24-bit PCM, as the
//! dubbing workbench does; `pcm16` is the WebUI's int16 path. The output is
//! `<out>/<input stem>.wav`, or `<input stem>_rvc.wav` next to the input without --out.
//!
//! The synthesis draws random noise; `--seed` makes a run repeatable (each file gets its own
//! stream from it), otherwise the seed is taken from the clock. One JSON line per file.
//! `--f0-file` applies the same sparse seconds,Hz edits from the start of each input.
//! Outside the edited range, automatic pitch and `--key` still apply as before.

use anyhow::{Context, Result, bail};
use rvc_audio::{Ffmpeg, LoadOptions, WavFormat, level, load_for_conversion, write_wav, write_wav_i16};
use rvc_core::{features::Precision, noise::Rng, post::PitchCurve};
use rvc_engine::{
    Device, Engine,
    convert::{Converter, Layout, NoiseSource, Retrieval, Settings},
    engine,
    hubert::Hubert,
    rmvpe::Rmvpe,
    synth::Synth,
};
use rvc_voice::Voice;
use std::{
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Clone, Copy)]
enum Format {
    Pcm16,
    Pcm24,
}

struct Args {
    ort: PathBuf,
    voice: PathBuf,
    templates: PathBuf,
    hubert: PathBuf,
    rmvpe: Option<PathBuf>,
    curve: Option<PitchCurve>,
    index: Option<PathBuf>,
    settings: Settings,
    format: Format,
    seed: Option<u64>,
    vocoder_window: Option<usize>,
    device: Device,
    ffmpeg: Option<PathBuf>,
    out: Option<PathBuf>,
    inputs: Vec<PathBuf>,
}

fn parse_args(mut args: impl Iterator<Item = String>) -> Result<Args> {
    let (mut ort, mut voice, mut hubert, mut rmvpe, mut index, mut out, mut ffmpeg) = (None, None, None, None, None, None, None);
    let mut templates = None;
    let mut curve = None;
    let mut settings = Settings::default();
    let (mut format, mut seed, mut vocoder_window, mut device) = (Format::Pcm24, None, None, Device::Cuda);
    let mut inputs = Vec::new();
    while let Some(arg) = args.next() {
        let mut value = || args.next().with_context(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--ort" => ort = Some(PathBuf::from(value()?)),
            "--voice" => voice = Some(PathBuf::from(value()?)),
            "--templates" => templates = Some(PathBuf::from(value()?)),
            "--hubert" => hubert = Some(PathBuf::from(value()?)),
            "--rmvpe" => rmvpe = Some(PathBuf::from(value()?)),
            "--f0-file" => {
                if curve.is_some() {
                    bail!("give --f0-file only once");
                }
                curve = Some(PitchCurve::read(Path::new(&value()?))?);
            }
            "--index" => index = Some(PathBuf::from(value()?)),
            "--out" => out = Some(PathBuf::from(value()?)),
            "--ffmpeg" => ffmpeg = Some(PathBuf::from(value()?)),
            "--key" => settings.key = value()?.parse().context("--key")?,
            "--index-rate" => settings.index_rate = value()?.parse().context("--index-rate")?,
            "--protect" => settings.protect = value()?.parse().context("--protect")?,
            "--rms-mix-rate" => settings.rms_mix_rate = value()?.parse().context("--rms-mix-rate")?,
            "--sid" => settings.sid = value()?.parse().context("--sid")?,
            "--seed" => seed = Some(value()?.parse().context("--seed")?),
            "--vocoder-window" => vocoder_window = Some(value()?.parse().context("--vocoder-window")?),
            "--device" => device = Device::parse(&value()?)?,
            "--format" => {
                format = match value()?.as_str() {
                    "pcm24" => Format::Pcm24,
                    "pcm16" => Format::Pcm16,
                    other => bail!("--format is pcm24 or pcm16, not {other}"),
                }
            }
            flag if flag.starts_with("--") => bail!("unknown option {flag}"),
            _ => inputs.push(PathBuf::from(arg)),
        }
    }
    if inputs.is_empty() {
        bail!("no input files");
    }
    for (name, value) in [("--index-rate", settings.index_rate), ("--rms-mix-rate", settings.rms_mix_rate)] {
        if !(0.0..=1.0).contains(&value) {
            bail!("{name} must be between 0 and 1");
        }
    }
    Ok(Args {
        ort: ort.context("--ort is required")?,
        voice: voice.context("--voice is required")?,
        templates: match templates {
            Some(dir) => dir,
            None => default_templates()?,
        },
        hubert: hubert.context("--hubert is required")?,
        rmvpe,
        curve,
        index,
        settings,
        format,
        seed,
        vocoder_window,
        device,
        ffmpeg,
        out,
        inputs,
    })
}

/// `templates` next to this program or in one of the folders above it.
pub fn default_templates() -> Result<PathBuf> {
    let exe = std::env::current_exe()?;
    exe.ancestors()
        .skip(1)
        .take(4)
        .map(|dir| dir.join("templates"))
        .find(|dir| dir.is_dir())
        .context("no templates folder next to this program or above it: give --templates")
}

pub fn run(args: impl Iterator<Item = String>) -> Result<()> {
    let args = parse_args(args)?;
    let load = Instant::now();
    let engine = Engine::new(&args.ort, args.device, engine::conv_search("heuristic")?)?;
    let voice = Voice::open(&args.voice, &args.templates)?;
    if args.curve.is_some() && !voice.architecture.f0 {
        bail!("this voice has no pitch guidance: omit --f0-file");
    }
    let mut synth = Synth::load(&engine, &voice).with_context(|| format!("loading voice {}", args.voice.display()))?;
    drop(voice);
    if let Some(window) = args.vocoder_window {
        synth.set_vocoder_window(Some(window));
    }
    let mut hubert = Hubert::load(&engine, &args.hubert)?;
    let mut rmvpe = match (&args.rmvpe, synth.info().f0) {
        (Some(path), true) => Some(Rmvpe::load(&engine, path)?),
        (None, true) => bail!("this voice converts pitch: give --rmvpe"),
        (_, false) => None,
    };
    let retrieval = args.index.as_deref().map(Retrieval::read).transpose()?;
    let load_ms = load.elapsed().as_secs_f64() * 1e3;

    let options = match &args.ffmpeg {
        Some(exe) => LoadOptions::ultra_gpu().with_ffmpeg(Ffmpeg::new(exe)),
        None => LoadOptions::ultra_gpu(),
    };
    let seed = args.seed.unwrap_or_else(clock_seed);
    let mut converter = Converter {
        rmvpe: rmvpe.as_mut(),
        hubert: &mut hubert,
        synth: &mut synth,
        retrieval: retrieval.as_ref(),
        layout: Layout::ULTRA_GPU,
        precision: Precision::Half,
        given_pitch: None,
        trace: None,
    };
    let mut failed = 0;
    for (i, input) in args.inputs.iter().enumerate() {
        match convert_one(&mut converter, &args, &options, input, seed.wrapping_add(i as u64)) {
            Ok(line) => println!("{line}"),
            Err(error) => {
                failed += 1;
                println!("{{\"input\":{},\"error\":{}}}", json_str(&input.to_string_lossy()), json_str(&format!("{error:#}")));
            }
        }
    }
    eprintln!("models loaded in {load_ms:.0} ms; {} converted, {failed} failed", args.inputs.len() - failed);
    if failed > 0 {
        std::process::exit(1);
    }
    Ok(())
}

fn convert_one(converter: &mut Converter, args: &Args, options: &LoadOptions, input: &Path, seed: u64) -> Result<String> {
    let start = Instant::now();
    let loaded = load_for_conversion(input, options).with_context(|| format!("reading {}", input.display()))?;
    let decode_ms = start.elapsed().as_secs_f64() * 1e3;
    let converted = converter.convert_with_curve(
        &loaded.audio, &args.settings, &mut NoiseSource::Seeded(Rng::seeded(seed)), args.curve.as_ref(),
    )?;
    let output = output_path(input, args.out.as_deref())?;
    match args.format {
        Format::Pcm16 => write_wav_i16(&output, converted.sample_rate, 1, WavFormat::Pcm16, &level::output_int16(&converted.audio))?,
        Format::Pcm24 => write_wav(&output, converted.sample_rate, 1, WavFormat::Pcm24, &level::output_float_for_pcm24(&converted.audio)?)?,
    }
    let t = converted.timing;
    let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
    Ok(format!(
        "{{\"input\":{},\"output\":{},\"seconds\":{:.3},\"seed\":{seed},\"chunks\":{},\"ms\":{{\"total\":{:.1},\"decode\":{decode_ms:.1},\"pitch\":{:.1},\"p_mel\":{:.1},\"p_net\":{:.1},\"p_cpu\":{:.1},\"p_dec\":{:.1},\"content\":{:.1},\"index\":{:.1},\"synthesis\":{:.1},\"acoustic\":{:.1},\"vocoder\":{:.1},\"blend\":{:.1},\"noise\":{:.1},\"source\":{:.1},\"src_wait\":{:.1},\"filter\":{:.1},\"loudness\":{:.1},\"write\":{:.1}}}}}",
        json_str(&input.to_string_lossy()),
        json_str(&output.to_string_lossy()),
        loaded.audio.len() as f64 / 16000.0,
        converted.chunks,
        start.elapsed().as_secs_f64() * 1e3,
        ms(t.pitch),
        ms(t.pitch_parts.mel),
        ms(t.pitch_parts.network),
        ms(t.pitch_parts.cpu),
        ms(t.pitch_parts.decode),
        ms(t.content),
        ms(t.retrieval),
        ms(t.synthesis),
        ms(t.acoustic),
        ms(t.vocoder),
        ms(t.blend),
        ms(t.noise),
        ms(t.source),
        ms(t.source_wait),
        ms(t.filter),
        ms(t.loudness),
        start.elapsed().as_secs_f64() * 1e3 - decode_ms - ms(t.total),
    ))
}

/// `<out>/<stem>.wav`, or `<stem>_rvc.wav` next to the input (never the input itself).
fn output_path(input: &Path, out: Option<&Path>) -> Result<PathBuf> {
    let stem = input.file_stem().context("input has no file name")?.to_string_lossy();
    let path = match out {
        Some(dir) => {
            std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
            dir.join(format!("{stem}.wav"))
        }
        None => input.with_file_name(format!("{stem}_rvc.wav")),
    };
    if path == input {
        bail!("the output would overwrite the input {}", input.display());
    }
    Ok(path)
}

fn clock_seed() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64)
}

fn json_str(s: &str) -> String {
    serde_json::Value::String(s.to_string()).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f0_file_is_opt_in_and_shared_by_all_inputs() {
        let base = ["--ort", "ort.dll", "--voice", "v.pth", "--templates", ".", "--hubert", "h.onnx",
                    "--rmvpe", "r.onnx", "--key", "12", "a.wav", "b.wav"];
        let parse = |extra: &[&str]| parse_args(base.iter().chain(extra).map(|v| v.to_string()));
        let plain = parse(&[]).unwrap();
        assert!(plain.curve.is_none());
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/音高 曲线.csv");
        let edited = parse(&["--f0-file", path]).unwrap();
        assert_eq!(edited.inputs, plain.inputs);
        assert_eq!(edited.settings.key, 12.);
        let curve = edited.curve.unwrap();
        assert_eq!(curve.process(&[80.; 5], 12., 5, 1).unwrap().continuous, [160., 200., 250., 300., 160.]);
        assert_eq!(curve.process(&[90.; 4], 12., 4, 1).unwrap().continuous, [180., 200., 250., 180.]);
        assert!(parse(&["--f0-file"]).is_err());
        assert!(parse(&["--f0-file", path, "--f0-file", path]).is_err());
        assert!(parse(&["--f0-file", "no.wav"]).is_err());
        assert!(parse(&["--f0-file", "not-a-real-curve.csv"]).is_err());
    }
}
