//! Check rvc-rs stage by stage against recordings of RVC-Ultra.
//!
//! golden [--ort <onnxruntime.dll> --rmvpe <rmvpe.onnx> --hubert <hubert_v2.onnx>
//!         --hubert-v1 <hubert_v1.onnx> --voices <dir of .pth files> --templates <dir>
//!         --synth-only | --end-to-end --vocoder-window <frames, 0 = whole chunk>
//!         --steady-shapes --device cuda|dml|cpu] <recording dir>...
//!
//! `--steady-shapes` runs RMVPE, the acoustic model and the vocoder on the fixed shapes `rvc serve` uses
//! (`Synth::set_steady_shapes`, `Rmvpe::set_steady_frames`), to measure what that changes.
//!
//! A recording is a folder written by `tools/py/golden_dump.py`. Without --ort only
//! the stages that need no neural network are checked. `--voices` is a folder searched (with
//! the folders under it) for the voice file each recording was made with, loaded into its template
//! from `--templates` (`tools/py/export_template.py`); it enables the synthesis checks, and `--synth-only` runs
//! nothing else (the other stages take minutes on a long recording). `--end-to-end` runs only the
//! whole conversion from the input file (`e2e_checks`); it needs every model. Exit code 1 if any check fails.

use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use rvc_engine::{Device, Engine, engine};
use rvc_golden::{
    checks::{self, Models},
    e2e_checks,
    recording::Recording,
    synth_checks::Voices,
};

#[derive(Default)]
struct Args {
    ort: Option<PathBuf>,
    rmvpe: Option<PathBuf>,
    hubert: Option<PathBuf>,
    hubert_v1: Option<PathBuf>,
    voices: Option<PathBuf>,
    templates: Option<PathBuf>,
    synth_only: bool,
    end_to_end: bool,
    vocoder_window: Option<usize>,
    steady_shapes: bool,
    device: Option<String>,
    recordings: Vec<PathBuf>,
}

fn parse_args() -> Result<Args> {
    let mut args = Args::default();
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut value = || it.next().with_context(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--ort" => args.ort = Some(value()?.into()),
            "--rmvpe" => args.rmvpe = Some(value()?.into()),
            "--hubert" => args.hubert = Some(value()?.into()),
            "--hubert-v1" => args.hubert_v1 = Some(value()?.into()),
            "--synth-only" => args.synth_only = true,
            "--end-to-end" => args.end_to_end = true,
            "--vocoder-window" => args.vocoder_window = Some(value()?.parse()?),
            "--steady-shapes" => args.steady_shapes = true,
            "--voices" => args.voices = Some(value()?.into()),
            "--templates" => args.templates = Some(value()?.into()),
            "--device" => args.device = Some(value()?),
            flag if flag.starts_with("--") => bail!("unknown option {flag}"),
            _ => args.recordings.push(arg.into()),
        }
    }
    if args.recordings.is_empty() {
        bail!("give one or more recording folders");
    }
    Ok(args)
}

fn main() -> Result<()> {
    let args = parse_args()?;
    let (engine, mut models) = match &args.ort {
        Some(ort) => {
            let device = Device::parse(args.device.as_deref().unwrap_or("cuda"))?;
            let engine = Engine::new(ort, device, engine::conv_search("heuristic")?)?;
            let mut models = Models::load(&engine, args.rmvpe.as_deref(), args.hubert.as_deref(), args.hubert_v1.as_deref())?;
            if args.steady_shapes
                && let Some(rmvpe) = models.rmvpe.as_mut()
            {
                rmvpe.set_steady_frames(Some(rvc_engine::rmvpe::STEADY_FRAMES));
            }
            (Some(engine), Some(models))
        }
        None => (None, None),
    };
    let mut failed = 0;
    for dir in &args.recordings {
        let rec = Recording::open(dir)?;
        println!("== {}", dir.display());
        // One voice at a time: every ONNX Runtime session keeps its own GPU memory arena, and a
        // long chunk grows it to gigabytes; several voices at once overflow an 8 GB card and the
        // driver starts paging, which makes the timings meaningless.
        if let (Some(engine), Some(models), Some(voices)) = (&engine, models.as_mut(), &args.voices) {
            let templates = args.templates.as_deref().context("--voices needs --templates")?;
            let mut loaded = Voices::load(engine, voices, templates, std::slice::from_ref(dir))?;
            if let Some(window) = args.vocoder_window {
                loaded.set_vocoder_window(Some(window));
            }
            loaded.set_steady_shapes(args.steady_shapes);
            models.voices = Some(loaded);
        }
        let outcomes = if args.end_to_end {
            match models.as_mut() {
                Some(models) => e2e_checks::run(&rec, models).unwrap_or_else(|e| vec![checks::Outcome::new("end to end", false, format!("error: {e:#}"))]),
                None => vec![checks::Outcome::new("end to end", false, "needs --ort and the models")],
            }
        } else if args.synth_only {
            checks::run_synthesis(&rec, &mut models)
        } else {
            checks::run_all(&rec, &mut models)
        };
        if let Some(models) = models.as_mut() {
            models.voices = None;
        }
        for outcome in outcomes {
            failed += usize::from(!outcome.pass);
            println!("  {} {:<26} {}", if outcome.pass { "ok  " } else { "FAIL" }, outcome.stage, outcome.detail);
        }
    }
    if failed > 0 {
        eprintln!("{failed} check(s) failed");
        std::process::exit(1);
    }
    Ok(())
}
