//! Checks for the synthesis half (`rvc_engine::synth`), one stage at a time, each fed what
//! RVC-Ultra's stage saw (the recording's arrays) so that a difference never carries over:
//!
//! | stage       | input from the recording                         | compared with                  |
//! |-------------|--------------------------------------------------|--------------------------------|
//! | acoustic    | `synth.phone/pitch/sid`, `noise.0`               | `vocoder.input` (= z * x_mask) |
//! | sine        | `vocoder.f0`, `noise.1`                          | `vocoder.source.sine`          |
//! | vocoder     | `vocoder.input`, `vocoder.source.sine`           | `vocoder.output`               |
//! | chain       | `synth.phone/pitch/pitchf/sid`, `noise.0/1`      | `synth.output`                 |
//!
//! # Tolerances
//!
//! The recordings are FP16 on CUDA, with Ultra's channels-last vocoder convolutions; the rvc-rs
//! graphs are FP16 under ONNX Runtime with other kernels and a different order of accumulation,
//! so values are not bit-equal and cannot be. Every number below is a relative RMS error
//! (`rms(ours - Ultra) / rms(Ultra)`) unless it says otherwise.
//!
//! What a half-precision network does to itself sets the scale: an FP16 value carries 11 bits, a
//! relative rounding error of 2.4e-4 per operation (4.9e-4 between neighbouring values), and an
//! activation has gone through dozens of them. `tools/py/synth_floor.py` measures that floor on
//! these same recordings by re-running Ultra's own PyTorch modules, with the recorded noise, on the
//! same GPU, against the recording (2026-12-12, RTX 5060 Laptop, torch 2.7.1+cu128):
//!
//! | stage                 | floor (PyTorch vs its recording) | rvc-rs vs recording | tolerance |
//! |-----------------------|----------------------------------|---------------------|-----------|
//! | acoustic z            | 6.6e-4 .. 1.1e-3                 | 6.4e-4 .. 1.1e-3    | 3e-3      |
//! | sine (after l_linear) | (the recording is FP16)          | 3.6e-4 .. 9.2e-4    | 2e-3      |
//! | vocoder, recorded z   | 5.1e-4 .. 6.7e-4 (pitch), 0 (none)| 7.5e-4 .. 1.4e-3   | 3e-3      |
//! | chain, voice w/ pitch | 9.9e-4 .. 2.0e-3                 | 1.6e-3 .. 2.3e-3    | 6e-3      |
//! | chain, no pitch       | 1.9e-2                           | 1.8e-2              | 4e-2      |
//!
//! Each tolerance is about three times the worst value seen, so it holds across recordings but
//! stays far below what a wrong operation would produce (a wrong relative-attention window or a
//! missing flow layer moves z by tens of percent). The chain of a voice without pitch has a far
//! higher floor because its generator has no sine source to anchor the phase: a 1e-3 change in z
//! changes the waveform by 2e-2, in PyTorch against itself as much as here. And all of it is orders
//! of magnitude below the run-to-run difference of Ultra itself (another noise draw gives log-mel L1
//! 0.33 to 0.50 and sample differences near 1.0, `run_to_run` in each manifest); the log-mel L1 of
//! every stage here is at most 0.011.

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    time::Duration,
};

use anyhow::{Context, Result};
use half::f16;
use rvc_core::{
    noise::Rng,
    sine::{SineGen, center_plan},
};
use rvc_engine::{
    Engine,
    synth::{Acoustic, Conditioning, Noise, Synth, Timing},
    voice::VoiceInfo,
};
use rvc_voice::Voice;

use crate::{
    checks::{Outcome, rel_diff},
    logmel::log_mel_l1,
    recording::Recording,
};

/// Acoustic model: z = flow(enc_p(...)) in FP16, ORT against PyTorch.
const ACOUSTIC_REL_RMS: f64 = 3e-3;
/// Sine source after `l_linear` + tanh, compared in FP16 (the recording is rounded to FP16).
const SINE_REL_RMS: f64 = 2e-3;
/// Vocoder in isolation, given the recorded z.
const VOCODER_REL_RMS: f64 = 3e-3;
/// Log-mel L1 (natural log, 80 bands) of the vocoder's and the chain's audio, against Ultra's
/// own run-to-run distance with other noise (0.33 or more).
const AUDIO_LOG_MEL_L1: f64 = 0.03;
/// Centre-only vocoding against full vocoding, both ours.
const CENTER_VS_FULL_REL_RMS: f64 = 2e-3;

/// The whole chain: a generator without a sine source amplifies the 1e-3 of z by 20 (see above).
fn chain_tolerance(info: &VoiceInfo) -> f64 {
    if info.f0 { 6e-3 } else { 4e-2 }
}

/// The voices of the recordings, loaded once and reused across recordings.
pub struct Voices {
    synths: HashMap<String, Synth>,
}

impl Voices {
    /// Loads, from `dir` or any folder under it, the `.pth` file each of `recordings` was made with
    /// (found by its file name), into its template from `templates`.
    pub fn load(engine: &Engine, dir: &Path, templates: &Path, recordings: &[PathBuf]) -> Result<Self> {
        let mut synths = HashMap::new();
        for path in recordings {
            let rec = Recording::open(path)?;
            let Some(stem) = voice_stem(&rec) else { continue };
            if synths.contains_key(&stem) {
                continue;
            }
            if let Some(pth) = find_file(dir, &format!("{stem}.pth")) {
                let voice = Voice::open(&pth, templates)?;
                let synth = Synth::load(engine, &voice).with_context(|| format!("loading voice {stem}"))?;
                synths.insert(stem, synth);
            }
        }
        Ok(Self { synths })
    }

    /// See `Synth::set_vocoder_window`.
    pub fn set_vocoder_window(&mut self, frames: Option<usize>) {
        self.synths.values_mut().for_each(|s| s.set_vocoder_window(frames));
    }

    /// See `Synth::set_steady_shapes`.
    pub fn set_steady_shapes(&mut self, on: bool) {
        self.synths.values_mut().for_each(|s| s.set_steady_shapes(on));
    }

    /// The voice `rec` was made with, if it was loaded.
    pub fn for_recording(&mut self, rec: &Recording) -> Option<&mut Synth> {
        self.synths.get_mut(&voice_stem(rec)?)
    }
}

/// `name` in `dir` or the folders under it.
fn find_file(dir: &Path, name: &str) -> Option<PathBuf> {
    let mut entries: Vec<_> = std::fs::read_dir(dir).ok()?.filter_map(|e| e.ok().map(|e| e.path())).collect();
    entries.sort();
    entries.iter().find(|p| p.is_file() && p.file_name().is_some_and(|n| n == name)).cloned().or_else(|| {
        entries.iter().filter(|p| p.is_dir()).find_map(|p| find_file(p, name))
    })
}

/// The model file's stem (`youzhanv2-xi` for `...\youzhanv2-xi.pth`; the recording was made on Windows).
fn voice_stem(rec: &Recording) -> Option<String> {
    let model = rec.str("/paths/model").ok()?;
    let name = model.rsplit(['\\', '/']).next()?;
    Some(name.rsplit_once('.').map_or(name, |(stem, _)| stem).to_string())
}

/// Whether `vocoder.output` and `synth.output` come out of Ultra with the margins already removed.
fn recorded_is_trimmed(info: &VoiceInfo) -> bool {
    info.f0 && info.center_halo.is_some()
}

/// Every synthesis check that applies to this recording.
pub fn run(rec: &Recording, voices: &mut Voices) -> Result<Vec<Outcome>> {
    let stem = voice_stem(rec).context("manifest has no model path")?;
    let Some(synth) = voices.synths.get_mut(&stem) else {
        return Ok(vec![Outcome::new("synth", true, format!("skipped: no exported voice {stem:?}"))]);
    };
    let pad = rec.usize("/pipeline/t_pad_tgt")?;
    let sr = synth.info().tgt_sr;
    let mut rows = Vec::new();
    for c in 0..rec.chunks() {
        let chunk = Chunk::read(rec, c, synth.info())?;
        rows.push(acoustic(&chunk, synth, c)?);
        if synth.info().f0 {
            rows.push(sine(&chunk, synth, c)?);
        }
        rows.extend(vocoder(&chunk, synth, pad, sr, c)?);
        rows.extend(chain(&chunk, synth, pad, sr, c)?);
        rows.extend(own_noise(rec, &chunk, synth, pad, sr, c)?);
        rows.push(speed(&chunk, synth, pad, c)?);
    }
    rows.extend(metric_self_check(rec)?);
    Ok(rows)
}

/// One chunk's recorded arrays.
struct Chunk {
    frames: usize,
    phone: Vec<f32>,
    pitch: Option<Vec<i64>>,
    pitchf: Option<Vec<f32>>,
    sid: i64,
    noise_acoustic: Vec<f32>,
    noise_source: Option<Vec<f32>>,
    z: Vec<f16>,
    f0: Option<Vec<f32>>,
    sine: Option<Vec<f32>>,
    vocoder_output: Vec<f32>,
    synth_output: Vec<f32>,
}

impl Chunk {
    fn read(rec: &Recording, c: usize, info: &VoiceInfo) -> Result<Self> {
        let name = |n: &str| format!("c{c}.{n}");
        let arr = |n: &str| rec.array(&name(n));
        let phone = arr("synth.phone")?;
        let frames = phone.shape[1];
        let f0 = info.f0;
        let z = match arr("vocoder.input")?.data {
            crate::recording::Data::F16(v) => v,
            _ => anyhow::bail!("vocoder.input is not half precision"),
        };
        Ok(Self {
            frames,
            phone: phone.to_f32(),
            pitch: f0.then(|| arr("synth.pitch")?.to_i64()).transpose()?,
            pitchf: f0.then(|| arr("synth.pitchf").map(|a| a.to_f32())).transpose()?,
            sid: arr("synth.sid")?.to_i64()?[0],
            noise_acoustic: arr("noise.0")?.to_f32(),
            noise_source: f0.then(|| arr("noise.1").map(|a| a.to_f32())).transpose()?,
            z,
            f0: f0.then(|| arr("vocoder.f0").map(|a| a.to_f32())).transpose()?,
            sine: f0.then(|| arr("vocoder.source.sine").map(|a| a.to_f32())).transpose()?,
            vocoder_output: arr("vocoder.output")?.to_f32(),
            synth_output: arr("synth.output")?.to_f32(),
        })
    }

    fn conditioning(&self) -> Conditioning<'_> {
        Conditioning { phone: &self.phone, frames: self.frames, pitch: self.pitch.as_deref(), pitchf: self.pitchf.as_deref(), sid: self.sid }
    }

    /// What Ultra's pipeline keeps of `synth.output`: when the centre-only path ran (`center_only` in
    /// `Pipeline.vc`: a voice with pitch and a vocoder that admits it) `GeneratorNSF.forward` has
    /// already trimmed the margins; otherwise `Pipeline.vc` trims `audio1[pad:-pad]`.
    fn trimmed<'a>(recorded: &'a [f32], pad: usize, info: &VoiceInfo) -> &'a [f32] {
        if recorded_is_trimmed(info) { recorded } else { &recorded[pad..recorded.len() - pad] }
    }
}

fn acoustic(chunk: &Chunk, synth: &mut Synth, c: usize) -> Result<Outcome> {
    let ours = synth.acoustic(&chunk.conditioning(), &chunk.noise_acoustic)?;
    let reference: Vec<f32> = chunk.z.iter().map(|x| x.to_f32()).collect();
    let ours: Vec<f32> = ours.z.iter().map(|x| x.to_f32()).collect();
    let d = rel_diff(&ours, &reference);
    Ok(Outcome::new(format!("acoustic c{c}"), d.rel_rms < ACOUSTIC_REL_RMS, d.to_string()))
}

/// `tanh(l_linear(sine))` with the sine rounded to FP16 first, as `SourceModuleHnNSF.forward` does.
fn merge(sine: &[f32], weight: f32, bias: f32) -> Vec<f32> {
    sine.iter().map(|&s| (weight * f16::from_f32(s).to_f32() + bias).tanh()).collect()
}

fn sine(chunk: &Chunk, synth: &Synth, c: usize) -> Result<Outcome> {
    let info = synth.info();
    let source = info.source.context("voice has no source module")?;
    let (f0, noise) = (chunk.f0.as_ref().context("no f0")?, chunk.noise_source.as_ref().context("no source noise")?);
    let ours = SineGen::new(info.tgt_sr, info.upp).generate(f0, noise);
    let ours = merge(&ours, source.weight, source.bias);
    let reference = chunk.sine.as_ref().context("no recorded sine")?;
    let d = rel_diff(&ours, reference);
    Ok(Outcome::new(format!("sine c{c}"), d.rel_rms < SINE_REL_RMS, d.to_string()))
}

/// Raw sine (before `l_linear` and tanh) recovered from the recorded merged source: the recording
/// holds `tanh(w * s + b)`, and the vocoder graph applies `l_linear` and tanh itself.
fn unmerge(merged: &[f32], weight: f32, bias: f32) -> Vec<f32> {
    merged.iter().map(|&m| ((f64::from(m).atanh() - f64::from(bias)) / f64::from(weight)) as f32).collect()
}

fn vocoder(chunk: &Chunk, synth: &mut Synth, pad: usize, sr: u32, c: usize) -> Result<Vec<Outcome>> {
    let info = synth.info().clone();
    let upp = info.upp;
    // g is a row of emb_g (a table lookup), so ours is Ultra's; the recording does not hold it
    let g = synth.acoustic(&chunk.conditioning(), &chunk.noise_acoustic)?.g;
    let input = Acoustic { z: chunk.z.clone(), g, frames: chunk.frames };
    let plan = center_plan(chunk.frames, upp, if recorded_is_trimmed(&info) { pad } else { 0 }, info.center_halo);
    let source = match (&chunk.sine, info.source) {
        (Some(merged), Some(lin)) => {
            let raw = unmerge(merged, lin.weight, lin.bias);
            let first = plan.skipped_samples(upp);
            Some(raw[first..raw.len() - first].to_vec())
        }
        _ => None,
    };
    let ours = synth.vocode(&input, source.as_deref(), plan)?;
    let reference = &chunk.vocoder_output;
    let mut rows = Vec::new();
    rows.push(audio_outcome(format!("vocoder c{c}"), &ours, reference, sr, VOCODER_REL_RMS));
    if info.f0 && plan.skip_frames > 0 {
        // the same vocoder over every frame, the margins trimmed afterwards: what centre-only vocoding replaces
        let full = center_plan(chunk.frames, upp, pad, None);
        let all = unmerge(chunk.sine.as_ref().context("no recorded sine")?, info.source.context("no source")?.weight, info.source.context("no source")?.bias);
        let whole = synth.vocode(&input, Some(&all), full)?;
        let d = rel_diff(&ours, &whole);
        rows.push(Outcome::new(
            format!("centre-only = full c{c}"),
            d.rel_rms < CENTER_VS_FULL_REL_RMS,
            format!("skipped {} frames per side; {d}", plan.skip_frames),
        ));
    }
    Ok(rows)
}

fn audio_outcome(stage: String, ours: &[f32], reference: &[f32], sr: u32, rel_rms_tol: f64) -> Outcome {
    if ours.len() != reference.len() {
        return Outcome::new(stage, false, format!("{} samples, Ultra has {}", ours.len(), reference.len()));
    }
    let d = rel_diff(ours, reference);
    let mel = log_mel_l1(ours, reference, sr);
    Outcome::new(stage, d.rel_rms < rel_rms_tol && mel < AUDIO_LOG_MEL_L1, format!("{d} logmel-L1={mel:.4}"))
}

fn chain(chunk: &Chunk, synth: &mut Synth, pad: usize, sr: u32, c: usize) -> Result<Vec<Outcome>> {
    let info = synth.info().clone();
    let noise = Noise::Injected { acoustic: &chunk.noise_acoustic, source: chunk.noise_source.as_deref().unwrap_or(&[]) };
    let out = synth.synthesize(&chunk.conditioning(), pad, noise)?;
    let reference = Chunk::trimmed(&chunk.synth_output, pad, &info);
    Ok(vec![audio_outcome(format!("chain c{c}"), &out.audio, reference, sr, chain_tolerance(&info))])
}

/// A run with rvc-rs's own noise (`Noise::Seeded`) cannot match Ultra's samples, only its statistics:
/// the audio must be as far from Ultra's recording, in log-mel distance, as Ultra is from itself
/// with another noise draw (`run_to_run` in the manifest, over the whole conversion), and not
/// nearer (which would mean the noise did nothing) or much farther (a wrong distribution).
fn own_noise(rec: &Recording, chunk: &Chunk, synth: &mut Synth, pad: usize, sr: u32, c: usize) -> Result<Option<Outcome>> {
    let Some(baseline) = rec.get("/run_to_run/0/log_mel_l1").and_then(|v| v.as_f64()) else { return Ok(None) };
    let info = synth.info().clone();
    let mut rng = Rng::seeded(2024 + c as u64);
    let out = synth.synthesize(&chunk.conditioning(), pad, Noise::Seeded(&mut rng))?;
    let reference = Chunk::trimmed(&chunk.synth_output, pad, &info);
    let distance = log_mel_l1(&out.audio, reference, sr);
    let ratio = distance / baseline;
    Ok(Some(Outcome::new(
        format!("own noise c{c}"),
        (0.5..1.5).contains(&ratio),
        format!("log-mel L1 to Ultra {distance:.3}; Ultra against itself {baseline:.3} (ratio {ratio:.2})"),
    )))
}

/// Warm run plus three timed runs of the whole chunk; informational, never fails.
fn speed(chunk: &Chunk, synth: &mut Synth, pad: usize, c: usize) -> Result<Outcome> {
    let run = |synth: &mut Synth| -> Result<Timing> {
        let noise = Noise::Injected { acoustic: &chunk.noise_acoustic, source: chunk.noise_source.as_deref().unwrap_or(&[]) };
        Ok(synth.synthesize(&chunk.conditioning(), pad, noise)?.timing)
    };
    run(synth)?;
    let mut runs = (0..3).map(|_| run(synth)).collect::<Result<Vec<_>>>()?;
    runs.sort_by_key(|t| t.total);
    let t = runs[1]; // median of three
    let ms = |d: Duration| d.as_secs_f64() * 1e3;
    let total = ms(t.total);
    let seconds = chunk.frames as f64 * 0.01;
    Ok(Outcome::new(
        format!("speed c{c}"),
        true,
        format!("{seconds:.1}s of audio in {total:.0} ms (acoustic {:.0}, source {:.0} alongside, vocoder {:.0}); {:.0}x real time", ms(t.acoustic), ms(t.source), ms(t.vocoder), seconds * 1e3 / total),
    ))
}

/// The log-mel distance of this crate must agree with the one `golden_dump.py` recorded between
/// two Ultra runs, or none of the log-mel numbers above mean anything.
fn metric_self_check(rec: &Recording) -> Result<Option<Outcome>> {
    let (Some(expected), true) = (rec.get("/run_to_run/0/log_mel_l1").and_then(|v| v.as_f64()), rec.has("output.repeat1")) else {
        return Ok(None);
    };
    let float = |name: &str| -> Result<Vec<f32>> { Ok(rec.array(name)?.to_f32().iter().map(|&x| x / 32768.0).collect()) };
    let sr = rec.usize("/output_sr")? as u32;
    let ours = log_mel_l1(&float("output")?, &float("output.repeat1")?, sr);
    Ok(Some(Outcome::new(
        "log-mel metric",
        (ours - expected).abs() < 2e-3,
        format!("ours {ours:.5} vs recorded {expected:.5} (Ultra against itself, other noise)"),
    )))
}
