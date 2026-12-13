//! One check per rvc-rs stage: feed the stage the same input RVC-Ultra's stage got
//! (taken from the recording) and compare the outputs. Stages are isolated, so a
//! difference in one never shows up as a difference in the next.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use rvc_core::{
    chunk,
    faiss::FaissIndex,
    features::{self, Precision},
    filter, index, post,
};
use rvc_engine::{Engine, hubert::Hubert, rmvpe::Rmvpe};

use crate::{
    measure::{self, Diff},
    recording::Recording,
    synth_checks::{self, Voices},
};

/// Result of one check.
pub struct Outcome {
    pub stage: String,
    pub detail: String,
    pub pass: bool,
}

impl Outcome {
    pub fn new(stage: impl Into<String>, pass: bool, detail: impl Into<String>) -> Self {
        Self { stage: stage.into(), detail: detail.into(), pass }
    }
}

/// The neural networks, loaded once and reused across recordings.
pub struct Models {
    pub rmvpe: Option<Rmvpe>,
    pub hubert_v2: Option<Hubert>,
    pub hubert_v1: Option<Hubert>,
    /// The exported synthesizers (`--voices`), see `synth_checks`.
    pub voices: Option<Voices>,
}

impl Models {
    pub fn load(engine: &Engine, rmvpe: Option<&Path>, hubert_v2: Option<&Path>, hubert_v1: Option<&Path>) -> Result<Self> {
        Ok(Self {
            rmvpe: rmvpe.map(|p| Rmvpe::load(engine, p)).transpose()?,
            hubert_v2: hubert_v2.map(|p| Hubert::load(engine, p)).transpose()?,
            hubert_v1: hubert_v1.map(|p| Hubert::load(engine, p)).transpose()?,
            voices: None,
        })
    }
}

/// Every check that applies to this recording.
pub fn run_all(rec: &Recording, models: &mut Option<Models>) -> Vec<Outcome> {
    let mut out = Vec::new();
    let mut add = |stage: &str, result: Result<Vec<Outcome>>| match result {
        Ok(rows) => out.extend(rows),
        Err(error) => out.push(Outcome::new(stage, false, format!("error: {error:#}"))),
    };
    add("high-pass", highpass(rec));
    if rec.has("split.points") {
        add("split points", split_points(rec));
    }
    if rec.has("pitch.raw") {
        add("pitch post", pitch_post(rec));
    }
    if let Some(models) = models.as_mut() {
        if let Some(rmvpe) = models.rmvpe.as_mut().filter(|_| rec.has("pitch.raw")) {
            add("pitch (RMVPE)", pitch_rmvpe(rec, rmvpe));
        }
        let version = rec.str("/voice/version").unwrap_or("v1");
        let hubert = if version == "v2" { models.hubert_v2.as_mut() } else { models.hubert_v1.as_mut() };
        if let Some(hubert) = hubert {
            add("content (HuBERT)", content(rec, hubert, version));
        }
        if let Some(voices) = models.voices.as_mut().filter(|_| rec.has("c0.acoustic.flow.z")) {
            add("synthesis", synth_checks::run(rec, voices));
        }
    }
    if rec.has("c0.index.ids") {
        add("index", retrieval(rec));
    }
    add("synth input", synth_input(rec));
    if rec.has("rms.output") {
        add("loudness mix", loudness(rec));
    }
    out
}

/// Only the synthesis checks (`--synth-only`).
pub fn run_synthesis(rec: &Recording, models: &mut Option<Models>) -> Vec<Outcome> {
    let voices = models.as_mut().and_then(|m| m.voices.as_mut()).filter(|_| rec.has("c0.acoustic.flow.z"));
    match voices {
        Some(voices) => synth_checks::run(rec, voices).unwrap_or_else(|e| vec![Outcome::new("synthesis", false, format!("error: {e:#}"))]),
        None => vec![Outcome::new("synthesis", false, "needs --ort, --voices and a recording with synthesis arrays")],
    }
}

fn precision(rec: &Recording) -> Precision {
    match rec.get("/pipeline/is_half").and_then(|v| v.as_bool()) {
        Some(true) => Precision::Half,
        _ => Precision::Single,
    }
}

fn setting(rec: &Recording, name: &str) -> Result<f64> {
    rec.get(&format!("/settings/{name}")).and_then(|v| v.as_f64()).with_context(|| format!("manifest has no setting {name}"))
}

fn highpass(rec: &Recording) -> Result<Vec<Outcome>> {
    let input = rec.array("pipeline.input")?.to_f32();
    let reference = rec.array("pipeline.highpassed")?.to_f64();
    let ours = filter::highpass(&input).context("input too short to filter")?;
    let d = measure::diff(&ours, &reference).context("length differs")?;
    let mut rows = vec![Outcome::new("high-pass", d.max_rel_peak < 1e-9, d.to_string())];
    if rec.has("pitch.input") {
        let t_pad = rec.usize("/pipeline/t_pad")?;
        let padded = filter::reflect_pad(&reference, t_pad, t_pad);
        let pd = measure::diff(&padded, &rec.array("pitch.input")?.to_f64()).context("length differs")?;
        rows.push(Outcome::new("reflect pad", pd.max_abs == 0.0, pd.to_string()));
    }
    Ok(rows)
}

fn pitch_post(rec: &Recording) -> Result<Vec<Outcome>> {
    let raw = rec.array("pitch.raw")?.to_f64();
    let key = setting(rec, "key")?;
    let ours = post::process_f0(&raw, key);
    let coarse = rec.array("pitch.coarse")?.to_i64()?;
    let wrong = measure::mismatches(&ours.coarse, &coarse).context("length differs")?;
    let f0: Vec<f32> = rec.array("pitch.f0")?.to_f64().iter().map(|&x| x as f32).collect();
    let fd = rel_diff(&ours.continuous, &f0);
    Ok(vec![
        Outcome::new("pitch coarse", wrong == 0, format!("frames={} differing={wrong}", coarse.len())),
        Outcome::new("pitch continuous", fd.max_abs == 0.0, fd.to_string()),
    ])
}

fn synth_input(rec: &Recording) -> Result<Vec<Outcome>> {
    let precision = precision(rec);
    let protect = setting(rec, "protect")?;
    let index_rate = setting(rec, "index_rate")?;
    let mut rows = Vec::new();
    for c in 0..rec.chunks() {
        let feats = rec.array(&format!("c{c}.content.features"))?;
        let dim = *feats.shape.last().context("features without shape")?;
        let feats = feats.to_f32();
        let mixed = rec.has(&format!("c{c}.index.mixed")).then(|| rec.array(&format!("c{c}.index.mixed"))).transpose()?.map(|a| a.to_f32());
        let pitchf = rec.has(&format!("c{c}.synth.pitchf")).then(|| rec.array(&format!("c{c}.synth.pitchf"))).transpose()?.map(|a| a.to_f32());
        let ours = features::synth_phone(&feats, mixed.as_deref().map(|m| (m, index_rate)), pitchf.as_deref(), protect, dim, precision)
            .context("synth_phone refused the input")?;
        let reference = rec.array(&format!("c{c}.synth.phone"))?.to_f32();
        let d = rel_diff(&ours, &reference);
        let differing = ours.iter().zip(&reference).filter(|(a, b)| a != b).count();
        rows.push(Outcome::new(format!("synth phone c{c}"), d.max_abs == 0.0, format!("{d} differing={differing}")));
    }
    Ok(rows)
}

fn loudness(rec: &Recording) -> Result<Vec<Outcome>> {
    let reference_audio = rec.array("rms.reference")?.to_f64();
    let input = rec.array("rms.input")?.to_f32();
    let expected = rec.array("rms.output")?.to_f32();
    let tgt_sr = rec.usize("/voice/tgt_sr")?;
    let rate = setting(rec, "rms_mix_rate")?;
    let ours = post::change_rms(&reference_audio, 16000, &input, tgt_sr, rate).context("change_rms refused the input")?;
    let d = rel_diff(&ours, &expected);
    Ok(vec![Outcome::new("loudness mix", d.max_rel_peak < 1e-6, d.to_string())])
}

fn split_points(rec: &Recording) -> Result<Vec<Outcome>> {
    let padded = rec.array("split.padded")?.to_f64();
    let audio_len = rec.array("pipeline.highpassed")?.len();
    let window = rec.usize("/pipeline/window")?;
    let center = 16000 * rec.usize("/pipeline/x_center")?;
    let query = 16000 * rec.usize("/pipeline/x_query")?;
    let ours = chunk::split_points(&padded, audio_len, window, center, query).context("split_points refused the input")?;
    let reference = rec.array("split.points")?.to_i64()?;
    let pass = ours == reference;
    Ok(vec![Outcome::new("split points", pass, format!("ours {ours:?}, Ultra {reference:?}"))])
}

fn pitch_rmvpe(rec: &Recording, rmvpe: &mut Rmvpe) -> Result<Vec<Outcome>> {
    let input = rec.array("pitch.input")?.to_f32();
    let reference = rec.array("pitch.raw")?.to_f64();
    let ours = rmvpe.extract(&input)?;
    let d = measure::pitch_diff(&ours, &reference)
        .with_context(|| format!("{} frames, Ultra has {}", ours.len(), reference.len()))?;
    // near-tie frames may flip in either engine; a systematic error would not stay this rare
    let pass = d.median_cents < 0.1 && d.voicing_flips * 2000 <= d.frames && d.over_10_cents * 1000 <= d.frames;
    Ok(vec![Outcome::new("pitch (RMVPE)", pass, d.to_string())])
}

fn content(rec: &Recording, hubert: &mut Hubert, version: &str) -> Result<Vec<Outcome>> {
    let mut rows = Vec::new();
    for c in 0..rec.chunks() {
        let input = rec.array(&format!("c{c}.content.input"))?.to_f32();
        let reference = rec.array(&format!("c{c}.content.features"))?;
        let dim = *reference.shape.last().context("features without shape")?;
        let reference = reference.to_f32();
        let ours = hubert.extract(&input)?;
        let stage = format!("content (HuBERT {version}) c{c}");
        if ours.dim != dim {
            rows.push(Outcome::new(stage, false, format!("model gives {} values per frame, voice takes {dim}", ours.dim)));
            continue;
        }
        let (min, mean) = measure::row_cosine(&ours.data, &reference, dim)
            .with_context(|| format!("chunk {c}: {} frames, Ultra has {}", ours.frames, reference.len() / dim))?;
        let pass = min > 0.99 && mean > 0.9999;
        rows.push(Outcome::new(stage, pass, format!("frames={} cosine min={min:.6} mean={mean:.7}", ours.frames)));
    }
    Ok(rows)
}

fn retrieval(rec: &Recording) -> Result<Vec<Outcome>> {
    let path = PathBuf::from(rec.str("/paths/index")?);
    let index = FaissIndex::read(&path)?;
    let vectors = index.reconstruct_all()?;
    let dim = index.dim();
    let k = 8;
    let mut rows = Vec::new();
    if let Some(ntotal) = rec.note("index.ntotal").and_then(|v| v.as_u64()) {
        rows.push(Outcome::new("index file", ntotal as usize == index.ntotal(), format!("ntotal ours {} Ultra {ntotal}", index.ntotal())));
    }
    for c in 0..rec.chunks() {
        let query = rec.array(&format!("c{c}.index.query"))?.to_f32();
        let score = rec.array(&format!("c{c}.index.score"))?.to_f32();
        let ids = rec.array(&format!("c{c}.index.ids"))?.to_i64()?;
        let weights = rec.array(&format!("c{c}.index.weights"))?.to_f32();
        let mixed = rec.array(&format!("c{c}.index.mixed"))?.to_f32();

        let (our_score, our_ids) = index.search(&query, k)?;
        let rows_differ = our_ids.chunks(k).zip(ids.chunks(k)).filter(|(a, b)| a != b).count();
        let nq = ids.len() / k;
        let score_diff = rel_diff(&our_score, &score);
        rows.push(Outcome::new(
            format!("index search c{c}"),
            rows_differ * 1000 <= nq && score_diff.max_rel_peak < 1e-5,
            format!("queries={nq} rows with other ids={rows_differ} distances {score_diff}"),
        ));

        let our_weights = rvc_core::faiss::inverse_square_weights(&score, k).context("bad score shape")?;
        let wd = rel_diff(&our_weights, &weights);
        rows.push(Outcome::new(format!("index weights c{c}"), wd.max_abs == 0.0, wd.to_string()));

        let our_mix = index::weighted_mix(&vectors, dim, &ids, &weights, k).context("weighted_mix refused the input")?;
        let md = rel_diff(&our_mix, &mixed);
        rows.push(Outcome::new(format!("index mix c{c}"), md.max_rel_peak < 1e-6, md.to_string()));
    }
    Ok(rows)
}

pub(crate) fn rel_diff(ours: &[f32], reference: &[f32]) -> Diff {
    let a: Vec<f64> = ours.iter().map(|&x| f64::from(x)).collect();
    let b: Vec<f64> = reference.iter().map(|&x| f64::from(x)).collect();
    measure::diff(&a, &b).unwrap_or(Diff { len: 0, max_abs: f64::INFINITY, max_rel_peak: f64::INFINITY, rel_rms: f64::INFINITY })
}
