//! The whole conversion against Ultra's finished file (`--end-to-end`): rvc-rs decodes the input
//! file itself, runs `rvc_engine::convert`, applies the output peak rule and quantises to int16 as
//! `vc_single` does, and the result is compared with the recorded `output`.
//!
//! | check            | input                                    | compared with              |
//! |------------------|------------------------------------------|----------------------------|
//! | input decode     | `/paths/input`, decoded by rvc-audio      | `audio.normalized`         |
//! | recorded noise   | the input above, Ultra's noise and pitch | `output` (log-mel)         |
//! | ... own pitch    | the same with rvc-rs's RMVPE pitch       | `output` (informational)   |
//! | own noise        | the input above, rvc-rs's noise          | `output` (log-mel, against Ultra's run-to-run) |
//!
//! With the recorded noise the only differences left are those of the stages themselves (FP16 ORT
//! against FP16 PyTorch). They do not stay at the 1e-3 of the synthesis chain: HuBERT's features
//! agree to a cosine of 0.999+, but the index search is a nearest-neighbour search, and on a near
//! tie that difference picks other neighbours for about 1% of the frames (6 of 549 on
//! `youzhan_short`), which changes those frames' timbre. So the check is relative to what matters:
//! with Ultra's noise the file must be much nearer to Ultra's than Ultra's own second run is
//! (`RECORDED_NOISE_SHARE` of its log-mel distance). The trace below the check shows each
//! intermediate result against Ultra's, to tell such flips from a real fault.
//!
//! The pitch has to be Ultra's too. The sine source's phase is the running sum of the pitch over
//! the whole chunk, so on a 70 s chunk a pitch 5e-5 higher (0.09 cent, inaudible) ends up a cycle
//! or more out of phase, and the sample-by-sample match with Ultra's noise is gone: the log-mel
//! distance of Ultra's exact inputs goes from 0.010 to 0.22 with that change alone
//! (`examples/pitch_drift.rs`). With rvc-rs's own pitch the result is shown, not judged; the
//! own-noise check judges the statistics either way.

use std::{path::PathBuf, time::Instant};

use anyhow::{Context, Result};
use rvc_audio::{level, load};
use rvc_core::{features::Precision, noise::Rng};
use rvc_engine::convert::{Converter, Layout, NoiseSource, Retrieval, Settings, Trace};

use crate::{
    checks::{Models, Outcome, rel_diff},
    logmel::log_mel_l1,
    recording::Recording,
};

/// With Ultra's noise, the log-mel L1 to Ultra's file as a share of Ultra's run-to-run distance.
const RECORDED_NOISE_SHARE: f64 = 0.25;

pub fn run(rec: &Recording, models: &mut Models) -> Result<Vec<Outcome>> {
    let settings = settings(rec)?;
    let layout = layout(rec)?;
    let precision = if rec.get("/pipeline/is_half").and_then(|v| v.as_bool()) == Some(true) { Precision::Half } else { Precision::Single };
    let retrieval = match rec.get("/settings/has_index").and_then(|v| v.as_bool()) {
        Some(true) => Some(Retrieval::read(&PathBuf::from(rec.str("/paths/index")?))?),
        _ => None,
    };
    let version = rec.str("/voice/version").unwrap_or("v1");
    let Models { rmvpe, hubert_v2, hubert_v1, voices } = models;
    let hubert = if version == "v2" { hubert_v2.as_mut() } else { hubert_v1.as_mut() }.with_context(|| format!("needs the HuBERT for {version}"))?;
    let synth = voices.as_mut().and_then(|v| v.for_recording(rec)).context("needs --voices with this recording's voice")?;
    let sr = synth.info().tgt_sr;
    let mut converter = Converter { rmvpe: rmvpe.as_mut(), hubert, synth, retrieval: retrieval.as_ref(), layout, precision, given_pitch: None, trace: Some(Default::default()) };

    let mut rows = Vec::new();
    let input = PathBuf::from(rec.str("/paths/input")?);
    let t = Instant::now();
    let loaded = load::load_for_conversion(&input, &load::LoadOptions::ultra_gpu())?;
    let decode_ms = t.elapsed().as_secs_f64() * 1e3;
    let d = rel_diff(&loaded.audio, &rec.array("audio.normalized")?.to_f32());
    rows.push(Outcome::new("input decode", d.max_abs == 0.0, format!("{d} ({decode_ms:.0} ms)")));

    let expected: Vec<f32> = rec.array("output")?.to_f32().iter().map(|&x| x / 32768.0).collect();
    let as_float = |samples: &[i16]| samples.iter().map(|&x| f32::from(x) / 32768.0).collect::<Vec<_>>();

    // Ultra's own noise draws, per chunk
    let draws = (0..rec.chunks())
        .map(|c| -> Result<_> {
            let acoustic = rec.array(&format!("c{c}.noise.0"))?.to_f32();
            let source = if rec.has(&format!("c{c}.noise.1")) { rec.array(&format!("c{c}.noise.1"))?.to_f32() } else { Vec::new() };
            Ok((acoustic, source))
        })
        .collect::<Result<Vec<_>>>()?;
    let baseline = rec.get("/run_to_run/0/log_mel_l1").and_then(|v| v.as_f64()).context("recording has no run-to-run distance")?;
    let has_pitch = rec.has("pitch.raw");
    // with Ultra's pitch (judged), then with ours (shown, with the trace)
    for ultra_pitch in [true, false] {
        if ultra_pitch && !has_pitch {
            continue;
        }
        converter.given_pitch = if ultra_pitch { Some(rec.array("pitch.raw")?.to_f64()) } else { None };
        converter.trace = (!ultra_pitch).then(Trace::default);
        let converted = converter.convert(&loaded.audio, &settings, &mut NoiseSource::Recorded(draws.clone()))?;
        if let Some(trace) = converter.trace.take() {
            rows.extend(stages(rec, &trace)?);
        }
        let ours = as_float(&level::output_int16(&converted.audio));
        let same_length = ours.len() == expected.len();
        let d = rel_diff(&ours, &expected);
        let lm = log_mel_l1(&ours, &expected, sr);
        let judged = ultra_pitch || !has_pitch;
        let detail = format!("chunks={} len ours {} Ultra {}; {d} logmel-L1={lm:.4} ({:.2} of Ultra's run-to-run)", converted.chunks, ours.len(), expected.len(), lm / baseline);
        rows.push(if judged {
            Outcome::new("recorded noise", same_length && lm < RECORDED_NOISE_SHARE * baseline, detail)
        } else {
            Outcome::new("recorded noise, own pitch", same_length, detail)
        });
    }
    converter.given_pitch = None;

    // rvc-rs's own noise: as far from Ultra as Ultra is from itself
    let t = Instant::now();
    let converted = converter.convert(&loaded.audio, &settings, &mut NoiseSource::Seeded(Rng::seeded(2024)))?;
    let wall = t.elapsed();
    let ours = as_float(&level::output_int16(&converted.audio));
    {
        let distance = log_mel_l1(&ours, &expected, sr);
        let ratio = distance / baseline;
        rows.push(Outcome::new(
            "own noise",
            (0.5..1.5).contains(&ratio),
            format!("log-mel L1 to Ultra {distance:.3}; Ultra against itself {baseline:.3} (ratio {ratio:.2})"),
        ));
    }

    let tm = converted.timing;
    let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
    let seconds = loaded.audio.len() as f64 / 16000.0;
    rows.push(Outcome::new(
        "speed",
        true,
        format!(
            "{seconds:.1}s in {:.0} ms + decode {decode_ms:.0} (filter {:.0}, pitch {:.0}, content {:.0}, index {:.0}, synthesis {:.0} = acoustic {:.0} + vocoder {:.0} + rest, loudness {:.0}); {:.0}x real time",
            ms(wall), ms(tm.filter), ms(tm.pitch), ms(tm.content), ms(tm.retrieval), ms(tm.synthesis), ms(tm.acoustic), ms(tm.vocoder), ms(tm.loudness),
            seconds * 1e3 / (ms(wall) + decode_ms)
        ),
    ));
    Ok(rows)
}

/// Where the conversion parted from Ultra's: each intermediate result against the recorded one
/// (informational; the stage checks judge the stages on Ultra's inputs).
fn stages(rec: &Recording, trace: &Trace) -> Result<Vec<Outcome>> {
    let mut rows = Vec::new();
    if rec.has("pitch.raw") {
        let d = crate::measure::pitch_diff(&trace.pitch_raw, &rec.array("pitch.raw")?.to_f64()).context("pitch length differs")?;
        rows.push(Outcome::new("  pitch", true, d.to_string()));
    }
    for (c, chunk) in trace.chunks.iter().enumerate() {
        let reference = rec.array(&format!("c{c}.content.features"))?;
        let dim = *reference.shape.last().context("features without shape")?;
        let (min, mean) = crate::measure::row_cosine(&chunk.features, &reference.to_f32(), dim).context("feature frames differ")?;
        rows.push(Outcome::new(format!("  features c{c}"), true, format!("cosine min={min:.6} mean={mean:.7}")));
        if let Some(retrieved) = &chunk.retrieved {
            let reference = rec.array(&format!("c{c}.index.mixed"))?.to_f32();
            let d = rel_diff(retrieved, &reference);
            let rdim = retrieved.len() / chunk.features.len().max(1) * dim;
            let moved = retrieved.chunks(rdim.max(1)).zip(reference.chunks(rdim.max(1))).filter(|(a, b)| a.iter().zip(*b).any(|(x, y)| (x - y).abs() > 1e-3)).count();
            rows.push(Outcome::new(format!("  index mix c{c}"), true, format!("frames with other neighbours {moved}/{}; {d}", reference.len() / rdim.max(1))));
        }
        let d = rel_diff(&chunk.phone, &rec.array(&format!("c{c}.synth.phone"))?.to_f32());
        rows.push(Outcome::new(format!("  phone c{c}"), true, d.to_string()));
        if let Some(pitch) = &chunk.pitch {
            let reference = rec.array(&format!("c{c}.synth.pitch"))?.to_i64()?;
            let wrong = crate::measure::mismatches(pitch, &reference);
            rows.push(Outcome::new(format!("  coarse pitch c{c}"), true, format!("frames ours {} Ultra {} differing {wrong:?}", pitch.len(), reference.len())));
        }
        if let Some(pitchf) = &chunk.pitchf {
            let d = rel_diff(pitchf, &rec.array(&format!("c{c}.synth.pitchf"))?.to_f32());
            rows.push(Outcome::new(format!("  pitchf c{c}"), true, d.to_string()));
        }
        // without centre-only vocoding Ultra records the chunk before it drops the margins
        let recorded = rec.array(&format!("c{c}.synth.output"))?.to_f32();
        let margin = (recorded.len().saturating_sub(chunk.audio.len())) / 2;
        let reference = &recorded[margin..recorded.len() - margin];
        let d = rel_diff(&chunk.audio, reference);
        rows.push(Outcome::new(format!("  audio c{c}"), true, format!("len ours {} Ultra {}; {d}", chunk.audio.len(), reference.len())));
    }
    Ok(rows)
}

fn settings(rec: &Recording) -> Result<Settings> {
    let get = |name: &str| rec.get(&format!("/settings/{name}")).and_then(|v| v.as_f64()).with_context(|| format!("manifest has no setting {name}"));
    let resample = get("resample_sr")?;
    anyhow::ensure!(resample == 0.0, "recordings with resample_sr are not supported yet");
    Ok(Settings {
        key: get("key")?,
        index_rate: get("index_rate")?,
        protect: get("protect")?,
        rms_mix_rate: get("rms_mix_rate")?,
        sid: get("sid")? as i64,
    })
}

fn layout(rec: &Recording) -> Result<Layout> {
    let get = |name: &str| rec.usize(&format!("/pipeline/{name}"));
    Ok(Layout { x_pad: get("x_pad")?, x_query: get("x_query")?, x_center: get("x_center")?, x_max: get("x_max")? })
}
