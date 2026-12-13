//! The network side of one block, as `rtrvc.RVC.infer` runs it: content features of the whole
//! rolling buffer, index retrieval on its newer part, pitch of the newest audio into the cache,
//! and the synthesizer for only the last `return_length` frames.

use crate::{layout::FRAME_16K, pitch::PitchCache};
use anyhow::{Context, Result, bail, ensure};
use rvc_core::{features, features::Precision, noise::Rng, sine::center_plan};
use rvc_engine::{
    Engine,
    convert::Retrieval,
    hubert::Hubert,
    rmvpe::{PitchTiming, Rmvpe},
    synth::{Acoustic, Conditioning, Synth},
};
use rvc_voice::Voice;
use std::{
    collections::VecDeque,
    path::PathBuf,
    time::{Duration, Instant},
};

/// Frames of context the flow needs before the first wanted frame (its receptive field): Ultra
/// runs the flow from `skip_head - 24`; this runs it over the whole buffer, which gives the same
/// frames.
const FLOW_CONTEXT: usize = 24;
/// Extra audio before the block RMVPE looks at, and the step its input length is rounded to
/// (`f0_extractor_frame` in rtrvc: 32 frames of network input).
const PITCH_EXTRA: usize = 800;
const PITCH_STEP: usize = 5120;

/// One block's request to the model.
#[derive(Clone, Copy, Debug)]
pub struct BlockRequest<'a> {
    /// The rolling 16 kHz buffer, newest audio last.
    pub audio: &'a [f32],
    /// How far the buffer moved since the last block.
    pub block: usize,
    /// Frames at the start of the buffer that are context only.
    pub skip_head: usize,
    /// Frames of audio wanted, counted from `skip_head`.
    pub return_length: usize,
}

/// The networks as the block processor sees them.
pub trait BlockModel {
    /// Sample rate of the audio [`infer`](Self::infer) returns.
    fn sample_rate(&self) -> u32;
    /// `return_length` frames (10 ms each) of converted audio.
    fn infer(&mut self, request: &BlockRequest) -> Result<Vec<f32>>;
    /// Forget the past (the pitch cache).
    fn reset(&mut self);
}

/// Where the synthesizer's two random draws come from.
pub enum Draws {
    Seeded(Rng),
    /// Recorded from Ultra, one `(acoustic, sine)` pair per block, as Ultra draws them: the
    /// acoustic noise only from [`FLOW_CONTEXT`] frames before `skip_head`.
    Recorded(VecDeque<(Vec<f32>, Vec<f32>)>),
}

/// Where the time of one block went.
#[derive(Clone, Copy, Debug, Default)]
pub struct ModelTiming {
    pub content: Duration,
    pub index: Duration,
    pub pitch: Duration,
    /// RMVPE's parts: log-mel, network (GPU), BiGRU (CPU), decoding.
    pub pitch_parts: PitchTiming,
    pub acoustic: Duration,
    pub vocoder: Duration,
}

/// What the synthesizer was given (for comparison with Ultra).
#[derive(Default)]
pub struct BlockTrace {
    pub features: Vec<f32>,
    pub pitch: Vec<i64>,
    pub pitchf: Vec<f32>,
}

pub struct Settings {
    /// Pitch shift in semitones.
    pub key: f64,
    /// Share of the retrieved index features, 0..=1.
    pub index_rate: f64,
    pub sid: i64,
}

impl Default for Settings {
    fn default() -> Self {
        Self { key: 0.0, index_rate: 0.75, sid: 0 }
    }
}

/// Files of one realtime voice.
pub struct ModelFiles {
    pub voice: PathBuf,
    pub templates: PathBuf,
    /// The content model for v2 voices (768 values per frame) and for v1 voices (256).
    pub hubert_v2: Option<PathBuf>,
    pub hubert_v1: Option<PathBuf>,
    pub rmvpe: Option<PathBuf>,
    pub index: Option<PathBuf>,
}

pub struct RvcModel {
    hubert: Hubert,
    rmvpe: Option<Rmvpe>,
    synth: Synth,
    retrieval: Option<Retrieval>,
    cache: PitchCache,
    pub settings: Settings,
    pub draws: Draws,
    pub timing: ModelTiming,
    pub trace: Option<BlockTrace>,
    /// Why the index was not used, if a block had to skip it.
    pub index_skipped: usize,
}

impl RvcModel {
    pub fn load(engine: &Engine, files: &ModelFiles, settings: Settings, seed: u64) -> Result<Self> {
        ensure!((0.0..=1.0).contains(&settings.index_rate), "the index rate must be between 0 and 1");
        let voice = Voice::open(&files.voice, &files.templates).with_context(|| format!("reading voice {}", files.voice.display()))?;
        let synth = Synth::load(engine, &voice).with_context(|| format!("loading voice {}", files.voice.display()))?;
        drop(voice);
        let version = synth.info().version.clone();
        let content = if version == "v1" { &files.hubert_v1 } else { &files.hubert_v2 };
        let content = content.as_deref().with_context(|| format!("this is a {version} voice: give its content model"))?;
        let mut hubert = Hubert::load(engine, content)?;
        // every block has the same shapes: keep the GPU memory instead of returning it each time
        hubert.keep_memory();
        let rmvpe = match (&files.rmvpe, synth.info().f0) {
            (Some(path), true) => {
                let mut rmvpe = Rmvpe::load(engine, path)?;
                rmvpe.keep_memory();
                Some(rmvpe)
            }
            (None, true) => bail!("this voice converts pitch: a pitch model (RMVPE) is needed"),
            (_, false) => None,
        };
        let retrieval = files.index.as_deref().map(Retrieval::read).transpose()?;
        if let Some(retrieval) = &retrieval {
            ensure!(
                retrieval.dim() == synth.info().phone_dim,
                "the index holds {}-value vectors, this voice takes {}",
                retrieval.dim(),
                synth.info().phone_dim
            );
        }
        Ok(Self {
            hubert,
            rmvpe,
            synth,
            retrieval,
            cache: PitchCache::new(),
            settings,
            draws: Draws::Seeded(Rng::seeded(seed)),
            timing: ModelTiming::default(),
            trace: None,
            index_skipped: 0,
        })
    }

    pub fn takes_pitch(&self) -> bool {
        self.synth.info().f0
    }

    pub fn has_index(&self) -> bool {
        self.retrieval.is_some()
    }
}

impl BlockModel for RvcModel {
    fn sample_rate(&self) -> u32 {
        self.synth.info().tgt_sr
    }

    fn reset(&mut self) {
        self.cache.reset();
    }

    fn infer(&mut self, request: &BlockRequest) -> Result<Vec<f32>> {
        self.timing = ModelTiming::default();
        let frames = request.audio.len() / FRAME_16K;
        let (head, length) = (request.skip_head, request.return_length);
        ensure!(head + length <= frames, "asked for frames {head}+{length} of a {frames} frame buffer");
        let phone_dim = self.synth.info().phone_dim;
        let rate = self.settings.index_rate;
        // (Run from two threads the two networks do not overlap on this card: each only gets slower.)
        let content = content(&mut self.hubert, self.retrieval.as_ref().filter(|_| rate != 0.0), rate, phone_dim, request)?;
        let measured = self.rmvpe.as_mut().map(|rmvpe| measure_pitch(rmvpe, request)).transpose()?;
        self.timing.content = content.took;
        self.timing.index = content.index_took;
        self.index_skipped += usize::from(content.index_skipped);
        if let Some(pitch) = measured {
            self.cache.push(&pitch.raw, self.settings.key, request.block / FRAME_16K);
            self.timing.pitch = pitch.took;
            self.timing.pitch_parts = pitch.parts;
        }
        let (feats, dim) = (content.data, content.dim);

        // x2 frames, cut to the buffer's length (no `protect` in realtime)
        let mut phone = features::synth_phone(&feats, None, None, 0.5, dim, Precision::Half).context("features have the wrong size")?;
        ensure!(phone.len() >= frames * dim, "content features cover fewer than {frames} frames");
        phone.truncate(frames * dim);

        let info = self.synth.info();
        let (inter, upp, f0) = (info.inter_channels, info.upp, info.f0);
        let (coarse, pitchf) = if f0 {
            let (coarse, pitchf) = self.cache.last(frames);
            (Some(coarse.to_vec()), Some(pitchf.to_vec()))
        } else {
            (None, None)
        };
        let (acoustic_noise, sine_noise) = match &mut self.draws {
            Draws::Seeded(rng) => (rng.normal_f32(inter * frames), if f0 { rng.normal_f32(length * upp) } else { Vec::new() }),
            Draws::Recorded(queue) => {
                let (acoustic, sine) = queue.pop_front().context("no recorded noise left")?;
                (pad_noise(&acoustic, inter, frames, head)?, sine)
            }
        };

        let t = Instant::now();
        let cond = Conditioning { phone: &phone, frames, pitch: coarse.as_deref(), pitchf: pitchf.as_deref(), sid: self.settings.sid };
        let z = self.synth.acoustic(&cond, &acoustic_noise)?;
        self.timing.acoustic = t.elapsed();

        let t = Instant::now();
        let wanted = crop(&z, head, length);
        let plan = center_plan(length, upp, 0, None);
        // the sine source starts at phase 0 on the first wanted frame, as Ultra crops pitchf first
        let source = match &pitchf {
            Some(pitchf) => Some(self.synth.source(&pitchf[head..head + length], plan, &sine_noise)?),
            None => None,
        };
        let audio = self.synth.vocode(&wanted, source.as_deref(), plan)?;
        self.timing.vocoder = t.elapsed();

        if let Some(trace) = self.trace.as_mut() {
            trace.features = feats;
            trace.pitch = coarse.unwrap_or_default();
            trace.pitchf = pitchf.unwrap_or_default();
        }
        Ok(audio)
    }
}

/// Content features of one block: frame-major, one row per 20 ms, the last frame repeated, the
/// newer part mixed with the index.
struct Content {
    data: Vec<f32>,
    dim: usize,
    took: Duration,
    index_took: Duration,
    /// Some frame found fewer neighbours than asked for, so the index was left out (as Ultra does).
    index_skipped: bool,
}

fn content(hubert: &mut Hubert, retrieval: Option<&Retrieval>, rate: f64, phone_dim: usize, request: &BlockRequest) -> Result<Content> {
    let t = Instant::now();
    let feats = hubert.extract(request.audio)?;
    ensure!(feats.dim == phone_dim, "content model gives {} values per frame, the voice takes {phone_dim}", feats.dim);
    let dim = feats.dim;
    let mut data = feats.data;
    data.extend_from_within(data.len() - dim..);
    let took = t.elapsed();

    let t = Instant::now();
    let mut index_skipped = false;
    if let Some(retrieval) = retrieval {
        let from = (request.skip_head / 2 * dim).min(data.len());
        match retrieval.mix_if_complete(&data[from..])? {
            Some(mix) => {
                let blended = features::blend_retrieved(&data[from..], &mix, rate, Precision::Half).context("index mix has the wrong size")?;
                data[from..].copy_from_slice(&blended);
            }
            None => index_skipped = true,
        }
    }
    Ok(Content { data, dim, took, index_took: t.elapsed(), index_skipped })
}

/// RMVPE's pitch of the newest audio of one block.
struct Measured {
    raw: Vec<f64>,
    took: Duration,
    parts: PitchTiming,
}

fn measure_pitch(rmvpe: &mut Rmvpe, request: &BlockRequest) -> Result<Measured> {
    let t = Instant::now();
    let wanted = (PITCH_STEP * (request.block + PITCH_EXTRA).div_ceil(PITCH_STEP)).saturating_sub(FRAME_16K);
    let audio = &request.audio[request.audio.len() - wanted.min(request.audio.len())..];
    let raw = rmvpe.extract(audio)?;
    Ok(Measured { raw, took: t.elapsed(), parts: rmvpe.timing })
}

/// Frames `head .. head + length` of the acoustic output.
fn crop(z: &Acoustic, head: usize, length: usize) -> Acoustic {
    let channels = z.z.len() / z.frames;
    let mut out = Vec::with_capacity(channels * length);
    for row in z.z.chunks_exact(z.frames) {
        out.extend_from_slice(&row[head..head + length]);
    }
    Acoustic { z: out, g: z.g.clone(), frames: length }
}

/// Recorded acoustic noise covers frames from `head - FLOW_CONTEXT`; the frames before it never
/// reach the wanted output, so they get zeros.
fn pad_noise(recorded: &[f32], channels: usize, frames: usize, head: usize) -> Result<Vec<f32>> {
    let covered = frames - head.saturating_sub(FLOW_CONTEXT);
    ensure!(recorded.len() == channels * covered, "recorded noise has {} values, expected {channels} x {covered}", recorded.len());
    let mut out = vec![0.0; channels * frames];
    for (row, noise) in out.chunks_exact_mut(frames).zip(recorded.chunks_exact(covered)) {
        row[frames - covered..].copy_from_slice(noise);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crop_takes_the_frames_of_every_channel() {
        let z = Acoustic { z: (0..12).map(|v| half::f16::from_f32(v as f32)).collect(), g: Vec::new(), frames: 4 };
        let out = crop(&z, 1, 2);
        let values: Vec<f32> = out.z.iter().map(|v| v.to_f32()).collect();
        assert_eq!(values, [1.0, 2.0, 5.0, 6.0, 9.0, 10.0]);
        assert_eq!(out.frames, 2);
    }

    #[test]
    fn recorded_noise_is_aligned_to_the_end() {
        let out = pad_noise(&[1.0, 2.0, 3.0, 4.0], 2, 27, 25 + 1).unwrap_err();
        assert!(out.to_string().contains("expected 2 x 25"));
        let out = pad_noise(&[7.0, 8.0], 1, 30, 28).unwrap_err();
        assert!(out.to_string().contains("expected 1 x 26"));
        let out = pad_noise(&(0..26).map(|v| v as f32).collect::<Vec<_>>(), 1, 30, 28).unwrap();
        assert_eq!(&out[..4], &[0.0; 4]);
        assert_eq!((out[4], out[29]), (0.0, 25.0));
    }
}
