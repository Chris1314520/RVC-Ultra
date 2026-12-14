//! One whole offline conversion, as RVC-Ultra's `Pipeline.pipeline()` does it: 16 kHz audio in,
//! audio at the voice's rate out (before the final peak rule and quantisation, which belong to
//! whoever writes the file).
//!
//! ```text
//! audio --high-pass--> pad by window/2 --> split points (only past x_max seconds)
//!       \--pad by t_pad (reflect)--> RMVPE network on the GPU (whole file, once)
//!             |-- pitch thread: RMVPE's CPU half (GRU + output layer) and decoding
//!             \-- meanwhile, for each chunk [s, t + 2 t_pad + window) of the padded audio:
//!                    HuBERT -> index retrieval
//! join; pitch post-processing (key, curve, coarse)
//! for each chunk: blend -> x2 frames -> protect -> synthesizer -> drop t_pad_tgt each side
//! concatenate -> loudness mix with the input (rms_mix_rate)
//! ```
//!
//! Every stage is the one `rvc-golden` compares against Ultra on its own; this module only joins
//! them, with Ultra's slicing. Running pitch next to the content analysis changes no value: the
//! two only meet after the join.

use crate::{
    hubert::Hubert,
    rmvpe::Rmvpe,
    synth::{Conditioning, Noise, Synth},
};
use anyhow::{Context, Result, bail, ensure};
use rvc_core::{
    chunk,
    faiss::{self, FaissIndex},
    features::{self, Precision},
    filter, index,
    noise::Rng,
    post,
};
use std::{
    path::Path,
    time::{Duration, Instant},
};

/// RVC works on 16 kHz audio in frames of 160 samples (10 ms).
pub const SAMPLE_RATE: usize = 16000;
pub const WINDOW: usize = 160;
/// Neighbours retrieved from the index per frame.
const NEIGHBOURS: usize = 8;

/// The knobs of one conversion (the WebUI's names).
#[derive(Clone, Debug)]
pub struct Settings {
    /// Pitch shift in semitones.
    pub key: f64,
    /// Share of the retrieved index features, 0..=1 (0 or no index: none).
    pub index_rate: f64,
    /// Below 0.5, unvoiced frames keep this much of the raw features.
    pub protect: f64,
    /// Share of the converted loudness envelope kept; 1 leaves it alone.
    pub rms_mix_rate: f64,
    pub sid: i64,
}

impl Default for Settings {
    fn default() -> Self {
        Self { key: 0.0, index_rate: 0.75, protect: 0.33, rms_mix_rate: 0.25, sid: 0 }
    }
}

/// Padding and chunking, in seconds (`configs/config.py`; these are Ultra's values for a CUDA
/// card in half precision).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Layout {
    pub x_pad: usize,
    pub x_query: usize,
    pub x_center: usize,
    pub x_max: usize,
}

impl Layout {
    pub const ULTRA_GPU: Self = Self { x_pad: 3, x_query: 10, x_center: 60, x_max: 65 };
}

/// The index of a voice, ready to search: the file and every vector in it.
pub struct Retrieval {
    index: FaissIndex,
    positions: Vec<usize>,
}

// Exact matches occur when a reference also appears as an input. The original
// 1/d² normalization would otherwise produce infinity/infinity and NaN samples.
fn retrieval_weights(score:&[f32])->Result<Vec<f32>>{
    let mut weights=faiss::inverse_square_weights(score,NEIGHBOURS).context("ragged neighbors")?;
    for (src,dst) in score.chunks_exact(NEIGHBOURS).zip(weights.chunks_exact_mut(NEIGHBOURS)) {
        if dst.iter().any(|w|!w.is_finite()){
            let closest=src[0];
            ensure!(closest.is_finite() && closest<f32::MAX,"索引中没有可用的邻居。");
            let ties=src.iter().filter(|&&s|s==closest).count();
            for (&dist,w) in src.iter().zip(dst){*w=if dist==closest {1./ties as f32}else{0.};}
        }
    }
    Ok(weights)
}

#[test]
fn duplicate_exact_matches_share_weight(){
    assert_eq!(retrieval_weights(&[0.,0.,1.,2.,3.,4.,5.,6.]).unwrap(),[0.5,0.5,0.,0.,0.,0.,0.,0.]);
}

impl Retrieval {
    pub fn read(path: &Path) -> Result<Self> {
        let index = FaissIndex::read(path).with_context(|| format!("reading index {}", path.display()))?;
        let positions = index.row_positions()?;
        Ok(Self { index, positions })
    }

    pub fn dim(&self) -> usize {
        self.index.dim()
    }

    /// Translate only the selected neighbours to physical rows. Handle -1
    /// padding here too, preserving the old NumPy-style negative indexing.
    fn blend(&self, mut ids: Vec<i64>, weights: &[f32]) -> Result<Vec<f32>> {
        if !self.positions.is_empty() {
            for id in &mut ids {
                let logical = if *id < 0 { self.positions.len() as i64 + *id } else { *id };
                *id = *self.positions.get(logical as usize).context("index returned an id past its end")? as i64;
            }
        }
        index::weighted_mix(self.index.stored_vectors(), self.dim(), &ids, weights, NEIGHBOURS)
            .context("index returned an id past its end")
    }

    /// The neighbour mix for each frame of `feats` (`Pipeline.vc`'s `weighted_mix`).
    fn mix(&self, feats: &[f32]) -> Result<Vec<f32>> {
        let (score, ids) = self.index.search(feats, NEIGHBOURS)?;
        let weights = retrieval_weights(&score)?;
        self.blend(ids, &weights)
    }

    /// The same mix as realtime conversion takes it (`rtrvc.RVC.infer`): only when every frame
    /// found all its neighbours; `None` otherwise (Ultra then leaves the features as they are).
    pub fn mix_if_complete(&self, feats: &[f32]) -> Result<Option<Vec<f32>>> {
        let (score, ids) = self.index.search(feats, NEIGHBOURS)?;
        if ids.iter().any(|&id| id < 0) {
            return Ok(None);
        }
        let weights = retrieval_weights(&score)?;
        self.blend(ids, &weights)
            .map(Some)
    }
}

/// Where each chunk's two random draws come from.
pub enum NoiseSource {
    /// rvc-rs's own generator.
    Seeded(Rng),
    /// Given draws per chunk, `(acoustic, source)` as [`Noise::Injected`] takes them (a comparison
    /// with a recorded Ultra run).
    Recorded(Vec<(Vec<f32>, Vec<f32>)>),
}

impl NoiseSource {
    fn for_chunk(&mut self, c: usize) -> Result<Noise<'_>> {
        Ok(match self {
            Self::Seeded(rng) => Noise::Seeded(rng),
            Self::Recorded(draws) => {
                let (acoustic, source) = draws.get(c).with_context(|| format!("no recorded noise for chunk {c}"))?;
                Noise::Injected { acoustic, source }
            }
        })
    }
}

/// Per-worker cache of unmodified model outputs. Never cache retrieval, user
/// curves, random noise, or the synthesized voice. Compare decoded samples, so
/// replacement files and different sample rates cannot alias via path or mtime.
#[derive(Default)]
pub struct AnalysisCache(std::collections::VecDeque<Analysis>);
struct Analysis {
    audio: Vec<f32>,
    layout: Layout,
    dim: usize,
    pitch: Option<Vec<f64>>,
    features: Vec<std::sync::Arc<crate::hubert::Features>>,
}

impl Analysis {
    fn bytes(&self) -> usize {
        self.audio.len() * 4 + self.pitch.as_ref().map_or(0, |p| p.len()*8)
            + self.features.iter().map(|f|f.data.len()*4).sum::<usize>()
    }
}
impl AnalysisCache {
    fn insert(&mut self, entry: Analysis) {
        const LIMIT: usize = 64 * 1024 * 1024;
        let bytes=entry.bytes();
        if bytes>LIMIT {return;}
        let mut used:usize = self.0.iter().map(Analysis::bytes).sum();
        while self.0.len() >= 16 || used + bytes > LIMIT {
            used -= self.0.pop_back().expect("cache nonempty").bytes();
        }
        self.0.push_front(entry);
    }
    fn lookup(&mut self, audio:&[f32], layout:Layout, dim:usize, f0:bool)->Option<&Analysis>{
        let i=self.0.iter().position(|e| e.dim==dim && e.layout==layout && e.pitch.is_some()==f0 && e.audio==audio)?;
        self.0.make_contiguous()[..=i].rotate_right(1);
        self.0.front()
    }
}

/// Where the time went.
#[derive(Clone, Copy, Debug, Default)]
pub struct Timing {
    pub cached: bool,
    pub filter: Duration,
    /// The pitch time not hidden behind other work: RMVPE's GPU run, waiting for its CPU part
    /// after the content features, and the post-processing.
    pub pitch: Duration,
    /// RMVPE's parts (zero when the pitch was given).
    pub pitch_parts: crate::rmvpe::PitchTiming,
    pub content: Duration,
    pub retrieval: Duration,
    /// The whole synthesis stage; `acoustic` and `vocoder` are the two networks within it.
    pub synthesis: Duration,
    pub acoustic: Duration,
    pub vocoder: Duration,
    /// Within synthesis, on the CPU: the feature blend, the random draws, the sine source (which
    /// overlaps the acoustic model) and waiting for it after the acoustic model.
    pub blend: Duration,
    pub noise: Duration,
    pub source: Duration,
    pub source_wait: Duration,
    pub loudness: Duration,
    pub total: Duration,
}

/// The intermediate results of one conversion, for comparison with a recorded Ultra run
/// ([`Converter::trace`]).
#[derive(Default)]
pub struct Trace {
    /// RMVPE's raw pitch over the whole padded audio.
    pub pitch_raw: Vec<f64>,
    pub chunks: Vec<ChunkTrace>,
}

#[derive(Default)]
pub struct ChunkTrace {
    pub features: Vec<f32>,
    /// The index mix, if the index was used.
    pub retrieved: Option<Vec<f32>>,
    /// What the synthesizer got: `frames` rows of features, coarse and continuous pitch.
    pub phone: Vec<f32>,
    pub pitch: Option<Vec<i64>>,
    pub pitchf: Option<Vec<f32>>,
    /// The chunk's audio with the margins removed.
    pub audio: Vec<f32>,
}

pub struct Converted {
    /// Mono, at `sample_rate`, not yet peak-limited.
    pub audio: Vec<f32>,
    pub sample_rate: u32,
    pub chunks: usize,
    pub timing: Timing,
}

/// The models of one voice, borrowed for the conversion (whoever loads them decides how long they
/// stay in memory).
pub struct Converter<'m> {
    /// Needed by voices with pitch.
    pub rmvpe: Option<&'m mut Rmvpe>,
    /// The HuBERT of the voice's version (768 values per frame for v2, 256 for v1).
    pub hubert: &'m mut Hubert,
    pub synth: &'m mut Synth,
    pub retrieval: Option<&'m Retrieval>,
    pub layout: Layout,
    /// Ultra's `is_half`: the feature blend rounds to FP16 at each step.
    pub precision: Precision,
    /// A raw pitch curve to use instead of RMVPE's: Hz per 10 ms frame of the padded audio
    /// (`x_pad` seconds of reflection on each side, as RMVPE sees it), 0 where unvoiced. The key
    /// shift and the unvoiced interpolation still apply. For an edited pitch curve, or Ultra's
    /// own (a comparison).
    pub given_pitch: Option<Vec<f64>>,
    /// When set, filled with the intermediate results.
    pub trace: Option<Trace>,
}

impl Converter<'_> {
    /// `audio` is 16 kHz mono after the input peak rule (`vc_single`'s 0.95).
    pub fn convert(&mut self, audio: &[f32], settings: &Settings, noise: &mut NoiseSource) -> Result<Converted> {
        self.convert_with_curve(audio, settings, noise, None)
    }

    /// Apply optional workbench edits on the unpadded timeline, after the key shift.
    /// The base pitch is still measured by RMVPE (or supplied as a raw trace by golden tests).
    pub fn convert_with_curve(
        &mut self, audio: &[f32], settings: &Settings, noise: &mut NoiseSource, curve: Option<&post::PitchCurve>,
    ) -> Result<Converted> {
        self.convert_cached(audio,settings,noise,curve,None)
    }

    pub fn convert_cached(
        &mut self, audio: &[f32], settings: &Settings, noise: &mut NoiseSource, curve: Option<&post::PitchCurve>,
        mut cache: Option<&mut AnalysisCache>,
    ) -> Result<Converted> {
        let start = Instant::now();
        let mut timing = Timing::default();
        let info = self.synth.info().clone();
        check_curve(info.f0, curve)?;
        let layout = self.layout;
        let original=audio;
        if self.given_pitch.is_some() || original.len()>SAMPLE_RATE * 240 {cache=None;}
        let cached=cache.as_deref_mut().and_then(|c|c.lookup(original,layout,info.phone_dim,info.f0));
        timing.cached=cached.is_some();
        let t_pad = SAMPLE_RATE * layout.x_pad;
        let t_pad2 = 2 * t_pad;
        let t_pad_tgt = info.tgt_sr as usize * layout.x_pad;

        let t = Instant::now();
        let audio = filter::highpass(audio).context("audio too short to filter")?;
        let points = {
            let padded = filter::reflect_pad(&audio, WINDOW / 2, WINDOW / 2);
            if padded.len() > SAMPLE_RATE * layout.x_max {
                chunk::split_points(&padded, audio.len(), WINDOW, SAMPLE_RATE * layout.x_center, SAMPLE_RATE * layout.x_query)
                    .context("could not place split points")?
            } else {
                Vec::new()
            }
        };
        let padded = filter::reflect_pad(&audio, t_pad, t_pad);
        let p_len = padded.len() / WINDOW;
        timing.filter = t.elapsed();

        // Ultra's chunks: [s, t + t_pad2 + window) for each split point t (rounded down to a frame),
        // then [last t, end); pitch frames [s / window, (t + t_pad2) / window) and [t / window, end).
        let mut spans = Vec::new();
        let mut s = 0usize;
        for &point in &points {
            let t = usize::try_from(point).context("negative split point")? / WINDOW * WINDOW;
            spans.push((s..t + t_pad2 + WINDOW, s / WINDOW..(t + t_pad2) / WINDOW));
            s = t;
        }
        spans.push((s..padded.len(), s / WINDOW..p_len));
        for (c, (samples, _)) in spans.iter().enumerate() {
            ensure!(samples.end <= padded.len(), "chunk {c} runs past the end of the audio");
        }

        // Pitch and content features do not depend on each other. RMVPE's network runs first on the
        // GPU; what is left of it runs on the CPU (the split network's BiGRU, the decoding) while
        // the GPU computes the content features of every chunk and the CPU searches the index.
        let use_index = settings.index_rate != 0.0 && self.retrieval.is_some();
        let t = Instant::now();
        let pending = match (&self.given_pitch, info.f0) {
            (_, false) | (Some(_), true) => None,
            (None, true) if cached.is_some() => None,
            (None, true) => {
                let rmvpe = self.rmvpe.as_deref_mut().context("this voice needs pitch: load RMVPE")?;
                let input: Vec<f32> = padded.iter().map(|&x| x as f32).collect();
                Some(rmvpe.start(&input)?)
            }
        };
        timing.pitch = t.elapsed();
        let hubert = &mut *self.hubert;
        let retrieval = self.retrieval;
        let (analyses, measured) = std::thread::scope(|scope| -> Result<_> {
            let pitch_thread = pending.map(|pending| scope.spawn(move || pending.finish()));
            let mut analyses = Vec::with_capacity(spans.len());
            for (samples, _) in &spans {
                let segment = &padded[samples.clone()];
                let t = Instant::now();
                let feats = match cached {
                    Some(hit) => hit.features[analyses.len()].clone(),
                    None => std::sync::Arc::new(hubert.extract_f64(segment)?),
                };
                ensure!(feats.dim == info.phone_dim, "content model gives {} values per frame, the voice takes {}", feats.dim, info.phone_dim);
                timing.content += t.elapsed();

                let t = Instant::now();
                let retrieved = match retrieval.filter(|_| use_index) {
                    Some(retrieval) => {
                        ensure!(retrieval.dim() == feats.dim, "index holds {}-value vectors, features have {}", retrieval.dim(), feats.dim);
                        Some(retrieval.mix(&feats.data)?)
                    }
                    None => None,
                };
                timing.retrieval += t.elapsed();
                analyses.push((feats, retrieved));
            }
            let t = Instant::now();
            let measured = match pitch_thread {
                Some(handle) => Some(handle.join().map_err(|_| anyhow::anyhow!("pitch thread panicked"))??),
                None => cached.and_then(|e|e.pitch.clone()).map(|p|(p,Default::default())),
            };
            timing.pitch += t.elapsed();
            Ok((analyses, measured))
        })?;

        let t = Instant::now();
        if !timing.cached {
            if let Some(c) = cache {
                c.insert(Analysis {audio:original.to_vec(),layout,dim:info.phone_dim,
                    pitch:measured.as_ref().map(|p|p.0.clone()),features:analyses.iter().map(|(f,_)|f.clone()).collect()});
            }
        }
        let pitch = if info.f0 {
            let raw = match (measured, &self.given_pitch) {
                (Some((raw, parts)), _) => {
                    timing.pitch_parts = parts;
                    raw
                }
                (None, Some(curve)) => {
                    ensure!(curve.len() >= p_len, "the given pitch curve has {} frames, the audio {p_len}", curve.len());
                    curve.clone()
                }
                (None, None) => bail!("no pitch was measured"),
            };
            if let Some(trace) = self.trace.as_mut() {
                trace.pitch_raw = raw.clone();
                trace.chunks.clear();
            }
            let mut pitch = match curve {
                Some(curve) => curve.process(&raw, settings.key, p_len, t_pad / WINDOW)?,
                None => post::process_f0(&raw, settings.key),
            };
            pitch.coarse.truncate(p_len);
            pitch.continuous.truncate(p_len);
            Some(pitch)
        } else {
            None
        };
        timing.pitch += t.elapsed();

        let mut out = Vec::new();
        for (c, ((samples, frames), (feats, retrieved))) in spans.into_iter().zip(analyses).enumerate() {
            let segment = &padded[samples];
            let t = Instant::now();
            // Pipeline.vc: p_len = len // window, cut to the upsampled feature frames if fewer
            let frames_out = (segment.len() / WINDOW).min(2 * feats.frames);
            let (coarse, pitchf) = match &pitch {
                Some(p) => {
                    let coarse = p.coarse.get(frames.clone()).context("pitch shorter than the audio")?;
                    let pitchf = p.continuous.get(frames.clone()).context("pitch shorter than the audio")?;
                    ensure!(coarse.len() >= frames_out, "chunk {c}: {} pitch frames for {frames_out} feature frames", coarse.len());
                    (Some(&coarse[..frames_out]), Some(&pitchf[..frames_out]))
                }
                None => (None, None),
            };
            let tb = Instant::now();
            let mut phone = features::synth_phone(
                &feats.data,
                retrieved.as_deref().map(|r| (r, settings.index_rate)),
                pitchf,
                settings.protect,
                feats.dim,
                self.precision,
            )
            .context("feature blending refused the input")?;
            phone.truncate(frames_out * feats.dim);
            timing.blend += tb.elapsed();
            let cond = Conditioning { phone: &phone, frames: frames_out, pitch: coarse, pitchf, sid: settings.sid };
            let synthesis = self.synth.synthesize(&cond, t_pad_tgt, noise.for_chunk(c)?)?;
            if let Some(trace) = self.trace.as_mut() {
                trace.chunks.push(ChunkTrace {
                    features: feats.data.clone(),
                    retrieved: retrieved.clone(),
                    phone: phone.clone(),
                    pitch: coarse.map(<[i64]>::to_vec),
                    pitchf: pitchf.map(<[f32]>::to_vec),
                    audio: synthesis.audio.clone(),
                });
            }
            out.extend_from_slice(&synthesis.audio);
            timing.synthesis += t.elapsed();
            timing.acoustic += synthesis.timing.acoustic;
            timing.vocoder += synthesis.timing.vocoder;
            timing.noise += synthesis.timing.noise;
            timing.source += synthesis.timing.source;
            timing.source_wait += synthesis.timing.total.saturating_sub(
                synthesis.timing.noise + synthesis.timing.acoustic + synthesis.timing.vocoder,
            );
        }

        let t = Instant::now();
        let audio_out = if settings.rms_mix_rate != 1.0 {
            post::change_rms(&audio, SAMPLE_RATE, &out, info.tgt_sr as usize, settings.rms_mix_rate).context("loudness mix refused the input")?
        } else {
            out
        };
        timing.loudness = t.elapsed();
        timing.total = start.elapsed();
        if audio_out.iter().any(|x| !x.is_finite()) {
            bail!("the conversion produced non-finite samples");
        }
        Ok(Converted { audio: audio_out, sample_rate: info.tgt_sr, chunks: points.len() + 1, timing })
    }
}

fn check_curve(f0: bool, curve: Option<&post::PitchCurve>) -> Result<()> {
    ensure!(f0 || curve.is_none(), "this voice has no pitch guidance: omit --f0-file");
    Ok(())
}

#[cfg(test)]
mod curve_tests;

#[test]
fn analysis_cache_requires_identical_signal_and_encoder() {
    let mut cache=AnalysisCache::default();
    let layout=Layout::ULTRA_GPU;
    cache.insert(Analysis{audio:vec![0.1,0.2],layout,dim:768,pitch:Some(vec![100.]),features:vec![]});
    assert!(cache.lookup(&[0.1,0.2],layout,768,true).is_some());
    assert!(cache.lookup(&[0.1,0.3],layout,768,true).is_none());
    assert!(cache.lookup(&[0.1,0.2],layout,256,true).is_none());
    assert!(cache.lookup(&[0.1,0.2],layout,768,false).is_none());
    assert!(cache.lookup(&[0.1,0.2],Layout{x_pad:2,..layout},768,true).is_none());
}
