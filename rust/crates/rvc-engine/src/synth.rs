//! Synthesis of one chunk: content features and pitch in, audio at the voice's sample rate out.
//!
//! RVC's `SynthesizerTrn*.infer()` is split into the two networks of a template
//! (`tools/py/rvc_graphs.py`), loaded with the voice's weights, and the work between them in Rust:
//!
//! ```text
//!   sid                       --speaker table (emb_g)--> g
//!   phone, pitch, noise.0, g  --acoustic.onnx--> z (= z * x_mask)
//!   pitchf, noise.1           --SineGen (rvc-core)--> sine source
//!   z, sine, g                --vocoder.onnx--> audio
//! ```
//!
//! The vocoder is run the way `GeneratorNSF.forward(.., offline_pad_samples=pad)` runs it when
//! RVC-Ultra's centre-only vocoding applies (`rvc_core::sine::center_plan`): the frames and source
//! samples of the two margins that `pad` will throw away are cut off first, so they are never
//! vocoded, and what is left over of the margins is trimmed from the audio afterwards. The sine
//! source is computed over the whole of `pitchf` (the phase accumulates from the first frame) and
//! only the samples the vocoder will see are produced, on the CPU while the GPU runs the acoustic model.
//!
//! The two random draws of `infer()` (`torch.randn_like(m_p)` in the acoustic model, `randn_like` of
//! the sine waves in `SineGen`) are inputs: a comparison run passes the recorded draws, a normal run
//! lets [`Noise::Seeded`] draw them from `rvc_core::noise`.

use crate::{
    engine::{Engine, Weights},
    voice::VoiceInfo,
};
use anyhow::{Context, Result, bail, ensure};
use half::f16;
use ort::{session::Session, value::Tensor};
use rvc_core::{
    noise::Rng,
    sine::{CenterPlan, SineGen, center_plan},
};
use rvc_voice::{ModelLayout, Voice};
use std::time::{Duration, Instant};

/// Frames vocoded in one run by default: 15 s. Measured on 69 s and 63 s chunks at 48 kHz: as fast
/// as vocoding them whole, with 2 GB less GPU memory at the peak.
pub const DEFAULT_VOCODER_WINDOW: usize = 1500;

/// With [steady shapes](Synth::set_steady_shapes): chunks up to this many frames (20.48 s) go
/// through the acoustic model padded to it,
pub const STEADY_ACOUSTIC_FRAMES: usize = 2048;
/// and the vocoder keeps this many frames per run, every run the same length.
pub const STEADY_VOCODER_FRAMES: usize = 250;

/// What the synthesizer is conditioned on for one chunk (`synth.phone`, `.pitch`, `.pitchf`, `.sid`).
pub struct Conditioning<'a> {
    /// Content features, frame-major: `frames` rows of `phone_dim` values (after index mixing,
    /// protection and the 2x upsampling `Pipeline.vc` does).
    pub phone: &'a [f32],
    pub frames: usize,
    /// Coarse pitch 1..=255 per frame (voices with pitch).
    pub pitch: Option<&'a [i64]>,
    /// Pitch in Hz per frame, 0 where unvoiced (voices with pitch).
    pub pitchf: Option<&'a [f32]>,
    pub sid: i64,
}

/// Where the two random draws come from.
pub enum Noise<'a> {
    /// The recorded draws: `acoustic` is `[inter_channels][frames]`, `source` is one value per sample
    /// of the whole chunk (`frames * upp`; unused by voices without pitch).
    Injected { acoustic: &'a [f32], source: &'a [f32] },
    /// Draw them from this generator (the source noise only for the samples the vocoder sees).
    Seeded(&'a mut Rng),
}

/// Output of the acoustic model.
pub struct Acoustic {
    /// `z * x_mask`, channel-major `[inter_channels][frames]`: the vocoder's input.
    pub z: Vec<f16>,
    /// The speaker embedding `[gin_channels]`.
    pub g: Vec<f16>,
    pub frames: usize,
}

/// Where the time of one `synthesize` went. The source runs on the CPU while the acoustic model
/// runs on the GPU, so the parts overlap and `total` is less than their sum.
#[derive(Clone, Copy, Debug, Default)]
pub struct Timing {
    /// Drawing the random values (seeded runs).
    pub noise: Duration,
    pub acoustic: Duration,
    pub source: Duration,
    pub vocoder: Duration,
    pub total: Duration,
}

pub struct Synthesis {
    pub audio: Vec<f32>,
    pub plan: CenterPlan,
    pub timing: Timing,
}

pub struct Synth {
    info: VoiceInfo,
    /// `emb_g.weight`, `[n_spk][gin_channels]`.
    speakers: Vec<f16>,
    acoustic: Session,
    vocoder: Session,
    sine: Option<SineGen>,
    vocoder_window: Option<usize>,
    steady: bool,
}

impl Synth {
    /// The voice's two networks: its template's graphs with the voice's weights put in.
    pub fn load(engine: &Engine, voice: &Voice) -> Result<Self> {
        let info = VoiceInfo::of(voice)?;
        let weights = |model: &ModelLayout| -> Result<Weights> {
            let bytes = model.fill(&voice.checkpoint).with_context(|| format!("filling {} with the voice", model.file))?;
            Ok(Weights { file_name: model.weights.clone(), bytes: bytes.into() })
        };
        let template = &voice.template;
        let acoustic = engine.session(&template.path(&template.acoustic), Some(&weights(&template.acoustic)?))?;
        let vocoder = engine.vocoder_session(&template.path(&template.vocoder), Some(&weights(&template.vocoder)?))?;
        let speakers = voice.checkpoint.tensor("emb_g.weight")?.to_f16()?;
        ensure!(speakers.len() == info.n_spk * info.gin_channels, "emb_g.weight has {} values for {} speakers", speakers.len(), info.n_spk);
        let sine = info.f0.then(|| SineGen::new(info.tgt_sr, info.upp));
        Ok(Self { info, speakers, acoustic, vocoder, sine, vocoder_window: Some(DEFAULT_VOCODER_WINDOW), steady: false })
    }

    /// Keep the networks' input shapes the same from chunk to chunk: ONNX Runtime's cuDNN
    /// convolutions rebuild their plans whenever a session's input shape differs from its previous
    /// run (here about 115 ms for the acoustic model and 90 ms for the vocoder), which takes of
    /// different lengths would pay every time. Chunks up to [`STEADY_ACOUSTIC_FRAMES`] are padded to
    /// it, with `lengths` still the real count, so the mask keeps the padding out of the real frames;
    /// a voice with a centre halo is vocoded in runs of [`STEADY_VOCODER_FRAMES`] own frames plus the
    /// halo, zero padded at the end of the chunk, the same audio up to rounding by the halo argument
    /// of [`vocode`](Self::vocode). Off, every run takes the chunk's own length (as RVC does).
    pub fn set_steady_shapes(&mut self, on: bool) {
        self.steady = on;
    }

    pub fn info(&self) -> &VoiceInfo {
        &self.info
    }

    /// The acoustic model. `noise` is `[inter_channels][frames]` standard normal values.
    pub fn acoustic(&mut self, cond: &Conditioning, noise: &[f32]) -> Result<Acoustic> {
        let info = &self.info;
        let t = cond.frames;
        ensure!(cond.phone.len() == t * info.phone_dim, "phone has {} values, expected {t} x {}", cond.phone.len(), info.phone_dim);
        ensure!(noise.len() == t * info.inter_channels, "noise has {} values, expected {} x {t}", noise.len(), info.inter_channels);
        let speaker = usize::try_from(cond.sid).ok().filter(|&s| s < info.n_spk);
        let speaker = speaker.with_context(|| format!("speaker id {} out of range (voice has {})", cond.sid, info.n_spk))?;
        let g = self.speakers[speaker * info.gin_channels..(speaker + 1) * info.gin_channels].to_vec();
        // the run's length: the chunk's own, or the steady length it is padded to (masked by `lengths`)
        let n = if self.steady && t < STEADY_ACOUSTIC_FRAMES { STEADY_ACOUSTIC_FRAMES } else { t };
        let half = |values: &[f32], len: usize| {
            let mut out: Vec<f16> = values.iter().map(|&x| f16::from_f32(x)).collect();
            out.resize(len, f16::ZERO);
            out
        };
        // channel-major noise: each channel padded on its own
        let noise: Vec<f16> = if n == t {
            half(noise, noise.len())
        } else {
            noise.chunks_exact(t).flat_map(|channel| half(channel, n)).collect()
        };
        let phone = Tensor::from_array(([1, n, info.phone_dim], half(cond.phone, n * info.phone_dim)))?;
        let lengths = Tensor::from_array(([1usize], vec![t as i64]))?;
        let noise = Tensor::from_array(([1, info.inter_channels, n], noise))?;
        let g_input = Tensor::from_array(([1, info.gin_channels, 1], g.clone()))?;
        let outputs = if info.f0 {
            let pitch = cond.pitch.context("this voice takes pitch")?;
            ensure!(pitch.len() == t, "pitch has {} frames, phone has {t}", pitch.len());
            let mut pitch = pitch.to_vec();
            pitch.resize(n, 1);
            let pitch = Tensor::from_array(([1, n], pitch))?;
            self.acoustic.run(ort::inputs!["phone" => phone, "lengths" => lengths, "pitch" => pitch, "noise" => noise, "g" => g_input])?
        } else {
            self.acoustic.run(ort::inputs!["phone" => phone, "lengths" => lengths, "noise" => noise, "g" => g_input])?
        };
        let (_, z) = outputs["z"].try_extract_tensor::<f16>()?;
        ensure!(z.len() == n * info.inter_channels, "acoustic model returned {} values for {n} frames", z.len());
        let z = if n == t { z.to_vec() } else { z.chunks_exact(n).flat_map(|channel| &channel[..t]).copied().collect() };
        Ok(Acoustic { z, g, frames: t })
    }

    /// The vocoder over the frames `plan` keeps, with the source samples that belong to them
    /// (`None` for voices without pitch), trimmed by `plan.trim_samples` on both ends.
    ///
    /// Past [`vocoder_window`](Self::set_vocoder_window) frames, a voice with a centre halo is
    /// vocoded in windows that overlap by the halo on each side, and only each window's own
    /// frames are kept: the halo bounds how far a cut reaches into the audio (the argument of
    /// Ultra's centre-only vocoding), so this is the same audio up to rounding, and the GPU memory
    /// stays that of one window however long the chunk (a 69 s chunk vocoded whole takes 6 GB).
    pub fn vocode(&mut self, z: &Acoustic, source: Option<&[f32]>, plan: CenterPlan) -> Result<Vec<f32>> {
        let (frames, skip, upp) = (z.frames, plan.skip_frames, self.info.upp);
        ensure!(2 * skip < frames, "centre plan skips {skip} frames from each end of {frames}");
        let kept = frames - 2 * skip;
        match (self.info.f0, source) {
            (true, Some(source)) => {
                ensure!(source.len() == kept * upp, "source has {} samples, the vocoder sees {}", source.len(), kept * upp)
            }
            (true, None) => bail!("this voice needs the sine source"),
            (false, _) => {}
        }
        let halo = self.info.center_halo.filter(|_| self.info.f0);
        let mut audio = Vec::with_capacity(kept * upp);
        if let (true, Some(h)) = (self.steady, halo) {
            // every run is `run` frames long: own frames [a, b) with at least the halo before and
            // after (zeros past the end of the chunk)
            let run = STEADY_VOCODER_FRAMES + 2 * h;
            let mut a = 0;
            while a < kept {
                let b = (a + STEADY_VOCODER_FRAMES).min(kept);
                let lo = a.saturating_sub(h);
                let hi = (lo + run).min(kept);
                let out = self.run_vocoder(z, skip + lo..skip + hi, source.map(|s| &s[lo * upp..hi * upp]), run)?;
                audio.extend(out[(a - lo) * upp..(b - lo) * upp].iter().map(|x| x.to_f32()));
                a = b;
            }
            return trim(audio, plan.trim_samples);
        }
        let windows = match (halo, self.vocoder_window) {
            (Some(_), Some(window)) if kept > window => kept.div_ceil(window),
            _ => 1,
        };
        for w in 0..windows {
            // own frames [a, b), vocoded with the halo [lo, hi)
            let (a, b) = (kept * w / windows, kept * (w + 1) / windows);
            let h = halo.unwrap_or(0);
            let (lo, hi) = (a.saturating_sub(h), (b + h).min(kept));
            let out = self.run_vocoder(z, skip + lo..skip + hi, source.map(|s| &s[lo * upp..hi * upp]), hi - lo)?;
            audio.extend(out[(a - lo) * upp..(b - lo) * upp].iter().map(|x| x.to_f32()));
        }
        trim(audio, plan.trim_samples)
    }

    /// Longest stretch, in frames, vocoded in one run (`None`: no limit). See [`vocode`](Self::vocode).
    pub fn set_vocoder_window(&mut self, frames: Option<usize>) {
        self.vocoder_window = frames.filter(|&f| f > 0);
    }

    /// One vocoder run over the acoustic frames `frames`, with their source samples, zero padded
    /// to `len` frames (at least as many).
    fn run_vocoder(&mut self, z: &Acoustic, frames: std::ops::Range<usize>, source: Option<&[f32]>, len: usize) -> Result<Vec<f16>> {
        let info = &self.info;
        ensure!(len >= frames.len(), "a vocoder run of {len} frames cannot hold {}", frames.len());
        let mut x = Vec::with_capacity(info.inter_channels * len);
        for channel in z.z.chunks_exact(z.frames) {
            x.extend_from_slice(&channel[frames.clone()]);
            x.resize(x.len() + len - frames.len(), f16::ZERO);
        }
        let x = Tensor::from_array(([1, info.inter_channels, len], x))?;
        let g = Tensor::from_array(([1, info.gin_channels, 1], z.g.clone()))?;
        let outputs = match source {
            Some(source) => {
                // SourceModuleHnNSF rounds the source to the vocoder's precision before l_linear
                let mut sine: Vec<f16> = source.iter().map(|&x| f16::from_f32(x)).collect();
                sine.resize(len * info.upp, f16::ZERO);
                let sine = Tensor::from_array(([1, sine.len(), 1], sine))?;
                self.vocoder.run(ort::inputs!["x" => x, "sine" => sine, "g" => g])?
            }
            None => self.vocoder.run(ort::inputs!["x" => x, "g" => g])?,
        };
        let (_, audio) = outputs[0].try_extract_tensor::<f16>()?;
        ensure!(audio.len() == len * info.upp, "vocoder returned {} samples for {len} frames", audio.len());
        Ok(audio.to_vec())
    }

    /// Source samples the vocoder needs under `plan`: those from `plan.skipped_samples()` to the last
    /// minus as many. `noise` is one value per sample of that window.
    pub fn source(&self, pitchf: &[f32], plan: CenterPlan, noise: &[f32]) -> Result<Vec<f32>> {
        let sine = self.sine.as_ref().context("this voice has no sine source")?;
        let first = plan.skipped_samples(self.info.upp);
        ensure!(first + noise.len() <= pitchf.len() * self.info.upp, "source window runs past the end of pitchf");
        Ok(sine.generate_window(pitchf, first, noise))
    }

    /// One chunk end to end. `pad` is RVC's `t_pad_tgt` (samples at the voice's rate dropped from
    /// each end of the result; 0 keeps everything).
    pub fn synthesize(&mut self, cond: &Conditioning, pad: usize, noise: Noise) -> Result<Synthesis> {
        let start = Instant::now();
        let (f0, inter, upp, halo) = (self.info.f0, self.info.inter_channels, self.info.upp, self.info.center_halo);
        let frames = cond.frames;
        let plan = center_plan(frames, upp, pad, halo);
        let first = plan.skipped_samples(upp);
        let window = frames * upp - 2 * first;
        let t = Instant::now();
        let (acoustic_noise, mut source_noise) = match noise {
            Noise::Injected { acoustic, source } => {
                let source = if f0 {
                    ensure!(source.len() == frames * upp, "source noise has {} samples, expected {}", source.len(), frames * upp);
                    Some(source[first..first + window].to_vec())
                } else {
                    None
                };
                (acoustic.to_vec(), source)
            }
            Noise::Seeded(rng) => {
                let acoustic = rng.normal_f32(inter * frames);
                (acoustic, f0.then(|| rng.normal_f32(window)))
            }
        };
        let noise_time = t.elapsed();
        // The source needs only pitchf and its noise, not the acoustic model: compute it on the CPU
        // while the GPU runs the acoustic model.
        let sine_gen = self.sine;
        let pitchf = cond.pitchf;
        let (z, source, mut timing) = std::thread::scope(|scope| -> Result<_> {
            let source = source_noise.take().map(|noise| {
                let pitchf = pitchf.context("this voice takes pitchf");
                scope.spawn(move || -> Result<_> {
                    let t = Instant::now();
                    let sine = sine_gen.context("this voice has no sine source")?;
                    let source = sine.generate_window(pitchf?, first, &noise);
                    Ok((source, t.elapsed()))
                })
            });
            let t = Instant::now();
            let z = self.acoustic(cond, &acoustic_noise)?;
            let mut timing = Timing { acoustic: t.elapsed(), ..Timing::default() };
            let source = match source {
                Some(handle) => {
                    let (source, took) = handle.join().map_err(|_| anyhow::anyhow!("source thread panicked"))??;
                    timing.source = took;
                    Some(source)
                }
                None => None,
            };
            Ok((z, source, timing))
        })?;

        timing.noise = noise_time;
        let t = Instant::now();
        let audio = self.vocode(&z, source.as_deref(), plan)?;
        timing.vocoder = t.elapsed();
        timing.total = start.elapsed();
        Ok(Synthesis { audio, plan, timing })
    }
}

/// `audio` without `trim` samples at each end.
fn trim(mut audio: Vec<f32>, trim: usize) -> Result<Vec<f32>> {
    ensure!(audio.len() > 2 * trim, "the margins ({trim} samples each side) leave nothing of {} samples", audio.len());
    audio.truncate(audio.len() - trim);
    audio.drain(..trim);
    Ok(audio)
}
