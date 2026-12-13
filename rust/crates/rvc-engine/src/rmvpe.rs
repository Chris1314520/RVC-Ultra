//! Pitch (f0) with RMVPE, as RVC computes it in `infer/rmvpe.py`: log-mel in Rust,
//! the U-Net + BiGRU network through ONNX Runtime, the peak decoding in Rust.
//! RVC pads the frame count to a multiple of 32 with zeros and keeps only the
//! original frames of the network's output; so does this.
//!
//! Two kinds of model file work:
//! - the whole network (`tools/py/export_fp16.py`): one output, the salience;
//! - the split network (`tools/py/export_rmvpe_split.py`), recognised by its `gates` output: the
//!   GPU runs everything up to the BiGRU's input gates, and the recurrence and the last linear
//!   layer run on the CPU (`rvc_core::gru`), with the weights the file gives as its other outputs.
//!   On the GPU the recurrence is a chain of one small product per frame: 1 s of the 1.03 s
//!   RMVPE takes on 120 s of audio.

use crate::engine::{Engine, takes_half};
use anyhow::{Context, Result, ensure};
use half::f16;
use ort::{
    session::{RunOptions, Session, SessionOutputs},
    value::Tensor,
};
use rvc_core::{
    gru::{self, BiGru, LinearSigmoid},
    mel, pitch as decode,
};
use std::{
    path::Path,
    time::{Duration, Instant},
};

/// The steady length [`Rmvpe::set_steady_frames`] is usually given: files up to 20.48 s with RVC's
/// 6 s of padding (14.48 s of audio).
pub const STEADY_FRAMES: usize = 2048;

pub struct Rmvpe {
    mel: mel::MelExtractor,
    session: Session,
    half: bool,
    release: Option<RunOptions>,
    /// `Some` for the split network; its CPU half is read from the first run's outputs.
    split: Option<Option<CpuHalf>>,
    /// See [`set_steady_frames`](Self::set_steady_frames).
    steady: Option<usize>,
    /// Where the last [`extract`](Self::extract) spent its time.
    pub timing: PitchTiming,
}

/// The part of the split network that runs on the CPU.
struct CpuHalf {
    gru: BiGru,
    fc: LinearSigmoid,
}

/// The parts of one pitch extraction. `network` is the ONNX Runtime run; `cpu` is the split
/// network's CPU half (zero for the whole network).
#[derive(Clone, Copy, Debug, Default)]
pub struct PitchTiming {
    pub mel: Duration,
    pub network: Duration,
    pub cpu: Duration,
    pub decode: Duration,
}

impl Rmvpe {
    pub fn load(engine: &Engine, model: &Path) -> Result<Self> {
        let session = engine.analysis_session(model)?;
        let half = takes_half(&session);
        let split = session.outputs().iter().any(|o| o.name() == "gates").then_some(None);
        Ok(Self {
            mel: mel::MelExtractor::new(),
            session,
            half,
            release: engine.releasing_run_options()?,
            split,
            steady: None,
            timing: PitchTiming::default(),
        })
    }

    /// Run the split network's GPU half on at least `frames` frames (zeros past RVC's own padding),
    /// so that every shorter file is one input shape. ONNX Runtime's cuDNN convolutions rebuild
    /// their plans whenever the input shape differs from the previous run's (about 200 ms for the
    /// U-Net here), and files of different lengths alternate shapes every time. The recurrence
    /// still runs over RVC's padding only. The extra zeros change the U-Net's last few frames,
    /// inside the 3 s of reflection RVC adds at each end, and the backward recurrence carries that
    /// faintly further in: on the golden 5 s takes one frame 0.2 s before the end flips voicing
    /// (as a different padding length would in RVC), and the converted audio measures the same.
    /// No effect on the whole network, whose recurrence would see the zeros.
    pub fn set_steady_frames(&mut self, frames: Option<usize>) {
        self.steady = frames;
    }

    /// Whether this is the split network (the BiGRU on the CPU).
    pub fn is_split(&self) -> bool {
        self.split.is_some()
    }

    /// f0 in Hz for every 10 ms frame of 16 kHz audio, 0 where unvoiced.
    pub fn extract(&mut self, audio: &[f32]) -> Result<Vec<f64>> {
        let (f0, timing) = self.start(audio)?.finish()?;
        self.timing = timing;
        Ok(f0)
    }

    /// Keep the GPU memory between runs instead of handing it back after each one: for realtime
    /// conversion, where every block has the same size.
    pub fn keep_memory(&mut self) {
        self.release = None;
    }

    /// The GPU part of [`extract`](Self::extract): the log-mel and the network run. The rest
    /// ([`PendingPitch::finish`]: for the split network the BiGRU, then the decoding) needs only
    /// the CPU and can run on another thread while the GPU does other work.
    pub fn start(&mut self, audio: &[f32]) -> Result<PendingPitch<'_>> {
        let t = Instant::now();
        let mel = self.mel.log_mel(audio, self.half);
        let mut timing = PitchTiming { mel: t.elapsed(), ..PitchTiming::default() };
        let frames = mel.frames;
        let padded = frames.div_ceil(32) * 32;
        let run = match self.steady {
            Some(steady) if self.split.is_some() && padded < steady => steady.div_ceil(32) * 32,
            _ => padded,
        };
        let mut input = vec![0.0f32; mel::N_MELS * run];
        for (row, src) in input.chunks_exact_mut(run).zip(mel.data.chunks_exact(frames)) {
            row[..frames].copy_from_slice(src);
        }
        let shape = [1usize, mel::N_MELS, run];
        let t = Instant::now();
        let inputs = if self.half {
            ort::inputs![Tensor::from_array((shape, input.iter().map(|&x| f16::from_f32(x)).collect::<Vec<_>>()))?]
        } else {
            ort::inputs![Tensor::from_array((shape, input))?]
        };
        let outputs = match &self.release {
            Some(options) => self.session.run_with_options(inputs, options)?,
            None => self.session.run(inputs)?,
        };
        let keep = frames * decode::N_CLASSES;
        let Some(cpu) = self.split.as_mut() else {
            let salience = if self.half {
                let (_, data) = outputs[0].try_extract_tensor::<f16>()?;
                data[..keep].iter().map(|x| x.to_f32()).collect()
            } else {
                let (_, data) = outputs[0].try_extract_tensor::<f32>()?;
                data[..keep].to_vec()
            };
            timing.network = t.elapsed();
            return Ok(PendingPitch { work: Work::Salience(salience), timing });
        };
        if cpu.is_none() {
            *cpu = Some(CpuHalf::from_outputs(&outputs)?);
        }
        let (_, gates) = outputs["gates"].try_extract_tensor::<f32>()?;
        let row = 2 * 3 * gru::HIDDEN;
        ensure!(gates.len() == run * row, "gates have {} values for {run} frames", gates.len());
        let gates = gates[..padded * row].to_vec();
        drop(outputs);
        timing.network = t.elapsed();
        let cpu = cpu.as_ref().expect("set above");
        Ok(PendingPitch { work: Work::Gates { gates, padded, frames, cpu, half: self.half }, timing })
    }
}

/// A pitch extraction whose GPU part is done ([`Rmvpe::start`]).
pub struct PendingPitch<'a> {
    work: Work<'a>,
    timing: PitchTiming,
}

enum Work<'a> {
    /// The whole network gave the salience.
    Salience(Vec<f32>),
    /// The split network gave the BiGRU's input gates for every padded frame.
    Gates { gates: Vec<f32>, padded: usize, frames: usize, cpu: &'a CpuHalf, half: bool },
}

impl PendingPitch<'_> {
    /// The CPU part: f0 in Hz per frame, 0 where unvoiced, and where the whole extraction spent
    /// its time.
    pub fn finish(self) -> Result<(Vec<f64>, PitchTiming)> {
        let mut timing = self.timing;
        let salience = match self.work {
            Work::Salience(salience) => salience,
            Work::Gates { gates, padded, frames, cpu, half } => {
                let t = Instant::now();
                // Every frame of the padded input goes through the recurrence, as in the whole
                // network (the backward direction starts from the last padded frame); only the
                // first are kept.
                let states = cpu.gru.run(&gates, padded, half)?;
                drop(gates);
                let salience = cpu.fc.run(&states[..frames * gru::OUTPUT], half)?;
                ensure!(salience.len() == frames * decode::N_CLASSES, "the linear layer gives {} values per frame, expected {}", salience.len() / frames, decode::N_CLASSES);
                timing.cpu = t.elapsed();
                salience
            }
        };
        let t = Instant::now();
        let f0 = decode::f0_from_salience(&salience, decode::THRESHOLD);
        timing.decode = t.elapsed();
        Ok((f0, timing))
    }
}

impl CpuHalf {
    fn from_outputs(outputs: &SessionOutputs) -> Result<Self> {
        let get = |name: &str| -> Result<&[f32]> {
            let value = outputs.get(name).with_context(|| format!("split RMVPE has no output {name}"))?;
            Ok(value.try_extract_tensor::<f32>()?.1)
        };
        Ok(Self { gru: BiGru::new(get("w_hh")?, get("b_hh")?)?, fc: LinearSigmoid::new(get("fc_w")?, get("fc_b")?)? })
    }
}
