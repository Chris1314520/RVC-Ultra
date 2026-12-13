//! ONNX Runtime set-up shared by every model: which runtime library, which device,
//! and how cuDNN picks convolution kernels.

use anyhow::{Result, bail};
use ort::{
    environment::Environment,
    ep,
    session::{RunOptions, Session},
    value::TensorElementType,
};
use std::{path::Path, sync::Arc};

/// The weights file a template model names (see `rvc_voice::template`), built in memory: the
/// session reads the initializers' external data from these bytes instead of from disk.
#[derive(Clone)]
pub struct Weights {
    pub file_name: String,
    pub bytes: Arc<[u8]>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Device {
    Cuda,
    DirectMl,
    Cpu,
}

impl Device {
    pub fn parse(name: &str) -> Result<Self> {
        Ok(match name {
            "cuda" => Self::Cuda,
            "dml" => Self::DirectMl,
            "cpu" => Self::Cpu,
            other => bail!("unknown device {other:?} (cuda, dml, cpu)"),
        })
    }
}

/// How cuDNN picks a convolution kernel on CUDA (see ort's `ConvAlgorithmSearch`).
pub fn conv_search(name: &str) -> Result<ep::cuda::ConvAlgorithmSearch> {
    Ok(match name {
        "heuristic" => ep::cuda::ConvAlgorithmSearch::Heuristic,
        "exhaustive" => ep::cuda::ConvAlgorithmSearch::Exhaustive,
        "default" => ep::cuda::ConvAlgorithmSearch::Default,
        other => bail!("unknown conv search {other:?} (heuristic, exhaustive, default)"),
    })
}

pub struct Engine {
    env: Environment,
    device: Device,
    search: ep::cuda::ConvAlgorithmSearch,
}

impl Engine {
    /// `runtime` is the onnxruntime library to load (onnxruntime.dll on Windows).
    pub fn new(runtime: &Path, device: Device, search: ep::cuda::ConvAlgorithmSearch) -> Result<Self> {
        let env = ort::init_from(runtime)?.build()?;
        Ok(Self { env, device, search })
    }

    pub fn session(&self, model: &Path, weights: Option<&Weights>) -> Result<Session> {
        self.build(model, weights, Tuning::default())
    }

    /// For models that run once per file on the whole audio (RMVPE, HuBERT): the CUDA arena grows
    /// by what is asked for instead of doubling, and [`releasing_run_options`](Self::releasing_run_options)
    /// gives it back after each run. Every session has its own arena; with doubling, RMVPE, HuBERT
    /// and a voice do not fit on an 8 GB card for a long file and the driver starts paging (40 s
    /// instead of 4 s for 120 s of audio). The synthesizer keeps doubling: it runs once per chunk,
    /// and growing by what is asked for makes its vocoder 50% slower.
    pub fn analysis_session(&self, model: &Path) -> Result<Session> {
        self.build(model, None, Tuning { frugal_arena: true, ..Tuning::default() })
    }

    /// Like [`session`](Self::session), for the convolution-heavy vocoder: on CUDA, 1-D convolutions
    /// run as 2-D ones with a height of 1 (`conv1d_pad_to_nc1d`, 12% faster here) in channels-last
    /// layout (`prefer_nhwc`, a further 25% on ONNX Runtime 1.20 or later, which is what put the
    /// vocoder ahead of RVC-Ultra's). Older runtimes reject `prefer_nhwc`; the session is then built
    /// again without it.
    pub fn vocoder_session(&self, model: &Path, weights: Option<&Weights>) -> Result<Session> {
        let tuning = Tuning { conv1d_pad_to_nc1d: true, prefer_nhwc: true, ..Tuning::default() };
        match self.build(model, weights, tuning) {
            Ok(session) => Ok(session),
            Err(_) if self.device == Device::Cuda => self.build(model, weights, Tuning { prefer_nhwc: false, ..tuning }),
            Err(err) => Err(err),
        }
    }

    /// Run options that hand the CUDA arena's unused memory back to the device after each run, for
    /// models that run once per file on the whole audio (RMVPE, HuBERT): their peak would otherwise
    /// stay reserved while the synthesizer needs it. `None` off CUDA.
    pub fn releasing_run_options(&self) -> Result<Option<RunOptions>> {
        if self.device != Device::Cuda {
            return Ok(None);
        }
        let mut options = RunOptions::new()?;
        options.set("memory.enable_memory_arena_shrinkage", "gpu:0")?;
        Ok(Some(options))
    }

    fn build(&self, model: &Path, weights: Option<&Weights>, tuning: Tuning) -> Result<Session> {
        let provider = match self.device {
            Device::Cuda => Some(
                ep::CUDA::default()
                    .with_device_id(0)
                    .with_conv1d_pad_to_nc1d(tuning.conv1d_pad_to_nc1d)
                    .with_prefer_nhwc(tuning.prefer_nhwc)
                    .with_arena_extend_strategy(if tuning.frugal_arena {
                        ep::ArenaExtendStrategy::SameAsRequested
                    } else {
                        ep::ArenaExtendStrategy::NextPowerOfTwo
                    })
                    // Every new audio length is a new input shape: an exhaustive cuDNN
                    // search runs again for each, which slows the first run of a new length.
                    .with_conv_algorithm_search(self.search.clone())
                    .build(),
            ),
            Device::DirectMl => Some(ep::DirectML::default().build()),
            Device::Cpu => None,
        };
        let builder = Session::builder(&self.env)?;
        let builder = match provider {
            Some(provider) => builder
                .with_execution_providers([provider.error_on_failure()])
                .map_err(ort::Error::<()>::from)?,
            None => builder,
        };
        let mut builder = match weights {
            Some(w) => builder
                .with_external_initializer_file_in_memory(&w.file_name, w.bytes.clone())
                .map_err(ort::Error::<()>::from)?,
            None => builder,
        };
        Ok(builder.commit_from_file(model)?)
    }
}

/// CUDA options of one session.
#[derive(Clone, Copy, Default)]
struct Tuning {
    conv1d_pad_to_nc1d: bool,
    prefer_nhwc: bool,
    frugal_arena: bool,
}

/// Whether the model takes FP16 input (it was exported in half precision).
pub fn takes_half(session: &Session) -> bool {
    session.inputs()[0].dtype().tensor_type() == Some(TensorElementType::Float16)
}
