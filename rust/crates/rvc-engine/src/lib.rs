//! RVC's networks through ONNX Runtime. Each model wraps one session and does
//! only the work that has to run on the network; the signal processing around
//! it lives in `rvc-core`.

pub mod convert;
pub mod engine;
pub mod hubert;
pub mod rmvpe;
pub mod synth;
pub mod voice;

pub use engine::{Device, Engine};
