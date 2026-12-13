//! RVC's signal processing in Rust, mirroring RVC-Ultra's Python step by step.
//! Nothing here touches the GPU or an ML runtime, so every function can be
//! tested against the Python reference on any machine.

pub mod audio;
pub mod chunk;
pub mod faiss;
pub mod features;
pub mod filter;
pub mod fp16;
pub mod gru;
pub mod index;
pub mod mel;
pub mod noise;
pub mod par;
pub mod pitch;
pub mod post;
pub mod sine;
