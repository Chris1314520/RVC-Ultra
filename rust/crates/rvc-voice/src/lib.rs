//! RVC voices without Python: [`Checkpoint::read`] opens a `.pth` file (the zip of `torch.save`,
//! its pickle and its tensors), [`Architecture::of`] reads the synthesizer's shape from it, and
//! [`Template::find`] picks the voice-free networks it is loaded into. The pickle is interpreted,
//! never executed. No GPU.

pub mod architecture;
pub mod checkpoint;
pub mod pickle;
pub mod template;
pub mod zip;

pub use architecture::Architecture;
pub use checkpoint::{Checkpoint, DType, Tensor, fold_weight_norm};
pub use template::{ModelLayout, Slot, SlotType, Template, Voice};
