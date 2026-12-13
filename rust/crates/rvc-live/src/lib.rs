//! Real-time voice conversion: microphone in, converted voice out.
//!
//! The audio path is RVC-Ultra's `realtime_gui.py` (`audio_callback`) with the model side of
//! `infer/rtrvc.py`, block by block:
//!
//! ```text
//! block --gate--> rolling input (the voice's past) --16 kHz--> rolling 16 kHz buffer
//!   model: HuBERT over the whole buffer, index on its tail, RMVPE over the newest part into a
//!          pitch cache, synthesizer for the last block + crossfade + search only
//!   --> device rate --loudness mix--> SOLA crossfade --> one block out
//! ```
//!
//! [`processor::Processor`] is that path for one block; [`stream`] feeds it from the sound card
//! and [`simulate`] from a file, so a file run measures exactly what the microphone run does.
//!
//! | module | mirrors |
//! |---|---|
//! | [`layout`] | the frame counts `start_vc` derives from block / crossfade / extra time |
//! | [`gate`] | the response threshold (`threhold`) |
//! | [`resample`] | the two resamplers of `audio_callback` and where their output is placed |
//! | [`pitch`] | `cache_pitch` / `cache_pitchf` and `get_f0_post` |
//! | [`model`] | `rtrvc.RVC.infer` |
//! | [`envelope`] | `rms_mix_rate` |
//! | [`sola`] | the SOLA crossfade (from DDSP-SVC) |
//! | [`ring`] | the queues between the sound card threads and the converting thread |

pub mod envelope;
pub mod gate;
pub mod layout;
pub mod model;
pub mod pitch;
pub mod processor;
pub mod resample;
pub mod ring;
pub mod simulate;
pub mod sola;
pub mod stream;
