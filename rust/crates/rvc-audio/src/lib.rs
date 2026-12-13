//! Audio file IO and sample-rate conversion for the RVC rewrite, pure CPU.
//!
//! | module | mirrors |
//! |---|---|
//! | [`decode`] | `torchaudio.load` / `_decode_audio_ffmpeg` in `infer/audio.py` (symphonia, ffmpeg fallback) |
//! | [`resample`] | `torchaudio.transforms.Resample` as `_resample_tensor_gpu` uses it (fp32 and Ultra's fp16 CUDA path) |
//! | [`mix`] | the channel mean in `_resample_tensor_gpu` / `_format_audio_tensor` |
//! | [`level`] | peak 0.95 on input (`vc_single`), peak 0.99 and int16 / float output (`Pipeline.pipeline`) |
//! | [`wav`] | `soundfile.write(..., subtype="PCM_24" | "PCM_16" | "FLOAT")` |
//! | [`load`] | `load_audio(path, sr)` end to end |

pub mod buffer;
pub mod decode;
pub mod fp16;
pub mod level;
pub mod load;
pub mod mix;
pub mod resample;
pub mod wav;

pub use buffer::AudioBuffer;
pub use decode::{Backend, Decoded, Ffmpeg, decode as decode_file};
pub use load::{LoadOptions, Loaded, load_for_conversion, load_mono, resample_audio};
pub use resample::{Precision, Resampler, resample as resample_channel};
pub use wav::{WavFormat, encode_wav, encode_wav_i16, write_wav, write_wav_i16};
