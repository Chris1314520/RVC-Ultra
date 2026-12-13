# Notice

RVC-Ultra is an unofficial modification of
[Retrieval-based-Voice-Conversion-WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI)
by the RVC Project, imported unchanged at commit `4338f12c3c` (2026-07-23) as the first commit of this repository.
It is not affiliated with or endorsed by the RVC Project.

The original code and its third-party licences remain under their terms (see `LICENSE` and
`MIT协议暨相关引用库协议`). RVC-Ultra's changes are released under the same MIT licence.

Changed official files: `infer/hubert.py`, `infer/rmvpe.py`, `infer/rtrvc.py`, `infer/module/attentions.py`,
`infer/module/models.py`, `infer/vc/pipeline.py`, `infer/vc/modules.py`, `train/train.py`, `train/losses.py`.
Added: `infer/ultra.py`, `infer/rmvpe_native_stats.py`, `infer/module/center_halo.py`,
`infer/module/vocoder_cuda.py`, `infer/vc/analysis_cache.py`, `infer/vc/native_accel.py`,
`infer/vc/rvc_studio_kernels.dll` (built from `native/rvc-studio-kernels`), `native/`, `train/ultra_train.py`,
`train/ultra_graphs.py`, `tools/ultra_*.py`, `docs/ultra/`.

`rust/` (added in 2.0.0) is a new implementation in Rust of RVC-Ultra's conversion, written for this
repository and released under the same MIT licence; its third-party crates keep their own licences (see
`rust/Cargo.lock`). It loads Microsoft's ONNX Runtime (MIT) at run time; the repository does not include it.
The release asset bundles ONNX Runtime 1.26 with its licence, and ONNX conversions of RVC's official HuBERT and
RMVPE weights (unchanged values, MIT as distributed with RVC). `rust/templates` holds network structures with
random weights, no voice.

Authors of the RVC-Ultra changes: Chris1314520 and Claude (Anthropic).

This repository contains no model weights, runtimes or voice models.
