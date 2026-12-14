# Changelog

RVC-Ultra follows [semantic versioning](https://semver.org/): a patch release never changes output beyond
official RVC's own run-to-run variation, a minor release adds speedups or switches, a major release moves to a
new official RVC base or adds a new engine.

## 2.1.0 · 2026-12-14 · Rust 版载入提速 / faster loading in the Rust engine

Same output as 2.0.0: with a fixed seed, `rvc convert` writes byte-identical files, and all 38 `.pth` voices
and 34 `.index` files of a test library load to identical digests.

- `.index` files are streamed instead of read whole, and conversion searches the stored vectors in place
  instead of keeping a reconstructed copy: the largest test index (556 MB) loads in 181 ms instead of 628 ms
  with peak memory 564 MB instead of 1118 MB; the whole library's indexes 3.6 s instead of 6.5 s.
- `.pth` voices: weight-norm folding converts FP16 rows in bulk, and the template is filled in parallel
  along tensor boundaries: 57 ms instead of 146 ms for a typical voice; the whole library 3.3 s instead of
  6.6 s. The template folder for a voice's version, rate and pitch is found directly.
- The faiss reader checks lengths before allocating, rejects truncated files and duplicate ids, and limits
  nesting.
- `rvc serve`: `buildIndex` builds a FAISS-compatible `.index` (Flat for short takes, IVFFlat otherwise)
  from reference recordings with the voice's encoder; analysis is cached; a voice is warmed up once.
- `rvc live-serve`: input and output noise gates, a second output for headphone monitoring, and recording to
  WAV, all on the converter thread.
- `crates/rvc-clean`: a resident cleanup service for front ends (DeepFilterNet denoising, vocal
  separation), JSON lines like `serve`. Its models are not included.

## 2.0.0 · 2026-12-14 · Rust 重写版 / Rust rewrite

A second engine: `rust/`, offline conversion and real-time voice changing rewritten in Rust. The Python
RVC-Ultra is unchanged from 1.1.0 and stays the way to train.

- `rvc.exe` (about 5 MB) reads official `.pth` voices and `.index` files without Python or PyTorch. HuBERT,
  RMVPE, the synthesizer and the vocoder run as ONNX models through ONNX Runtime (CUDA; DirectML and CPU
  also run); every other step follows RVC-Ultra's Python: decoding, the high-pass filter, split points,
  pitch post-processing, faiss index search, the NSF sine source, chunk joining, loudness mixing, 24-bit WAV.
- `rvc convert` (files), `rvc live` (microphone to headphones), `rvc serve` and `rvc live-serve` (resident
  engines speaking JSON lines, for front ends).
- RMVPE split in two: the convolutions stay on the GPU, the BiGRU recurrence runs on the CPU (AVX2), where
  its 12 000 sequential steps for 120 s of audio are cheaper.
- Voices are loaded into 12 voice-free synthesizer templates (`rust/templates`, random weights), with
  weight norm folded in the same order and precision as PyTorch.
- Checked against RVC-Ultra stage by stage (`rvc-golden`, 4 real recordings): given Ultra's random noise and
  pitch, the output is 3–6% of Ultra's own run-to-run log-mel distance away from Ultra's; with its own noise
  it is as far from Ultra as Ultra is from itself (ratio 0.97–1.05).
- Release asset `RVC-Ultra-2.0.0-rust-windows-x64.zip`: `rvc.exe`, ONNX Runtime 1.26 GPU, FP16 ONNX
  HuBERT v1/v2 and split RMVPE converted from RVC's official weights, the templates. CUDA 12 and cuDNN 9 come
  from an RVC runtime's PyTorch.

Measured on an RTX 5060 Laptop GPU (8 GB), RVC's example voice with its index, two interleaved rounds: a 120 s
take 2.41 s (Python Ultra 3.81 s), a 5 s take 0.12 s (official 0.72 s, Python Ultra 0.59 s), cold start to the
first 5 s file 3.5 s (official 12.4 s, Python Ultra 11.2 s). Data in `docs/ultra/data/rust.json`, chart
`docs/ultra/rust-engine.png`.

## 1.1.0 · 2026-12-11

Training learns the same weights as official, bit for bit, with less work per step
(`tools/ultra_train_bench.py --verify`: 725 of 725 tensors at 40k and 48k over 16 steps in which the
generator updated 7 times and the discriminator 14; the logged values are the same). `RVC_ULTRA=0` restores
the official step.

- Log-only measurements: official RVC measures every parameter's gradient size and every discriminator loss
  on every step, waiting for the GPU after each number (743 waits a step for a v2 model), although the
  numbers only feed the log written once every `log_interval` steps. Ultra measures them, with the same
  official code, only on the steps that write the log.
- Unused discriminator gradients: the generator step's backward pass no longer fills in gradients for the
  discriminator's own weights, which official computes and never reads (the discriminator has already
  stepped, and its gradients are cleared before its next backward pass). Kept as official under
  multi-GPU (DDP) training.
- CUDA graphs for the discriminator: its input size never changes, so after the first step its forward and
  backward passes are recorded once and replayed. The capture keeps autocast's weight-cast cache on, as the
  ordinary step has it, so the numbers are unchanged. Recorded only when the GPU has the memory to spare;
  peak memory stays about the same as official. `RVC_ULTRA_TRAIN_GRAPH=0` turns only this off.
- `tools/ultra_train_bench.py`: verify mode (counts the steps on which each network really changed, since
  fp16 loss scaling skips the first updates), and step timing with official and Ultra steps alternating in
  one process.

Measured on an RTX 5060 Laptop GPU (8 GB), v2, batch 4, fp16: a training step ×1.36 at 40k and ×1.32 at 48k;
`train/train.py` from scratch, epochs 2–12, ×1.33. Peak GPU memory 3.50 GiB against official's 3.61 at batch 4,
5.07 against 5.04 at batch 8.

## 1.0.0 · 2026-12-11

First release, based on official RVC WebUI `4338f12c3c` (2026-07-23).

- Offline conversion runs without CUDA Graph, so a take of a new length no longer pays a fresh capture and
  captures no longer pile up in VRAM (`RVC_ULTRA_CUDA_GRAPH=1` keeps official behaviour).
- Synthesizer: dense relative-attention layout. Vocoder: channels-last FP16 convolutions, only the kept centre
  of each chunk is vocoded.
- RMVPE: tiled inference with fixed BatchNorm statistics, pitch decoded from a compact salience map.
- HuBERT: v1 voices run only the layers they use.
- CUDA buffers reused across the chunks of one file; a take's pitch and content analysis reused when it is
  converted again.
- Rust kernels for index mixing and split points (`native/`), with a NumPy fallback.
- `RVC_ULTRA=0` turns everything off; every switch can be overridden by its environment variable.
- `tools/ultra_bench.py`, `tools/ultra_stages.py` and the benchmark sheet in `docs/ultra/`.

Measured on an RTX 5060 Laptop GPU (8 GB): vs official defaults, open-and-convert a 5 s and a 60 s take ×2.97,
a 60 s take of a new length ×5.25; vs official with CUDA Graph off, 60 s clips ×1.30, synthesis ×1.63–2.70,
re-export with a new pitch ×2.0–3.7. Output matches official within its own run-to-run variation.
