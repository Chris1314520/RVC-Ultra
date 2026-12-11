# Changelog

RVC-Ultra follows [semantic versioning](https://semver.org/): a patch release never changes output beyond
official RVC's own run-to-run variation, a minor release adds speedups or switches, a major release moves to a
new official RVC base.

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
