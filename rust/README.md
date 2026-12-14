# RVC-Ultra · Rust rewrite (`rvc.exe`)

[中文](#中文) · [English](#english) · [Benchmark](../docs/ultra/BENCHMARK.md#6-rust-重写版--the-rust-rewrite)

<img src="../docs/ultra/rust-engine.png" width="100%">

---

## 中文

### 它是什么

RVC 离线换声和实时变声的 Rust 重写版：一个约 5 MB 的 `rvc.exe`，不用装 Python 和 PyTorch，直接读官方 `.pth` 音色和 `.index` 索引。

- 神经网络（HuBERT、RMVPE、合成器、声码器）导出成 ONNX，经 ONNX Runtime 在显卡上跑。
- 其余部分全部用 Rust 照着 RVC-Ultra 的 Python 一步一步写：读音频（WAV、FLAC、MP3、M4A、OGG 等）、高通滤波、切分点、音高后处理、读 faiss 索引和检索、NSF 正弦源、分块拼接、响度混合、24 位写出。
- 每个环节都和 RVC-Ultra 的真实输出对照过（`crates/rvc-golden`）。
- 训练不在这里，继续用 Python 版 RVC-Ultra：练出的模型和官方逐位相同这件事，只有 PyTorch 能保证。

### 快多少

RTX 5060 Laptop 8 GB，2026-12-14。官方示例音色 `youzhanv2-xi` 加它的索引，三种引擎同一段音频，两轮交替跑。

| | 官方 RVC | RVC-Ultra（Python） | RVC-Ultra（Rust） |
|---|---:|---:|---:|
| 120 秒录音（程序已打开） | — | 3.81 s | **2.41 s**（比 Python 版 ×1.6） |
| 5 秒录音（程序已打开） | 0.72 s | 0.59 s | **0.12 s**（比官方 ×5.8） |
| 冷启动：开程序到转完第一段 5 秒 | 12.4 s | 11.2 s | **3.5 s**（比官方 ×3.6） |

- 官方 RVC 转 120 秒录音时，8 GB 显存放不下，会溢出到内存，所以那一格没有测。
- Rust 计的时间包括读文件和写文件，Python 两种只计读文件和转换，对 Rust 更严格。
- 数据见 [`docs/ultra/data/rust.json`](../docs/ultra/data/rust.json)。

### 声音

和 RVC-Ultra 逐段对照（4 段真实录音）：

- **给它 Ultra 同样的随机噪声和音高时**：整条输出和 Ultra 的 log-mel 差，只有 Ultra 自己跑两次之差的 3–6%。
- **用它自己的随机噪声时**：和 Ultra 的距离，与 Ultra 自己跑两次的距离相同（比值 0.97–1.05）。

RVC 每次转换都会加随机噪声，所以同一个程序跑两次本来就不完全一样。Rust 版和 Ultra 的差，就落在这个范围里。

### 怎么用

到 [Releases](https://github.com/Chris1314520/RVC-Ultra/releases) 下载 `RVC-Ultra-2.1.0-rust-windows-x64.zip` 并解压。里面有：

- `rvc.exe`
- ONNX Runtime 1.26（GPU 版）
- 换成 FP16 ONNX 的 HuBERT（v1、v2）和 RMVPE
- 12 个不含任何音色的合成器模板

需要 NVIDIA 显卡，并且 PATH 里能找到 CUDA 12 和 cuDNN 9 的 DLL。最省事的办法是借用 RVC 运行时里 PyTorch 自带的那一份：

```powershell
$env:PATH = "D:\RVC\runtime\Lib\site-packages\torch\lib;$env:PATH"
```

```powershell
.\rvc.exe convert --ort onnxruntime.dll --voice 音色.pth --index 音色.index --hubert models\hubert_v2_fp16.onnx --rmvpe models\rmvpe_split_fp16.onnx --key 0 --out 输出 一段.wav 另一段.mp3
```

- **v1 音色**：把 `--hubert` 换成 `models\hubert_v1_fp16.onnx`。
- **转换参数**：`--key`、`--index-rate`、`--protect`、`--rms-mix-rate`、`--sid` 和 RVC 界面里的同名设置一样。
- **自己给音高曲线**：`--f0-file 曲线.csv`。格式是每行“秒,Hz”。
- **输出位深**：`--format pcm24|pcm16`。
- **设备**：`--device cuda|dml|cpu`。只有 `cuda` 测过速度。

**实时变声**：

```powershell
.\rvc.exe live --list-devices
```

```powershell
.\rvc.exe live --ort onnxruntime.dll --models models --voice 音色.pth --ask
```

`--ask` 会让你按序号选麦克风、耳机和变调。

**给图形界面用**：`rvc serve`（离线）和 `rvc live-serve`（实时）常驻运行，在标准输入和输出上一行一个 JSON。协议写在 `crates/rvc-cli/src/serve.rs` 和 `live_serve.rs` 的开头。`serve` 还能用参考录音给音色建 `.index`（`buildIndex`）；`live-serve` 带输入/输出降噪、耳机监听和录音。

### 从源码编译

需要 Rust 1.85 或更新版本（edition 2024），开发时用的是 1.100。

```powershell
cargo build --release -p rvc-cli
```

- **产物**：`target\release\rvc.exe`。
- **ONNX Runtime**：不链接进程序，运行时用 `--ort` 指定。从微软的 ONNX Runtime 发布页下载 `onnxruntime-win-x64-gpu` 1.26.x。
- **模型**：用 RVC 运行时的 Python 加上 `onnx` 包自己导出：
  - `tools/py/export_hubert.py`
  - `tools/py/export_rmvpe_split.py`
  - `tools/py/export_template.py`

  用法写在各脚本开头。
- **测试**：`cargo test`。读 M4A、MP4 这类格式的测试需要 FFmpeg，用环境变量 `RVC_FFMPEG`（ffmpeg.exe 的路径）或 `RVC_KIT`（RVC 文件夹）指给它，没有就跳过。
- **和 Ultra 逐环节对照**：先用 `tools/py/golden_dump.py` 录下 Ultra 的中间结果，再运行 `cargo run --release -p rvc-golden -- <录制文件夹>`。参数见 `crates/rvc-golden/src/main.rs` 开头。

| 目录 | 内容 |
|---|---|
| `crates/rvc-audio` | 读各种音频、重采样、写 WAV（纯 CPU） |
| `crates/rvc-core` | RVC 的信号处理：滤波、切分、音高后处理、faiss 索引、GRU、响度混合 |
| `crates/rvc-voice` | 不靠 Python 读 `.pth`（解析 pickle），按结构挑模板、把权重装进去 |
| `crates/rvc-engine` | 经 ONNX Runtime 跑各个网络，拼成整条转换 |
| `crates/rvc-live` | 实时变声：录放音、分块推理、SOLA 交叉淡化 |
| `crates/rvc-cli` | 命令行 `rvc` |
| `crates/rvc-clean` | 给图形界面用的净音服务（DeepFilterNet 降噪、人声分离），一行一个 JSON；模型不随仓库提供 |
| `crates/rvc-golden` | 和 RVC-Ultra 的录制结果逐环节对照 |
| `templates` | 12 种标准结构的合成器模板（随机权重，不含音色） |
| `tools/py` | 导出 ONNX、录制 Ultra 对照数据、计时的 Python 脚本 |

### 还没做

- 训练
- 网页界面
- 输出重采样（RVC 的 `resample_sr`，默认 0 不重采样）
- RMVPE 以外的音高算法

---

## English

### What it is

RVC offline conversion and real-time voice changing rewritten in Rust: one `rvc.exe` of about 5 MB. It needs no Python or PyTorch, and it reads official `.pth` voices and `.index` files as they are.

- The networks (HuBERT, RMVPE, synthesizer, vocoder) run on the GPU as ONNX models through ONNX Runtime.
- Everything else is Rust that follows RVC-Ultra's Python step by step: audio decoding (WAV, FLAC, MP3, M4A, OGG and more), the high-pass filter, split points, pitch post-processing, faiss index reading and search, the NSF sine source, chunk joining, loudness mixing and 24-bit output.
- Every stage was checked against RVC-Ultra's real outputs (`crates/rvc-golden`).
- Training stays with the Python RVC-Ultra, because only PyTorch can guarantee weights identical to official.

### How much faster

RTX 5060 Laptop 8 GB, 2026-12-14. RVC's official example voice `youzhanv2-xi` with its index, the same audio for all three engines, two interleaved rounds.

| | Official RVC | RVC-Ultra (Python) | RVC-Ultra (Rust) |
|---|---:|---:|---:|
| 120 s take, warm | — | 3.81 s | **2.41 s** (×1.6 vs Python) |
| 5 s take, warm | 0.72 s | 0.59 s | **0.12 s** (×5.8 vs official) |
| Cold start to first 5 s file | 12.4 s | 11.2 s | **3.5 s** (×3.6 vs official) |

- Official RVC was not run on the 120 s take: on 8 GB it spills that take out of VRAM into system memory.
- Rust's times include reading and writing the files; the Python times include reading only.
- Data: [`docs/ultra/data/rust.json`](../docs/ultra/data/rust.json).

### Sound

Compared with RVC-Ultra on 4 real recordings:

- **Given Ultra's random noise and pitch:** the whole output is as far from Ultra's as 3–6% of Ultra's own run-to-run log-mel distance.
- **With its own noise:** it is as far from Ultra as Ultra is from itself (ratio 0.97–1.05).

### Use

Download `RVC-Ultra-2.1.0-rust-windows-x64.zip` from [Releases](https://github.com/Chris1314520/RVC-Ultra/releases). It contains:

- `rvc.exe`
- ONNX Runtime 1.26 (GPU)
- FP16 ONNX HuBERT (v1, v2) and RMVPE
- 12 voice-free synthesizer templates

It needs an NVIDIA GPU and the CUDA 12 and cuDNN 9 DLLs on PATH. The `runtime\Lib\site-packages\torch\lib` folder of an RVC runtime has them.

```powershell
.\rvc.exe convert --ort onnxruntime.dll --voice voice.pth --index voice.index --hubert models\hubert_v2_fp16.onnx --rmvpe models\rmvpe_split_fp16.onnx --key 0 --out out take1.wav take2.mp3
```

- **Options:** `--key`, `--index-rate`, `--protect`, `--rms-mix-rate` and `--sid` work as in the RVC UI.
- **Pitch curve:** `--f0-file curve.csv` (lines of seconds,Hz).
- **Output:** `--format pcm24|pcm16`.
- **Device:** `--device cuda|dml|cpu`.
- **v1 voices:** pass `models\hubert_v1_fp16.onnx` to `--hubert`.
- **Real time:** `rvc live --list-devices`, then `rvc live --ort onnxruntime.dll --models models --voice voice.pth --ask`.
- **For front ends:** `rvc serve` and `rvc live-serve` keep running and speak JSON lines on stdin and stdout. `serve` can also build a voice's `.index` from reference takes (`buildIndex`); `live-serve` has input/output noise gates, a headphone monitor and recording. `crates/rvc-clean` is a resident cleanup service (DeepFilterNet denoising, vocal separation); its models are not in the repository.

### Build

Rust 1.85 or newer (edition 2024).

```powershell
cargo build --release -p rvc-cli
```

- **ONNX Runtime** is loaded at run time (`--ort`), not linked.
- **Models:** export them with the scripts in `tools/py` (usage at the top of each).
- **Tests:** `cargo test`. Point `RVC_FFMPEG` or `RVC_KIT` at FFmpeg for the M4A and MP4 decoding tests; without it they are skipped.
- **Stage-by-stage comparison with Ultra:** record Ultra with `tools/py/golden_dump.py`, then run `cargo run --release -p rvc-golden -- <recording dir>` (options at the top of `crates/rvc-golden/src/main.rs`).

### Not done yet

- Training
- A web UI
- Output resampling (`resample_sr`)
- Pitch methods other than RMVPE
