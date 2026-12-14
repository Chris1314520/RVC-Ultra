<div align="center">

<img src="docs/ultra/banner.svg" alt="RVC-Ultra" width="100%">

**Faster inference and training for [RVC WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI). Same voices, same sound, same learned weights.**

**更快的 RVC 推理和训练：模型不用重练，声音和官方一样，练出的模型也和官方一模一样。**

[![base](https://img.shields.io/badge/based_on-RVC_WebUI_2026--07--23-8b7bff?style=for-the-badge&labelColor=0b0a1a)](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/commit/4338f12c3c)
[![long](https://img.shields.io/badge/vs_official_default-×5.25-38f0ff?style=for-the-badge&labelColor=0b0a1a)](docs/ultra/BENCHMARK.md)
[![training](https://img.shields.io/badge/training-×1.33-38f0ff?style=for-the-badge&labelColor=0b0a1a)](docs/ultra/BENCHMARK.md#5-训练--training)
[![rust](https://img.shields.io/badge/Rust_rewrite-×5.8-ff9f43?style=for-the-badge&labelColor=0b0a1a)](rust/README.md)
[![quality](https://img.shields.io/badge/output-same_as_official-ff4fd8?style=for-the-badge&labelColor=0b0a1a)](docs/ultra/BENCHMARK.md#音质--quality)
[![release](https://img.shields.io/github/v/release/Chris1314520/RVC-Ultra?style=for-the-badge&labelColor=0b0a1a&color=8b7bff)](https://github.com/Chris1314520/RVC-Ultra/releases)
[![license](https://img.shields.io/badge/license-MIT-ecebff?style=for-the-badge&labelColor=0b0a1a)](LICENSE)

[中文](#中文) · [English](#english) · [提升单 / Benchmark](docs/ultra/BENCHMARK.md) · [更新记录 / Changelog](CHANGELOG.md) · [原版 RVC 说明](README.RVC.md)

**2.1.0**：Rust 版载入音色快约 2 倍、大索引内存减半，换声结果不变；实时变声加降噪、耳机监听和录音 · **2.1.0**: the Rust engine loads voices about twice as fast and large indexes in half the memory, same output; real-time noise gates, headphone monitor and recording

**2.0.0 · Rust 重写版**：`rvc.exe` 不用装 Python，5 秒短句比官方快 ×5.8、冷启动快 ×3.6 · **2.0.0 · Rust rewrite**: `rvc.exe`, no Python, 5 s takes ×5.8 and cold start ×3.6 vs official

</div>

> [!NOTE]
> RVC-Ultra is an **unofficial** fork, not affiliated with the RVC Project. All credit for RVC itself goes to its authors; see [LICENSE](LICENSE).
>
> RVC-Ultra 是**非官方**分支，与 RVC Project 无关。RVC 本身的一切归原作者，见 [LICENSE](LICENSE)。

<div align="center">
<img src="docs/ultra/speedup-overview.png" width="92%">
</div>

---

## 中文

### 它是什么

RVC-Ultra 是官方 RVC WebUI（2026-07-23 版）的提速改版。界面和模型格式都没动：**离线转换**跑得更快，**训练**每一步少等显卡、不算没人用的东西，练出的模型和官方逐位相同。

| 环节 | 做了什么 |
|---|---|
| 内容特征（HuBERT） | v1 音色只跑它真正用到的那几层 |
| 音高（RMVPE） | 分块计算 + 固定统计量的 BatchNorm，用紧凑显著图解码音高 |
| 合成（生成器） | 相对位置注意力改成稠密布局 |
| 声码器 | FP16 通道在后的卷积布局；每块只合成保留的中间部分 |
| 显存 | 同一个文件的各块之间复用 CUDA 缓冲区 |
| 索引混合、切分点 | 一个 220 行、零依赖的 Rust 小库（没有它会自动退回 NumPy） |
| 反复导出 | 同一段录音再转换时复用它的音高和内容分析（只改音高、索引率时最明显） |
| CUDA Graph | 离线转换时不用它：它每遇到新长度都要重新录制，还一直占着显存 |
| 训练 | 梯度大小和各判别器的损失只在写日志的那一步测量（官方每一步都测，一步要等显卡 743 次）；训练生成器时不再顺带算判别器自己的梯度（官方算了，但从来没用上）；判别器的输入长度固定，第一步之后把它录成 CUDA Graph 整段重放 |

### 快多少（RTX 5060 Laptop 8 GB，详见[提升单](docs/ultra/BENCHMARK.md)）

**和官方默认设置比**（官方默认开 CUDA Graph，每遇到新的音频长度都要重新录制一次）：

| | 官方默认 | Ultra | |
|---|---:|---:|---:|
| 打开后转一段 5 秒 + 一段 60 秒 | 10.9 s | 3.7 s | **×2.97** |
| 一段新长度的 60 秒录音 | 6.8 s | 1.3 s | **×5.25** |
| 连续转 4 段不同长度的录音，第 4 段 | 270 s（8 GB 显存溢出到内存） | 1.4 s | — |
| 连续转 7 段不同长度的录音 | 显存不足报错 | 正常完成 | — |

**只比推理内核**（官方也关掉 CUDA Graph）：

| | 官方 | Ultra | 倍数 |
|---|---:|---:|---:|
| 60 秒音频，单条转换 | 2.11 s | 1.62 s | **×1.30** |
| 6 条音频整批转换 | 7.68 s | 6.06 s | **×1.27** |
| 合成环节（60 秒 / 5 秒） | 1072 / 153 ms | 657 / 57 ms | **×1.63 / ×2.70** |
| 同一段只改音高再导出（60 秒 / 5 秒） | 1693 / 329 ms | 843 / 90 ms | **×2.01 / ×3.68** |
| 5 秒音频，单条转换 | 0.45 s | 0.40 s | ×1.14 |
| 启动到就绪 | 7.8 s | 8.3 s | 没有变快 |

**音质**：Ultra 与官方输出的差（1.474 dB）和官方自己跑两次的差（1.473 dB）一样，听不出区别。

**哪些没变快**：启动时间没有变快（时间主要花在加载 PyTorch 上）；内容特征和音高两个环节对 v2 音色也没有变快。

**训练**（v2 音色，每批 4 条，显卡自动选的 FP16）：

| | 官方 | Ultra | 倍数 |
|---|---:|---:|---:|
| 训练一步（40k 音色） | 417 ms | 311 ms | **×1.36** |
| 训练一步（48k 音色） | 438 ms | 334 ms | **×1.32** |
| 用 `train.py` 从头练，第 2–12 轮（每轮 10 步） | 48.3 s | 36.2 s | **×1.33** |

练出的模型和官方**逐位相同**（40k、48k 各 725 组权重一位不差），日志里记下的数也一样。显存峰值和官方差不多（每批 4 条 3.50 GiB，官方 3.61 GiB；每批 8 条 5.07 GiB，官方 5.04 GiB）；显存放不下 CUDA Graph 时会自动不用，照常训练。

### Rust 重写版（2.0.0 起，现为 2.1.0）

[`rust/`](rust/README.md) 是离线换声和实时变声的 Rust 重写版：一个约 5 MB 的 `rvc.exe`，不用装 Python 和 PyTorch，直接读官方 `.pth` 音色和 `.index` 索引。神经网络经 ONNX Runtime 在显卡上跑，其余每一步都照着 Ultra 的 Python 写，并逐环节和 Ultra 对照过：给它同样的随机噪声和音高时，和 Ultra 的差只有 Ultra 自己跑两次之差的 3–6%。

<img src="docs/ultra/rust-engine.png" width="100%">

| | 官方 RVC | Ultra（Python） | Ultra（Rust） |
|---|---:|---:|---:|
| 120 秒录音（程序已打开） | — | 3.81 s | **2.41 s** |
| 5 秒录音（程序已打开） | 0.72 s | 0.59 s | **0.12 s** |
| 冷启动：开程序到转完第一段 5 秒 | 12.4 s | 11.2 s | **3.5 s** |

到 [Releases](https://github.com/Chris1314520/RVC-Ultra/releases) 下载 `RVC-Ultra-2.1.0-rust-windows-x64.zip`（程序、ONNX Runtime、转换好的模型都在里面），用法见 [`rust/README.md`](rust/README.md)。训练仍然用上面的 Python 版。

### 怎么用

1. 按[原版 RVC 说明](README.RVC.md)装好环境，下载官方的 `hubert_base.pt` 和 `rmvpe.pt`。本仓库不含任何模型、运行时或音色。
2. 照常运行 `go-webui.bat`（或 `python webui.py`），在“模型推理”里转换、在“训练”里训练即可，Ultra 默认开启。
3. 想和官方对比：设置环境变量 `RVC_ULTRA=0` 就会关掉全部加速，转换和训练都和官方一致；`RVC_ULTRA_CUDA_GRAPH=1` 只保留官方的 CUDA Graph；`RVC_ULTRA_TRAIN_GRAPH=0` 只关掉训练里的 CUDA Graph。
4. 可选：装了 Rust 的话运行 `python native/build.py` 重新编译那个小库；仓库已附带编译好的 Windows 版。

**已经装了官方 RVC（2026-07-23 版）？** 到 [Releases](https://github.com/Chris1314520/RVC-Ultra/releases) 下载 `RVC-Ultra-<版本>-overlay.zip`，解压后覆盖到 RVC 文件夹里即可。覆盖前先备份；其他版本的官方 RVC 不要直接覆盖。

Ultra 的加速作用于**离线转换**和**训练**。预处理和实时变声窗口完全按官方方式运行。每个开关都能单独用环境变量覆盖，见 [`infer/ultra.py`](infer/ultra.py)。

### 在你自己的电脑上测

```powershell
runtime\python.exe tools\ultra_bench.py --model assets\weights\你的音色.pth --input 一段.wav 另一段.wav
```

```powershell
runtime\python.exe tools\ultra_stages.py --model assets\weights\你的音色.pth --input 一段.wav
```

第一个是整条转换链（每次全新进程，官方/Ultra 交替），第二个分环节计时并测“只改音高再导出”。都会打印 Ultra 与官方的输出差，以及官方自己跑两次的差作为对照。

```powershell
runtime\python.exe tools\ultra_train_bench.py --verify
```

```powershell
runtime\python.exe tools\ultra_train_bench.py --sr 40k
```

训练：第一个用同样的初始权重、数据和随机种子分别按官方和 Ultra 练几步，逐位比对练出的权重；第二个在同一个进程里交替跑官方和 Ultra 的训练步，比每步耗时。不需要底模、数据集或音色。

---

## English

### What it is

RVC-Ultra is the official RVC WebUI (2026-07-23) with faster **offline inference** and **training**. The UI and the model format are untouched; existing `.pth` voices and `.index` files work as they are, and training learns the same weights as official, bit for bit.

| Stage | Change |
|---|---|
| Content features (HuBERT) | v1 voices run only the layers they use |
| Pitch (RMVPE) | tiled inference with fixed BatchNorm statistics; pitch decoded from a compact salience map |
| Synthesizer | dense relative-attention layout |
| Vocoder | channels-last FP16 convolutions; only the kept centre of each chunk is vocoded |
| Memory | CUDA buffers reused across the chunks of one file |
| Index mixing, split points | a 220-line, dependency-free Rust library (falls back to NumPy when absent) |
| Re-exporting | a take's pitch and content analysis is reused when it is converted again |
| CUDA Graph | not used for offline conversion: it re-captures for every new audio length and keeps each capture in GPU memory |
| Training | gradient sizes and per-discriminator losses are measured only on the steps that write the log (official measures them on every step and waits for the GPU 743 times a step); the generator step no longer computes the discriminator's own weight gradients, which official computes and never uses; the discriminator, whose input size never changes, is recorded once as CUDA graphs and replayed |

### How much faster

Against **official defaults** (CUDA Graph on), opening the WebUI and converting a 5 s and a 60 s take takes 3.7 s instead of 10.9 s (**×2.97**); a 60 s take of a new length converts in 1.3 s instead of 6.8 s (**×5.25**); on an 8 GB card the fourth take of a new length took 270 s for official as graph captures spilled out of VRAM, and seven takes ran out of memory, while Ultra finished all of them normally.

Against **official with CUDA Graph off** (kernel vs kernel): 60 s clips **×1.30**, a mixed batch **×1.27**, synthesis **×1.63–2.70**, re-exporting a take with a new pitch **×2.0–3.7**, 5 s clips ×1.14. Start-up time is unchanged. Output is as close to official as official is to itself (1.474 dB vs 1.473 dB log-mel distance). Full numbers, method and charts: [docs/ultra/BENCHMARK.md](docs/ultra/BENCHMARK.md).

**Training** (v2, batch 4, FP16): a step is **×1.36** faster at 40k (417 → 311 ms) and **×1.32** at 48k (438 → 334 ms); `train.py` from scratch, epochs 2–12, **×1.33** (48.3 → 36.2 s). The learned weights are identical to official bit for bit (725 of 725 tensors at 40k and 48k) and the log shows the same values. Peak GPU memory is about the same as official (batch 4: 3.50 GiB vs 3.61; batch 8: 5.07 GiB vs 5.04); when the GPU has no room for the CUDA graphs, training simply runs without them.

### The Rust rewrite (since 2.0.0, now 2.1.0)

[`rust/`](rust/README.md) rewrites offline conversion and real-time voice changing in Rust: one `rvc.exe` of about 5 MB that needs no Python or PyTorch and reads official `.pth` voices and `.index` files. The networks run through ONNX Runtime on the GPU; every other step follows Ultra's Python and was checked against it stage by stage. Given the same random noise and pitch, it differs from Ultra by 3–6% of Ultra's own run-to-run difference. A 120 s take converts in 2.41 s against Python Ultra's 3.81 s, a 5 s take in 0.12 s against official's 0.72 s, and a cold start takes 3.5 s against official's 12.4 s (chart above, in the Chinese section). Get `RVC-Ultra-2.1.0-rust-windows-x64.zip` from [Releases](https://github.com/Chris1314520/RVC-Ultra/releases). Training stays with the Python version.

### Use

1. Set up the environment as described in [the original README](README.RVC.md) and download the official `hubert_base.pt` and `rmvpe.pt`. This repository ships no weights, runtime or voices.
2. Run `go-webui.bat` (or `python webui.py`) and convert or train as usual. Ultra is on by default.
3. `RVC_ULTRA=0` turns every Ultra switch off, for conversion and training alike; `RVC_ULTRA_CUDA_GRAPH=1` keeps only official CUDA Graph replay; `RVC_ULTRA_TRAIN_GRAPH=0` turns off only the training CUDA graphs.
4. Optional: `python native/build.py` rebuilds the Rust library (a Windows build is included).

**Already running official RVC 2026-07-23?** Download `RVC-Ultra-<version>-overlay.zip` from [Releases](https://github.com/Chris1314520/RVC-Ultra/releases) and extract it over your RVC folder (back it up first). Do not overlay other official versions.

Speedups apply to offline conversion and training; preprocessing and the realtime window behave exactly like official RVC. Each switch can be overridden with its environment variable, see [`infer/ultra.py`](infer/ultra.py).

### Measure it yourself

`tools/ultra_bench.py` (whole chain, fresh process per run, alternating on/off) and `tools/ultra_stages.py` (per stage, plus re-export with a new pitch). Both report how far Ultra's output is from official next to official's own run-to-run variation. `tools/ultra_train_bench.py --verify` trains a few steps both ways from the same weights, data and seeds and compares the learned weights bit for bit; without `--verify` it times official and Ultra training steps alternating in one process. No pretrained model, dataset or voice needed.

---

<div align="center">
<sub>Built on the work of the RVC Project and its contributors · MIT</sub>
</div>
