"""Run RVC-Ultra's realtime voice changer on a file instead of a microphone: the yardstick for
`rvc live --simulate` (speed per block, and how the result sounds against offline conversion).

    <kit>\\runtime\\python.exe -B ultra_live_sim.py --repo <RVC-Ultra> --assets <kit>\\assets
        --model voice.pth --input take_48k.wav --out ultra_live.wav [--index voice.index]
        [--block 0.25] [--crossfade 0.05] [--extra 2.5] [--key 0] [--index-rate 0.75]
        [--rms-mix-rate 0.25] [--seed 1] [--paced]

The block path is the dubbing workbench's live.py, which is realtime_gui.py's audio_callback
without the window: rtrvc.RVC.infer, resampling to and from the device rate, the loudness mix and
SOLA (no input gate, no noise reduction). The input WAV's rate stands for the device's. Each block
is timed from its arrival to its finished output (the output is copied to the CPU, which waits for
the GPU). `--paced` waits for each block's audio to "arrive" as a microphone would deliver it.

Writes the output shifted back onto the input's timeline (as `rvc live --simulate --out` does) and
prints one JSON line. Nothing is written into the RVC folders.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", required=True, help="RVC-Ultra checkout")
    parser.add_argument("--assets", required=True, help="folder holding rmvpe/ and hubert_base/")
    parser.add_argument("--model", required=True)
    parser.add_argument("--input", required=True, help="mono WAV at the device rate")
    parser.add_argument("--out", required=True)
    parser.add_argument("--index", default="")
    parser.add_argument("--block", type=float, default=0.25)
    parser.add_argument("--crossfade", type=float, default=0.05)
    parser.add_argument("--extra", type=float, default=2.5)
    parser.add_argument("--key", type=int, default=0)
    parser.add_argument("--index-rate", type=float, default=0.75)
    parser.add_argument("--rms-mix-rate", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--paced", action="store_true")
    args = parser.parse_args()

    repo, assets, model = Path(args.repo).resolve(), Path(args.assets).resolve(), Path(args.model).resolve()
    sys.argv = [sys.argv[0]]                      # configs.config parses the command line
    sys.path.insert(0, str(repo))
    os.chdir(repo)

    import librosa
    import soundfile
    import torch
    import torch.nn.functional as F
    import torchaudio.transforms as tat
    import infer.hubert
    from configs.config import Config
    from infer import rtrvc
    from infer.rmvpe import RMVPE
    from tools.cuda_graph import run_cuda_graph

    infer.hubert.HUBERT_MODEL_PATH = assets / "hubert_base"

    class PathSafeFaiss:
        # faiss cannot open non-ASCII paths on Windows; read through Python as the workbench does
        def __init__(self, faiss):
            self.faiss = faiss

        def __getattr__(self, name):
            return getattr(self.faiss, name)

        def read_index(self, filename, *rest):
            with open(filename, "rb") as source:
                return self.faiss.read_index(self.faiss.PyCallbackIOReader(source.read))
    rtrvc.faiss = PathSafeFaiss(rtrvc.faiss)

    audio, sr = soundfile.read(args.input, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1).astype(np.float32)
    config = Config()
    device = config.device
    torch.manual_seed(args.seed)
    t_load = time.perf_counter()
    rvc = rtrvc.RVC(args.key, 0.0, str(model), args.index, args.index_rate if args.index else 0, config, None)
    if getattr(rvc, "net_g", None) is None:
        raise SystemExit("rtrvc could not load the voice")
    # rtrvc loads RMVPE from assets/rmvpe under the working directory; give it the kit's instead
    rvc.model_rmvpe = RMVPE(str(assets / "rmvpe" / "rmvpe.pt"), is_half=config.is_half, device=device)
    load_s = time.perf_counter() - t_load

    zc = sr // 100
    frames = lambda seconds: int(np.round(seconds * sr / zc)) * zc
    block_frame = frames(args.block)
    block_frame_16k = 160 * block_frame // zc
    crossfade_frame = frames(args.crossfade)
    sola_buffer_frame = min(crossfade_frame, 4 * zc)
    sola_search_frame = zc
    extra_frame = frames(args.extra)
    zeros = lambda count: torch.zeros(count, device=device, dtype=torch.float32)
    input_wav = zeros(extra_frame + crossfade_frame + sola_search_frame + block_frame)
    input_wav_res = zeros(160 * input_wav.shape[0] // zc)
    sola_buffer = zeros(sola_buffer_frame)
    sola_den_kernel = torch.ones(1, 1, sola_buffer_frame, device=device, dtype=torch.float32)
    skip_head = extra_frame // zc
    return_length = (block_frame + sola_buffer_frame + sola_search_frame) // zc
    ramp = torch.linspace(0.0, 1.0, steps=sola_buffer_frame, device=device, dtype=torch.float32)
    fade_in_window = torch.sin(0.5 * np.pi * ramp) ** 2
    fade_out_window = 1 - fade_in_window
    resampler = tat.Resample(orig_freq=sr, new_freq=16000, dtype=torch.float32).to(device)
    resampler2 = tat.Resample(orig_freq=rvc.tgt_sr, new_freq=sr, dtype=torch.float32).to(device) if rvc.tgt_sr != sr else None
    resample_in = lambda a: run_cuda_graph(resampler, "realtime-input-resample", lambda x: resampler(x), a)

    def resample_out(a):
        if resampler2 is None:
            return a
        return run_cuda_graph(resampler2, "realtime-output-resample", lambda x: resampler2(x), a)

    # live.py's prewarm: one inference on a probe tone, then clear every buffer
    t_warm = time.perf_counter()
    phase = torch.arange(input_wav_res.shape[0], device=device, dtype=torch.float32)
    input_wav_res.copy_(0.05 * torch.sin(2 * np.pi * 220.0 * phase / 16000.0))
    resample_in(input_wav[-block_frame - 2 * zc:])
    resample_out(rvc.infer(input_wav_res, block_frame_16k, skip_head, return_length, "rmvpe"))
    torch.cuda.synchronize(device)
    for buffer in (input_wav, input_wav_res, sola_buffer, rvc.cache_pitch, rvc.cache_pitchf):
        buffer.zero_()
    warm_s = time.perf_counter() - t_warm

    def process(indata):
        nonlocal input_wav, input_wav_res
        input_wav[:-block_frame] = input_wav[block_frame:].clone()
        input_wav[-indata.shape[0]:] = torch.from_numpy(indata).to(device)
        input_wav_res[:-block_frame_16k] = input_wav_res[block_frame_16k:].clone()
        resampled = resample_in(input_wav[-indata.shape[0] - 2 * zc:])
        input_wav_res[-160 * (indata.shape[0] // zc + 1):] = resampled[160:]
        infer_wav = resample_out(rvc.infer(input_wav_res, block_frame_16k, skip_head, return_length, "rmvpe"))
        if args.rms_mix_rate < 1:
            source = input_wav[extra_frame:]

            def envelope(signal):
                rms = librosa.feature.rms(y=signal.cpu().numpy(), frame_length=4 * zc, hop_length=zc)
                rms = torch.from_numpy(rms).to(device)
                return F.interpolate(rms.unsqueeze(0), size=infer_wav.shape[0] + 1, mode="linear", align_corners=True)[0, 0, :-1]

            rms1 = envelope(source[:infer_wav.shape[0]])
            rms2 = envelope(infer_wav).clamp_min(1e-3)
            infer_wav *= torch.pow(rms1 / rms2, 1.0 - args.rms_mix_rate)
        conv_input = infer_wav[None, None, :sola_buffer_frame + sola_search_frame]
        cor_nom = F.conv1d(conv_input, sola_buffer[None, None, :])
        cor_den = torch.sqrt(F.conv1d(conv_input ** 2, sola_den_kernel) + 1e-8)
        sola_offset = int(torch.argmax(cor_nom[0, 0] / cor_den[0, 0]))
        infer_wav = infer_wav[sola_offset:]
        infer_wav[:sola_buffer_frame] *= fade_in_window
        infer_wav[:sola_buffer_frame] += sola_buffer * fade_out_window
        sola_buffer[:] = infer_wav[block_frame:block_frame + sola_buffer_frame]
        return infer_wav[:block_frame].cpu().numpy(), sola_offset

    flush = -(-(crossfade_frame + sola_search_frame) // block_frame)
    blocks = -(-len(audio) // block_frame) + flush
    period = block_frame / sr
    out, compute, offsets = [], [], []
    start = time.perf_counter()
    for k in range(blocks):
        block = np.zeros(block_frame, dtype=np.float32)
        part = audio[k * block_frame:(k + 1) * block_frame]
        block[:len(part)] = part
        if args.paced:
            wait = start + (k + 1) * period - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
        t = time.perf_counter()
        converted, offset = process(block)
        compute.append(time.perf_counter() - t)
        offsets.append(offset)
        out.append(converted)
    out = np.concatenate(out)
    delay = max(crossfade_frame + sola_search_frame - int(np.mean(offsets)), 0)
    aligned = np.zeros(len(audio), dtype=np.float32)
    piece = out[delay:delay + len(audio)]
    aligned[:len(piece)] = piece
    soundfile.write(args.out, aligned, sr, subtype="PCM_24")

    ms = np.sort(np.array(compute)) * 1e3
    print(json.dumps({
        "out": args.out, "sample_rate": sr, "blocks": blocks, "block_ms": round(1e3 * period, 1),
        "compute_ms": {"median": round(float(np.median(ms)), 1), "p95": round(float(ms[int(round(0.95 * (len(ms) - 1)))]), 1),
                       "max": round(float(ms[-1]), 1)},
        "slower_than_a_block": int(np.sum(ms > 1e3 * period)),
        "delay_ms": round(1e3 * delay / sr, 1), "load_s": round(load_s, 1), "warm_s": round(warm_s, 1),
        "cuda_graph": os.environ.get("RVC_CUDA_GRAPH", ""), "paced": args.paced, "is_half": bool(config.is_half),
    }))


if __name__ == "__main__":
    main()
