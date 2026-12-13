"""Golden data for the `rvc-audio` crate: RVC-Ultra's audio loading, torchaudio resampling and PCM writing.

Run with the RVC kit's interpreter (nothing is installed into it, nothing under the kit is modified):

    <kit>\\runtime\\python.exe -B tools\\py\\golden_audio.py --mode full
    <kit>\\runtime\\python.exe -B tools\\py\\golden_audio.py --mode fixtures

`full` writes the whole matrix to %TEMP%\\rvc_audio_golden (large, never committed). `fixtures` writes a
small subset (< 2 MB) to crates/rvc-audio/tests/fixtures. Both use the same layout:

    <out>/src/<name>.<ext>          synthetic sources (sine sweep + noise; never a real recording)
    <out>/ref/<name>.native.npy     torchaudio.load()                      -> float32 [C, T] at the native rate
    <out>/ref/<name>.ffnative.npy   infer.audio._decode_audio_ffmpeg()      -> float32 [C, T] at the native rate
    <out>/ref/<name>.ua16k.npy      infer.audio.load_audio(path, 16000)     -> float32 [T]   (CUDA/torchaudio path)
    <out>/ref/<name>.cpu16k.npy     load_audio() with RVC_AUDIO_FORCE_CPU=1 -> float32 [T]   (ffmpeg's own resampler)
    <out>/resample/<case>.*.npy     torchaudio.transforms.Resample in fp32 (CPU) and Ultra's fp16 CUDA path
    <out>/write/*                   soundfile PCM_24 / PCM_16 / FLOAT writes and the pipeline's peak rules
    <out>/manifest.json             index of everything above, with the errors torchaudio raised
    <out>/timing.json               (full mode) Ultra's loader timings on a 60 s 48 kHz stereo file

`--stage cpu` is run by this script itself in a child process with RVC_AUDIO_FORCE_CPU=1.
"""

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

KIT = Path(os.environ.get("RVC_KIT", "RVC"))          # the RVC kit folder (has ffmpeg.exe and runtime\\)
FFMPEG = KIT / "ffmpeg.exe"
ULTRA = Path(os.environ.get("RVC_ULTRA_REPO", "RVC-Ultra"))
SCRIPT = Path(__file__).resolve()  # before the chdir below
REPO = SCRIPT.parents[2]

# infer.audio shells out to a bare "ffmpeg"/"ffprobe", and imports configs.* relative to the repo root.
os.environ["PATH"] = str(KIT) + os.pathsep + os.environ.get("PATH", "")
sys.path.insert(0, str(ULTRA))
os.chdir(ULTRA)

import numpy as np  # noqa: E402  (after the path set-up above)

RATES = [8000, 16000, 22050, 32000, 44100, 48000]
FORMATS_FULL = ["wav16", "wavf32", "wav24", "flac", "aiff", "mp3", "ogg", "m4a"]
# (format, rate, channels) kept in the committed fixtures; 0.15 s each.
FIXTURE_FILES = [
    ("wav16", 44100, 2), ("wavf32", 48000, 1), ("wav24", 22050, 1), ("flac", 32000, 2),
    ("aiff", 16000, 1), ("mp3", 44100, 2), ("ogg", 48000, 2), ("m4a", 44100, 2),
    ("opus", 48000, 1), ("mp4", 48000, 2),
]
RESAMPLE_PAIRS_FULL = [
    (8000, 16000), (22050, 16000), (32000, 16000), (44100, 16000), (48000, 16000), (24000, 16000),
    (96000, 16000), (16000, 32000), (16000, 44100), (16000, 48000), (44100, 48000), (48000, 44100),
    (22050, 44100),
]
RESAMPLE_PAIRS_FIXTURE = [(22050, 16000), (44100, 16000), (48000, 16000), (16000, 44100), (8000, 16000)]


# ----------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------

def synth(sr, channels, dur, seed):
    """Exponential sine sweep plus Gaussian noise; peak about 0.6. Channel 1 sweeps the other way."""
    rng = np.random.default_rng(seed)
    n = int(round(sr * dur))
    t = np.arange(n) / sr
    f0, f1 = 80.0, 0.45 * sr
    ln = np.log(f1 / f0)
    chans = []
    for c in range(channels):
        phase = 2 * np.pi * f0 * dur / ln * (np.exp(ln * t / dur) - 1.0)
        sweep = np.sin(phase)
        if c % 2 == 1:
            sweep = sweep[::-1]
        chans.append(0.5 * sweep + 0.05 * rng.standard_normal(n))
    return np.stack(chans).astype(np.float32)  # [C, T]


def run(cmd):
    result = subprocess.run([str(c) for c in cmd], capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[-600:])


def save(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, array)
    return path.name


def make_source(src_dir, fmt, rate, channels, dur, seed):
    import soundfile as sf

    name = f"{fmt}_{rate}_{channels}ch"
    sig = synth(rate, channels, dur, seed)
    src_dir.mkdir(parents=True, exist_ok=True)
    plain = {"wav16": ("wav", "WAV", "PCM_16"), "wavf32": ("wav", "WAV", "FLOAT"), "wav24": ("wav", "WAV", "PCM_24"),
             "flac": ("flac", "FLAC", "PCM_24"), "aiff": ("aif", "AIFF", "PCM_16")}
    if fmt in plain:
        ext, container, subtype = plain[fmt]
        path = src_dir / f"{name}.{ext}"
        sf.write(str(path), sig.T, rate, format=container, subtype=subtype)
        return name, path
    # compressed formats are encoded by the kit's ffmpeg from a float WAV
    tmp = src_dir / f"{name}.tmp.wav"
    sf.write(str(tmp), sig.T, rate, format="WAV", subtype="FLOAT")
    codecs = {
        "mp3": ("mp3", ["-c:a", "libmp3lame", "-b:a", "192k"]),
        "ogg": ("ogg", ["-c:a", "libvorbis", "-q:a", "5"]),
        "m4a": ("m4a", ["-c:a", "aac", "-b:a", "128k"]),
        "opus": ("opus", ["-c:a", "libopus", "-b:a", "96k"]),
    }
    if fmt in codecs:
        ext, args = codecs[fmt]
        path = src_dir / f"{name}.{ext}"
        run([FFMPEG, "-y", "-v", "error", "-i", tmp, *args, path])
    elif fmt == "mp4":  # video container (video track first, so audio is stream 1)
        path = src_dir / f"{name}.mp4"
        run([FFMPEG, "-y", "-v", "error", "-f", "lavfi", "-i", f"testsrc=size=64x48:rate=10:duration={dur}",
             "-i", tmp, "-c:v", "mpeg4", "-q:v", "10", "-c:a", "aac", "-b:a", "128k", "-shortest", path])
    else:
        raise ValueError(fmt)
    tmp.unlink()
    return name, path


# ----------------------------------------------------------------------------------------------
# decode references
# ----------------------------------------------------------------------------------------------

def dump_decode(out, files, manifest):
    import torch
    import torchaudio

    import infer.audio as ia

    assert ia.AUDIO_LOAD_BACKEND == "torchaudio_cuda", ia.AUDIO_LOAD_BACKEND
    manifest["audio_dtype"] = str(ia.AUDIO_DTYPE)
    for name, path, fmt, rate, channels in files:
        entry = {"name": name, "file": str(Path(path).relative_to(out)).replace("\\", "/"), "format": fmt,
                 "rate": rate, "channels": channels}
        try:
            wav, sr = torchaudio.load(str(path))
            entry["native"] = {"file": save(out / "ref" / f"{name}.native.npy", wav.numpy()), "rate": int(sr)}
        except Exception as error:  # noqa: BLE001 - recorded, this is part of the answer
            entry["native"] = {"error": f"{type(error).__name__}: {str(error)[:200]}"}
        try:
            audio, sr = ia._decode_audio_ffmpeg(str(path))
            entry["ffnative"] = {"file": save(out / "ref" / f"{name}.ffnative.npy", audio), "rate": int(sr)}
        except Exception as error:  # noqa: BLE001
            entry["ffnative"] = {"error": f"{type(error).__name__}: {str(error)[:200]}"}
        # Which branch of load_audio() runs: torchaudio first, then ffmpeg + GPU resample.
        try:
            ia._load_audio_torchaudio_gpu(str(path), 16000)
            entry["ua16k_backend"] = "torchaudio"
        except Exception:  # noqa: BLE001
            entry["ua16k_backend"] = "ffmpeg_fallback"
        mono = ia.load_audio(str(path), 16000)
        entry["ua16k"] = {"file": save(out / "ref" / f"{name}.ua16k.npy", mono.astype(np.float32))}
        # stereo-preserving variant of the same loader (channel-first)
        manifest["files"].append(entry)
    del torch


def stage_cpu(out):
    """Child process with RVC_AUDIO_FORCE_CPU=1: Ultra's original ffmpeg-only loader."""
    import infer.audio as ia

    assert ia.AUDIO_LOAD_BACKEND == "ffmpeg", ia.AUDIO_LOAD_BACKEND
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    for entry in manifest["files"]:
        audio = ia.load_audio(str(out / entry["file"]), 16000)
        entry["cpu16k"] = {"file": save(out / "ref" / f"{entry['name']}.cpu16k.npy", audio.astype(np.float32))}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")


# ----------------------------------------------------------------------------------------------
# resampler references
# ----------------------------------------------------------------------------------------------

def dump_resample(out, pairs, dur, manifest, kernel_pairs):
    import torch
    from torchaudio.transforms import Resample

    import infer.audio as ia

    cases = []
    for orig, new in pairs:
        cname = f"r{orig}_{new}"
        x = synth(orig, 2, dur, seed=orig + new)  # [2, T]
        # extra stress: a click and a full-scale square burst
        x[0, len(x[0]) // 3] = 0.99
        x[1, len(x[1]) // 2 : len(x[1]) // 2 + 40] = -0.9
        r = out / "resample"
        case = {"name": cname, "orig": orig, "new": new, "x": save(r / f"{cname}.x.npy", x)}
        mono = torch.from_numpy(x[:1])  # the F32 mode input: one channel, no mean
        with torch.inference_mode():
            case["r32"] = save(r / f"{cname}.r32.npy", Resample(orig, new)(mono).numpy())
            if torch.cuda.is_available():
                cuda32 = Resample(orig, new).to("cuda")(mono.to("cuda")).cpu().numpy()
                case["r32cuda"] = save(r / f"{cname}.r32cuda.npy", cuda32)
            # Ultra's own function: x -> fp16 -> channel mean in fp16 -> Resample(dtype=fp16) conv in fp16.
            r16 = ia._resample_tensor_gpu(torch.from_numpy(x), orig, new, force_mono=True, keep_on_device=True)
            assert r16.dtype == torch.float16
            case["r16"] = save(r / f"{cname}.r16.npy", r16.cpu().numpy())
            half_mono = torch.from_numpy(x).to("cuda", torch.float16).mean(dim=0, keepdim=True)
            case["mean16"] = save(r / f"{cname}.mean16.npy", half_mono.cpu().numpy()[0])
        if kernel_pairs is None or (orig, new) in kernel_pairs:
            k32 = Resample(orig, new)
            k16 = Resample(orig, new, dtype=torch.float16)
            case["k32"] = save(r / f"{cname}.k32.npy", k32.kernel.numpy())
            case["k16"] = save(r / f"{cname}.k16.npy", k16.kernel.numpy())
            case["width"] = int(k32.width)
            case["width16"] = int(k16.width)
        cases.append(case)
    manifest["resample"] = cases

    # channel means in fp16 (CUDA) and fp32 (CPU) for 1..6 channels: random values, so every rounding point is hit
    rng = np.random.default_rng(7)
    means = []
    for channels in (2, 3, 4, 6):
        xs = (rng.uniform(-1, 1, (channels, 2000)) * rng.choice([1.0, 0.01, 0.0003], (1, 2000))).astype(np.float32)
        h = torch.from_numpy(xs).to("cuda", torch.float16).mean(dim=0, keepdim=True).cpu().numpy()[0]
        f = torch.from_numpy(xs).mean(dim=0, keepdim=True).numpy()[0]
        r = out / "resample"
        means.append({"channels": channels, "x": save(r / f"mean{channels}.x.npy", xs),
                      "m16": save(r / f"mean{channels}.m16.npy", h), "m32": save(r / f"mean{channels}.m32.npy", f)})
    manifest["means"] = means


# ----------------------------------------------------------------------------------------------
# writers and peak rules
# ----------------------------------------------------------------------------------------------

def pcm_probe_values():
    """Float samples hitting every rounding / clipping corner of the float -> integer conversions."""
    rng = np.random.default_rng(11)
    parts = [
        rng.standard_normal(1500) * 0.3,
        rng.uniform(-1, 1, 1500),
        np.linspace(-1.0, 1.0, 1001),
        (np.arange(-40, 41) + 0.5) / 8388607.0,       # 24-bit scale ties
        (np.arange(-40, 41) + 0.5) / 32767.0,         # 16-bit scale ties
        (np.arange(-40, 41) + 0.5) / 8388608.0,
        (np.arange(-40, 41) + 0.5) / 32768.0,
        [0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 1e-9, -1e-9, 1.0000001, -1.0000001, 0.99999994, 1.5, -1.5, 2.0, -3.0, 100.0],
    ]
    return np.concatenate([np.asarray(p, dtype=np.float64) for p in parts]).astype(np.float32)


def dump_writes(out, manifest):
    import soundfile as sf

    w = out / "write"
    w.mkdir(parents=True, exist_ok=True)
    x = pcm_probe_values()
    entry = {"input": save(w / "probe.f32.npy", x), "rate": 44100, "files": []}
    stereo = x[: len(x) // 2 * 2].reshape(-1, 2)
    for subtype in ("PCM_24", "PCM_16", "FLOAT"):
        for label, data in (("f32", x), ("f64", x.astype(np.float64)), ("f32x2", stereo)):
            name = f"probe_{subtype}_{label}.wav"
            sf.write(str(w / name), data, 44100, format="WAV", subtype=subtype)
            entry["files"].append({"file": name, "subtype": subtype, "dtype": label})
    # the same 24-bit data in FLAC (what the workbench exports as 24-bit FLAC)
    sf.write(str(w / "probe_PCM_24_f32.flac"), x, 44100, format="FLAC", subtype="PCM_24")
    entry["files"].append({"file": "probe_PCM_24_f32.flac", "subtype": "PCM_24", "dtype": "f32"})
    # int16 -> PCM_24 (the workbench's non-float path: pipeline int16 then sf.write(..., subtype="PCM_24"))
    i16 = np.clip(np.trunc(x * 32768.0), -32768, 32767).astype(np.int16)
    sf.write(str(w / "probe_PCM_24_i16.wav"), i16, 44100, format="WAV", subtype="PCM_24")
    entry["files"].append({"file": "probe_PCM_24_i16.wav", "subtype": "PCM_24", "dtype": "i16"})
    entry["i16_input"] = save(w / "probe.i16.npy", i16)
    manifest["write"] = entry

    # Peak rules, copied from the Python (numpy 1.26 semantics of the kit):
    rules = []
    rng = np.random.default_rng(5)
    for idx, peak in enumerate([0.0, 1e-4, 0.3, 0.95, 0.99, 0.995, 1.0, 1.0001, 1.7, 5.0]):
        n = 3000
        base = rng.standard_normal(n).astype(np.float32)
        audio = (base / np.abs(base).max() * peak).astype(np.float32) if peak else np.zeros(n, np.float32)
        cname = f"peak{idx}"
        # Pipeline.pipeline tail, int16 branch (infer/vc/pipeline.py ~ lines 454-468)
        a = audio.copy()
        audio_max = np.abs(a).max() / 0.99
        max_int16 = 32768
        if audio_max > 1:
            max_int16 /= audio_max
        a16 = (a * max_int16).astype(np.int16)
        # ... pcm24 branch
        b = np.asarray(audio, dtype=np.float32)
        audio_max_b = np.abs(b).max() / 0.99
        if audio_max_b > 1:
            b = b / audio_max_b
        # vc_single input normalisation (infer/vc/modules.py, 0.95)
        c = audio.copy()
        c_max = np.abs(c).max() / 0.95
        if c_max > 1:
            c /= c_max
        r = out / "write"
        rules.append({"name": cname, "peak": peak, "input": save(r / f"{cname}.in.npy", audio),
                      "int16": save(r / f"{cname}.int16.npy", a16), "pcm24f": save(r / f"{cname}.pcm24f.npy", b),
                      "norm95": save(r / f"{cname}.norm95.npy", c)})
    manifest["rules"] = rules


# ----------------------------------------------------------------------------------------------
# timing
# ----------------------------------------------------------------------------------------------

def stage_bench(out, manifest):
    import infer.audio as ia

    bench = out / "bench"
    sigs = {}
    rate, dur = 48000, 60.0
    for fmt in ("wav16", "wavf32", "flac", "mp3", "ogg", "m4a"):
        name, path = make_source(bench, fmt, rate, 2, dur, seed=99)
        sigs[fmt] = path
    # warm CUDA, cuDNN and the 48k->16k resampler on a different file
    warm_name, warm = make_source(bench / "warm", "wav16", rate, 2, 1.0, seed=1)
    for _ in range(3):
        ia.load_audio(str(warm), 16000)
    import torch
    torch.cuda.synchronize()
    result = {"seconds": dur, "rate": rate, "channels": 2, "gpu": torch.cuda.get_device_name(0), "ultra_s": {}}
    for fmt, path in sigs.items():
        times = []
        for _ in range(7):
            t0 = time.perf_counter()
            ia.load_audio(str(path), 16000)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        result["ultra_s"][fmt] = {"median": statistics.median(times), "min": min(times), "all": times}
        result.setdefault("files", {})[fmt] = str(path)
    (out / "timing.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps({k: round(v["median"], 4) for k, v in result["ultra_s"].items()}))


# ----------------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["full", "fixtures"], default="full")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--stage", choices=["main", "cpu", "bench"], default="main")
    args = parser.parse_args()
    if args.out is None:
        args.out = (Path(tempfile.gettempdir()) / "rvc_audio_golden") if args.mode == "full" else (
            REPO / "crates" / "rvc-audio" / "tests" / "fixtures")
    out = args.out

    if args.stage == "cpu":
        return stage_cpu(out)
    if args.stage == "bench":
        return stage_bench(out, {})

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    manifest = {"mode": args.mode, "files": []}
    if args.mode == "full":
        dur = 2.0
        combos = [(f, r, c) for f in FORMATS_FULL for r in RATES for c in (1, 2)] + [
            ("opus", 48000, 1), ("opus", 48000, 2), ("mp4", 48000, 1), ("mp4", 48000, 2)]
        pairs, rdur = RESAMPLE_PAIRS_FULL, 1.5
    else:
        dur = 0.12
        combos, pairs, rdur = FIXTURE_FILES, RESAMPLE_PAIRS_FIXTURE, 0.1

    files = []
    for fmt, rate, channels in combos:
        name, path = make_source(out / "src", fmt, rate, channels, dur, seed=rate * 3 + channels)
        files.append((name, path, fmt, rate, channels))
    dump_decode(out, files, manifest)
    dump_resample(out, pairs, rdur, manifest, kernel_pairs=None if args.mode == "full" else {(48000, 16000), (8000, 16000)})
    dump_writes(out, manifest)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")

    env = dict(os.environ, RVC_AUDIO_FORCE_CPU="1")
    subprocess.run([sys.executable, "-B", str(SCRIPT), "--stage", "cpu", "--out", str(out)], env=env, check=True)
    if args.mode == "full":
        subprocess.run([sys.executable, "-B", str(SCRIPT), "--stage", "bench", "--out", str(out)], check=True)

    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"{args.mode}: {len(manifest['files'])} files, {total / 1e6:.2f} MB in {out}")
    if args.mode == "fixtures":
        assert total < 2_000_000, "fixtures over the 2 MB budget"


if __name__ == "__main__":
    main()
