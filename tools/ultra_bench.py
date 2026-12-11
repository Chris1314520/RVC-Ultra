"""Measure RVC-Ultra on your own machine, voice and audio.

    runtime\\python.exe tools\\ultra_bench.py --model assets\\weights\\voice.pth --input a.wav b.wav
        [--index logs\\voice\\added_xxx.index] [--pairs 4] [--method rmvpe]

Each run is a fresh process (so model loading and the first conversion count),
alternating Ultra on / Ultra off in the order A B B A ... to cancel out GPU
warm-up and thermal drift. "Off" is RVC_ULTRA=0: every Ultra switch disabled.
At the end it prints the median times and how far the two outputs are apart
(log-mel distance in dB), next to how far "off" is from itself between runs.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def child(args):
    """One arm in its own process: load the voice, convert every input once, report."""
    began = time.perf_counter()
    sys.argv = [sys.argv[0]]
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
    for key, folder in (("rmvpe_root", "assets/rmvpe"), ("index_root", "logs"), ("outside_index_root", "assets/indices")):
        os.environ.setdefault(key, folder)   # as webui.py sets them
    import numpy as np
    import soundfile as sf
    from configs.config import Config
    from infer.vc.modules import VC

    model = Path(args.model).resolve()
    os.environ["weight_root"] = str(model.parent)
    vc = VC(Config())
    vc.get_vc(model.name, 0.33, 0.33)
    loaded = time.perf_counter() - began
    times = []
    for i, source in enumerate(args.input):
        start = time.perf_counter()
        info, (rate, audio) = vc.vc_single(0, source, args.pitch, args.method, args.index or "", 0.75, 0, 1.0, 0.33)
        times.append(time.perf_counter() - start)
        if audio is None:
            raise SystemExit("conversion failed:\n" + str(info))
        sf.write(Path(args.out) / f"{i:02d}.wav", np.asarray(audio), rate)
    print(json.dumps({"load": loaded, "convert": times, "total": time.perf_counter() - began}))


def logmel_db(a, b):
    import librosa
    import numpy as np
    x, rate = librosa.load(a, sr=None)
    y, _ = librosa.load(b, sr=rate)
    n = min(len(x), len(y))
    mel = lambda v: librosa.power_to_db(librosa.feature.melspectrogram(y=v[:n], sr=rate, n_mels=80) + 1e-10)
    return float(np.mean(np.abs(mel(x) - mel(y))))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--input", nargs="+", required=True)
    parser.add_argument("--index", default="")
    parser.add_argument("--method", default="rmvpe")
    parser.add_argument("--pitch", type=int, default=0)
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--child", choices=["on", "off"])
    parser.add_argument("--out")
    args = parser.parse_args()
    args.input = [str(Path(p).resolve()) for p in args.input]
    if args.index:
        args.index = str(Path(args.index).resolve())
    if args.child:
        return child(args)

    work = Path(tempfile.mkdtemp(prefix="rvc-ultra-bench-"))
    order = ["on", "off"] + ["on", "off", "off", "on"] * ((args.pairs + 1) // 2)
    order = order[: 2 + 2 * args.pairs]
    runs = []
    for i, arm in enumerate(order):
        out = work / f"{i:02d}-{arm}"
        out.mkdir()
        env = dict(os.environ, RVC_ULTRA="1" if arm == "on" else "0")
        command = [sys.executable, __file__, "--child", arm, "--out", str(out), "--model", args.model,
                   "--method", args.method, "--pitch", str(args.pitch), "--input", *args.input]
        if args.index:
            command += ["--index", args.index]
        started = time.perf_counter()
        result = subprocess.run(command, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if result.returncode:
            sys.exit(result.stderr[-4000:])
        report = json.loads(result.stdout.strip().splitlines()[-1])
        report.update(arm=arm, wall=time.perf_counter() - started, out=str(out), warmup=i < 2)
        runs.append(report)
        print(f"{'warm-up ' if i < 2 else ''}{arm:>3}: {sum(report['convert']):7.3f} s converting, "
              f"{report['wall']:7.3f} s with start-up", flush=True)

    scored = [r for r in runs if not r["warmup"]]
    med = lambda arm, key: statistics.median(key(r) for r in scored if r["arm"] == arm)
    convert = {arm: med(arm, lambda r: sum(r["convert"])) for arm in ("off", "on")}
    wall = {arm: med(arm, lambda r: r["wall"]) for arm in ("off", "on")}
    offs = [r for r in scored if r["arm"] == "off"]
    ons = [r for r in scored if r["arm"] == "on"]
    files = sorted(p.name for p in Path(offs[0]["out"]).glob("*.wav"))
    drift = statistics.mean(logmel_db(Path(offs[0]["out"]) / f, Path(offs[-1]["out"]) / f) for f in files)
    change = statistics.mean(logmel_db(Path(offs[0]["out"]) / f, Path(ons[0]["out"]) / f) for f in files)
    print()
    print(f"converting   off {convert['off']:.3f} s   on {convert['on']:.3f} s   x{convert['off'] / convert['on']:.2f}")
    print(f"with start   off {wall['off']:.3f} s   on {wall['on']:.3f} s   x{wall['off'] / wall['on']:.2f}")
    print(f"output       on vs off {change:.3f} dB log-mel   (off vs off between runs: {drift:.3f} dB)")
    print(f"raw results  {work}")
    (work / "results.json").write_text(json.dumps(runs, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
