"""Where RVC-Ultra saves time, stage by stage.

    runtime\\python.exe tools\\ultra_stages.py --model voice.pth --input a.wav [--index x.index] [--pairs 4] [--runs 3]

Ultra off and Ultra on each run in their own process (so only one voice sits in
GPU memory), in the order off on on off ... For every input a process converts
once to warm up, then `--runs` more times, timing RVC's three stages: content
features (HuBERT + index), pitch (F0) and synthesis (generator + vocoder). The
feature cache is off for this part so every conversion does the full work.
Official RVC runs eagerly here (RVC_CUDA_GRAPH=0), as it does for every file of
a new length; tools/ultra_bench.py compares against official defaults instead.

Then it re-exports the same take with a different pitch each time, which is what
tuning in an editor looks like: with Ultra the take's pitch and content analysis
are reused, official RVC computes them again.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGES = ("content", "pitch", "synthesis", "total")


def child(args):
    sys.argv = [sys.argv[0]]
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
    for key, folder in (("rmvpe_root", "assets/rmvpe"), ("index_root", "logs"), ("outside_index_root", "assets/indices")):
        os.environ.setdefault(key, folder)   # as webui.py sets them
    os.environ["RVC_OFFLINE_FEATURE_CACHE"] = "0"
    import numpy as np
    import torch
    from configs.config import Config
    from infer.audio import load_audio
    from infer.vc.modules import VC
    from infer.vc.utils import load_hubert
    from infer import ultra

    model = Path(args.model)
    os.environ["weight_root"] = str(model.parent)
    vc = VC(Config())
    vc.get_vc(model.name, 0.33, 0.33)
    vc.hubert_model = load_hubert(vc.config)

    def convert(audio, pitch=0):
        times = [0.0, 0.0, 0.0]
        torch.cuda.synchronize()
        start = time.perf_counter()
        with ultra.offline():
            vc.pipeline.pipeline(vc.hubert_model, vc.net_g, 0, audio, times, pitch, args.method, args.index,
                                 0.75 if args.index else 0, vc.if_f0, vc.tgt_sr, 0, 1.0, vc.version, 0.33)
        torch.cuda.synchronize()
        return dict(zip(STAGES, (*times, time.perf_counter() - start)))

    report = {}
    for source in args.input:
        audio = load_audio(source, 16000)
        audio = audio / max(1.0, float(np.abs(audio).max()) / 0.95)
        vc.pipeline.use_offline_analysis_cache(False)
        convert(audio)                                   # warm-up for this length
        full = [convert(audio) for _ in range(args.runs)]
        if args.child == "on":
            vc.pipeline.use_offline_analysis_cache(True)
            convert(audio)                               # the first export of the take
        again = [convert(audio, pitch=2 + i)["total"] for i in range(args.runs)]
        report[Path(source).name] = {"seconds": len(audio) / 16000, "full": full, "reexport": again}
        torch.cuda.empty_cache()
    print(json.dumps(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--input", nargs="+", required=True)
    parser.add_argument("--index", default="")
    parser.add_argument("--method", default="rmvpe")
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--json")
    parser.add_argument("--child", choices=["on", "off"])
    args = parser.parse_args()
    args.model = str(Path(args.model).resolve())
    args.input = [str(Path(p).resolve()) for p in args.input]
    args.index = str(Path(args.index).resolve()) if args.index else ""
    if args.child:
        return child(args)

    rows = {"off": [], "on": []}
    for arm in (["off", "on", "on", "off"] * args.pairs)[: 2 * args.pairs]:
        env = dict(os.environ, RVC_ULTRA="1" if arm == "on" else "0")
        if arm == "off":
            env["RVC_CUDA_GRAPH"] = "0"
        command = [sys.executable, __file__, "--child", arm, "--model", args.model, "--method", args.method,
                   "--runs", str(args.runs), "--input", *args.input]
        if args.index:
            command += ["--index", args.index]
        result = subprocess.run(command, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if result.returncode:
            sys.exit(result.stderr[-4000:])
        rows[arm].append(json.loads(result.stdout.strip().splitlines()[-1]))
        print(f"  {arm:>3} process done", flush=True)

    report = {"stages": {}, "reexport": {}}
    for source in args.input:
        name = Path(source).name
        full = {arm: [r for run in rows[arm] for r in run[name]["full"]] for arm in rows}
        med = {arm: {k: statistics.median(r[k] for r in full[arm]) for k in STAGES} for arm in full}
        report["stages"][name] = {"seconds": rows["off"][0][name]["seconds"], "median": med, "runs": full}
        again = {arm: [t for run in rows[arm] for t in run[name]["reexport"]] for arm in rows}
        report["reexport"][name] = again
        print(f"{name} ({report['stages'][name]['seconds']:.1f} s)")
        for key in STAGES:
            off, on = med["off"][key], med["on"][key]
            print(f"  {key:9s} off {off * 1000:8.1f} ms   on {on * 1000:8.1f} ms   x{off / on:.2f}")
        off, on = statistics.median(again["off"]), statistics.median(again["on"])
        print(f"  re-export with new pitch: off {off * 1000:.1f} ms   on {on * 1000:.1f} ms   x{off / on:.2f}")
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
