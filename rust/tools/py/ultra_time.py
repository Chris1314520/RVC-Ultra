"""Time RVC-Ultra's whole offline conversion of one file, the yardstick for rvc-rs's
`golden --end-to-end` speed line (run both back to back: the GPU's other load moves
both numbers).

    <kit>\\runtime\\python.exe -B ultra_time.py --repo <RVC-Ultra> --assets <kit>\\assets
        --model voice.pth --input take.wav [--index voice.index] [--key 0] [--runs 3]

Each run is `vc_single`'s work: load and normalise the input, then `Pipeline.pipeline`
inside `ultra.offline()` with the analysis cache off, so every run extracts pitch and
features again. The first run (model loading, cuDNN warm-up) is reported apart; the
rest give the median. Prints one JSON line.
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
    parser.add_argument("--repo", required=True)
    parser.add_argument("--assets", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--index", default="")
    parser.add_argument("--key", type=int, default=0)
    parser.add_argument("--index-rate", type=float, default=0.75)
    parser.add_argument("--protect", type=float, default=0.33)
    parser.add_argument("--rms-mix-rate", type=float, default=0.25)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()

    repo, assets, model = Path(args.repo).resolve(), Path(args.assets).resolve(), Path(args.model).resolve()
    sys.argv = [sys.argv[0]]                      # configs.config parses the command line
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    os.environ["rmvpe_root"] = str(assets / "rmvpe")
    os.environ["weight_root"] = str(model.parent)
    os.environ["RVC_OFFLINE_FEATURE_CACHE"] = "0"

    import torch
    import infer.hubert
    import infer.vc.pipeline as pipeline_module
    from configs.config import Config
    from infer import ultra
    from infer.audio import load_audio
    from infer.vc.modules import VC
    from infer.vc.utils import load_hubert

    infer.hubert.HUBERT_MODEL_PATH = assets / "hubert_base"
    faiss = pipeline_module.faiss

    class FaissProxy:
        # faiss.read_index cannot open non-ASCII paths on Windows (the pipeline would then
        # silently skip the index); read through Python's file object, as the workbench does.
        def __getattr__(self, name):
            return getattr(faiss, name)

        @staticmethod
        def read_index(path):
            with open(path, "rb") as source:
                return faiss.read_index(faiss.PyCallbackIOReader(source.read))

    pipeline_module.faiss = FaissProxy()
    vc = VC(Config())
    vc.get_vc(model.name, args.protect, args.protect)
    vc.hubert_model = load_hubert(vc.config)
    vc.pipeline.use_offline_analysis_cache(False)

    def convert():
        start = time.perf_counter()
        audio = load_audio(args.input, 16000)
        peak = np.abs(audio).max() / 0.95
        if peak > 1:
            audio /= peak
        times = [0.0, 0.0, 0.0]
        with ultra.offline():
            vc.pipeline.pipeline(
                vc.hubert_model, vc.net_g, 0, audio, times, args.key, "rmvpe", args.index,
                args.index_rate, vc.if_f0, vc.tgt_sr, 0, args.rms_mix_rate, vc.version, args.protect)
        torch.cuda.synchronize()
        return time.perf_counter() - start, times

    first, _ = convert()
    if args.runs == 0:  # a cold start only (time the whole process from outside)
        print(json.dumps({"first_s": round(first, 3)}))
        return
    runs = [convert() for _ in range(args.runs)]
    walls = [w for w, _ in runs]
    median = sorted(walls)[(len(walls) - 1) // 2]   # a run of its own (the lower middle one)
    _, parts = runs[walls.index(median)]
    print(json.dumps({
        "first_s": round(first, 3),
        "median_s": round(median, 3),
        "runs_s": [round(w, 3) for w in walls],
        "features_s": round(parts[0], 3), "pitch_s": round(parts[1], 3), "synthesis_s": round(parts[2], 3),
    }))


if __name__ == "__main__":
    main()
