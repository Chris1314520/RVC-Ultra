"""RVC's own analysis half (PyTorch): pitch (RMVPE) and v2 content features (HuBERT),
timed the same way as rvc-rs.

python torch_analysis.py <repo> <rmvpe.pt> <hubert_base folder> <ultra|official> <runs> <out_dir|-> <16 kHz wav>...

ultra: RVC-Ultra's offline settings; official: RVC's code with them off. Both run
eagerly (RVC_CUDA_GRAPH=0), as RVC does for every file of a new length. Prints
one JSON object like rvc-rs; with an out_dir, writes <stem>.f0 (f64) and
<stem>.content (f32, 768 per frame), little-endian.
"""
import json
import os
import sys
import time

START = time.perf_counter()
repo, pt, hubert_dir, mode, runs, out = sys.argv[1:7]
runs, inputs = int(runs), sys.argv[7:]
os.environ["RVC_CUDA_GRAPH"] = "0"
if mode == "ultra":
    os.environ.update(RVC_RMVPE_ACCEL="tiled_native", RVC_RMVPE_COMPACT_DECODE="1")
elif mode == "official":
    os.environ["RVC_ULTRA"] = "0"
else:
    sys.exit("mode must be ultra or official")
sys.path.insert(0, repo)
os.chdir(repo)
sys.argv = [sys.argv[0]]

import numpy as np
import soundfile as sf
import torch
from infer.hubert import HubertModelWithFinalProj, extract_hubert_features
from infer.rmvpe import RMVPE


def timed(f):
    torch.cuda.synchronize()
    t = time.perf_counter()
    with torch.no_grad():
        value = f()
    torch.cuda.synchronize()
    return value, (time.perf_counter() - t) * 1000


init_ms = (time.perf_counter() - START) * 1000   # interpreter + imports
rmvpe, pitch_load = timed(lambda: RMVPE(pt, is_half=True, device="cuda:0"))
hubert, content_load = timed(lambda: HubertModelWithFinalProj.from_pretrained(
    hubert_dir, local_files_only=True, torch_dtype=torch.float16).to("cuda:0").eval())

files, first_result = {}, None
for path in inputs:
    audio = sf.read(path, dtype="float32")[0]
    source = torch.from_numpy(audio).half().view(1, -1)
    pitch = lambda: rmvpe.infer_from_audio(audio, thred=0.03)
    content = lambda: extract_hubert_features(hubert, source.to("cuda:0"), "v2", offline=True)[0].float().cpu().numpy()
    report = {"seconds": len(audio) / 16000, "pitch": {"ms": []}, "content": {"ms": []}}
    for run in range(runs + 1):
        for name, part in (("pitch", pitch), ("content", content)):
            value, t = timed(part)
            if run == 0:
                report[name].update(first_ms=t, frames=len(value))
                if out != "-":
                    os.makedirs(out, exist_ok=True)
                    stem = os.path.splitext(os.path.basename(path))[0]
                    kind = "<f8" if name == "pitch" else "<f4"
                    np.asarray(value, dtype=kind).tofile(os.path.join(out, f"{stem}.{'f0' if name == 'pitch' else 'content'}"))
            else:
                report[name]["ms"].append(t)
        first_result = first_result or (time.perf_counter() - START) * 1000
    files[os.path.basename(path)] = report
print(json.dumps({"device": "torch-" + mode, "accel": rmvpe.rmvpe_accel_mode, "init_ms": init_ms,
                  "load_ms": {"pitch": pitch_load, "content": content_load}, "first_result_ms": first_result,
                  "files": files}))
