"""How reproducible is RVC-Ultra's own synthesis, and how fast is it? The yardstick for
rvc-golden's synthesis checks (crates/rvc-golden/src/synth_checks.rs).

    <kit>\\runtime\\python.exe -B synth_floor.py <RVC-Ultra repo> [--runs N] <recording dir>...

For every chunk of every recording (made by golden_dump.py) it re-runs Ultra's own
PyTorch modules in the offline configuration (`ultra.offline()`: dense relative-attention
layout, channels-last FP16 vocoder convolutions, centre-only vocoding) on the recorded
inputs with the recorded noise draws, and reports

  floor   relative RMS error of that re-run against the recording, for z (acoustic model),
          the vocoder given the recorded z, and the audio of the whole chunk. The recording
          and the re-run are the same code on the same GPU, so this is the part of the
          difference that no other implementation can be expected to beat.
  speed   median wall time of `net_g.infer(..)` with PyTorch's own noise (acoustic model and
          vocoder, CUDA-synchronised, result copied to the host as Pipeline.vc does).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("repo")
parser.add_argument("recordings", nargs="+")
parser.add_argument("--runs", type=int, default=5)
args = parser.parse_args()
sys.path.insert(0, args.repo)
os.chdir(args.repo)
sys.argv = [sys.argv[0]]
import numpy as np
import torch

from infer import ultra
from infer.module.models import (
    SynthesizerTrnMs256NSFsid, SynthesizerTrnMs256NSFsid_nono,
    SynthesizerTrnMs768NSFsid, SynthesizerTrnMs768NSFsid_nono,
)
from infer.module.vocoder_cuda import prepare_vocoder_cuda

DEVICE = "cuda"


def load_voice(path):
    """As VC.get_vc does, then Ultra's per-voice set-up (channels-last vocoder)."""
    cpt = torch.load(path, map_location="cpu")
    cpt["config"][-3] = cpt["weight"]["emb_g.weight"].shape[0]
    f0, version = int(cpt.get("f0", 1)), cpt.get("version", "v1")
    cls = {("v1", 1): SynthesizerTrnMs256NSFsid, ("v1", 0): SynthesizerTrnMs256NSFsid_nono,
           ("v2", 1): SynthesizerTrnMs768NSFsid, ("v2", 0): SynthesizerTrnMs768NSFsid_nono}[(version, f0)]
    net_g = cls(*cpt["config"], is_half=True)
    del net_g.enc_q
    net_g.load_state_dict(cpt["weight"], strict=False)
    net_g = net_g.eval().to(DEVICE).half()
    with ultra.offline():
        prepare_vocoder_cuda(net_g.dec)
    return net_g, bool(f0)


class Recording:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.manifest = json.loads((self.folder / "manifest.json").read_text(encoding="utf-8"))
        self.entries = {a["name"]: a for a in self.manifest["arrays"]}

    def get(self, name):
        a = self.entries[name]
        return torch.from_numpy(np.fromfile(self.folder / a["file"], dtype=np.dtype(a["dtype"])).reshape(a["shape"]).copy()).to(DEVICE)


def rel(a, b):
    a, b = a.float(), b.float()
    return float(((a - b).pow(2).sum() / b.pow(2).sum()).sqrt())


def timed(function, runs):
    function()
    torch.cuda.synchronize()
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        function()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
    return sorted(times)[len(times) // 2]


def main():
    for folder in args.recordings:
        rec = Recording(folder)
        m = rec.manifest
        net_g, f0 = load_voice(m["paths"]["model"])
        pad = m["pipeline"]["t_pad_tgt"]
        center = f0 and net_g.dec.offline_center_halo >= 0
        print("==", folder, "| f0" if f0 else "| no f0", "| centre-only" if center else "")
        for c in range(m["chunks"]):
            get = lambda n: rec.get(f"c{c}.{n}")
            phone, lengths, sid = get("synth.phone"), get("synth.lengths"), get("synth.sid")
            pitch, pitchf = (get("synth.pitch"), get("synth.pitchf")) if f0 else (None, None)
            frames = phone.shape[1]
            noise = [get("noise.0")] + ([get("noise.1")] if f0 else [])

            def infer(replay):
                """net_g.infer as Pipeline.vc calls it; `replay` feeds the recorded noise draws."""
                draws = iter(noise)
                saved = torch.randn_like
                if replay:
                    torch.randn_like = lambda t, *a, **k: next(draws)
                try:
                    with torch.no_grad(), ultra.offline():
                        if f0 and center:
                            return net_g.infer(phone, lengths, pitch, pitchf, sid, offline_pad_samples=pad)
                        if f0:
                            return net_g.infer(phone, lengths, pitch, pitchf, sid)
                        return net_g.infer(phone, lengths, sid)
                finally:
                    torch.randn_like = saved

            audio, x_mask, (z, *_rest) = infer(True)
            # z here is flow's output before the mask; the recording holds z * x_mask
            out = {
                "z (acoustic model)": rel(z * x_mask, get("vocoder.input")),
                "audio (whole chunk)": rel(audio, get("synth.output")),
            }
            with torch.no_grad(), ultra.offline():
                g = net_g.emb_g(sid).unsqueeze(-1)
                draws = iter(noise[1:])
                saved = torch.randn_like
                torch.randn_like = lambda t, *a, **k: next(draws)
                try:
                    x = get("vocoder.input")
                    if f0 and center:
                        voc = net_g.dec(x, get("vocoder.f0"), g=g, offline_pad_samples=pad)
                    elif f0:
                        voc = net_g.dec(x, get("vocoder.f0"), g=g)
                    else:
                        voc = net_g.dec(x, g=g)
                finally:
                    torch.randn_like = saved
            out["vocoder (recorded z)"] = rel(voc, get("vocoder.output"))
            seconds = frames * 0.01
            t = timed(lambda: infer(False)[0][0, 0].data.cpu().float().numpy(), args.runs)
            print(f"  c{c}: {seconds:.1f}s of audio, frames {frames}")
            for name, value in out.items():
                print(f"     floor {name:<24} rel RMS {value:.3e}")
            print(f"     speed  net_g.infer + copy to host: {t * 1e3:.0f} ms ({seconds / t:.0f}x real time)")
        del net_g
        torch.cuda.empty_cache()


main()
