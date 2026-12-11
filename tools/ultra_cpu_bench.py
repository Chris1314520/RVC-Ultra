"""Self-contained before/after benchmark that needs no downloaded weights.

    python tools/ultra_cpu_bench.py --assets /tmp/rvc-bench [--runs 5] [--threads 4] [--json out.json]
    python tools/ultra_cpu_bench.py --assets /tmp/rvc-bench --dump out.npz   # outputs for equivalence checks

Builds (once, seeded) a random-weight RVC v2 48k voice, a random HuBERT/ContentVec,
a random RMVPE and a trained IVF,Flat index of the same shape RVC's own
train_index.py writes. Weights do not change how long the network takes, so the
timings describe the code, not the voice; output is noise, so audio quality is
checked separately by comparing outputs between two checkouts (--dump).

Runs on whatever device configs.config.Config picks (CPU in a cloud container).
Stages come from Pipeline's own `times` (content = HuBERT + index, pitch, synthesis)
plus `index_load` (faiss.read_index + reconstruct_n, paid by every conversion in
official RVC) and `batch` (VC.vc_multi over N files written to disk).

Point --root at another checkout to run the same harness against that code.
"""
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]


def build_assets(folder, seed=1234):
    import numpy as np
    import torch
    from transformers import HubertConfig

    folder.mkdir(parents=True, exist_ok=True)
    done = folder / "done.json"
    if done.is_file():
        return json.loads(done.read_text())
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    from infer.hubert import HubertModelWithFinalProj
    from infer.module.models import SynthesizerTrnMs768NSFsid
    from infer.rmvpe import E2E

    hubert_dir = folder / "hubert_base"
    cfg = HubertConfig(classifier_proj_size=256)
    HubertModelWithFinalProj(cfg).save_pretrained(hubert_dir)
    from transformers import Wav2Vec2FeatureExtractor
    Wav2Vec2FeatureExtractor(do_normalize=False, return_attention_mask=False).save_pretrained(hubert_dir)

    (folder / "rmvpe").mkdir(exist_ok=True)
    torch.save(E2E(4, 1, (2, 2)).state_dict(), folder / "rmvpe" / "rmvpe.pt")

    model = json.loads((HERE / "configs" / "v2" / "48k.json").read_text())
    data, m = model["data"], model["model"]
    config = [
        data["filter_length"] // 2 + 1, 32, m["inter_channels"], m["hidden_channels"], m["filter_channels"],
        m["n_heads"], m["n_layers"], m["kernel_size"], m["p_dropout"], m["resblock"],
        m["resblock_kernel_sizes"], m["resblock_dilation_sizes"], m["upsample_rates"],
        m["upsample_initial_channel"], m["upsample_kernel_sizes"], m["spk_embed_dim"], m["gin_channels"],
        data["sampling_rate"],
    ]
    net = SynthesizerTrnMs768NSFsid(*config, is_half=False)
    weight = {k: v.half() for k, v in net.state_dict().items() if "enc_q" not in k}
    (folder / "weights").mkdir(exist_ok=True)
    torch.save({"weight": weight, "config": config, "f0": 1, "version": "v2", "info": "bench"},
               folder / "weights" / "bench.pth")

    import faiss
    # Roughly a 10-minute dataset at 50 frames/s, as train_index.py sizes it.
    vectors = rng.standard_normal((30000, 768)).astype("float32")
    n_ivf = min(int(16 * np.sqrt(vectors.shape[0])), vectors.shape[0] // 39)
    index = faiss.index_factory(768, "IVF%s,Flat" % n_ivf)
    faiss.extract_index_ivf(index).nprobe = 1
    index.train(vectors)
    index.add(vectors)
    (folder / "logs").mkdir(exist_ok=True)
    faiss.write_index(index, str(folder / "logs" / ("added_IVF%s_Flat_nprobe_1_bench_v2.index" % n_ivf)))

    import soundfile as sf
    (folder / "audio").mkdir(exist_ok=True)
    clips = {}
    for name, seconds in (("short", 5.1), ("long", 60.3)):
        sr = 16000
        t = np.arange(int(seconds * sr)) / sr
        f0 = 180 + 60 * np.sin(2 * np.pi * 0.7 * t) + 20 * np.sin(2 * np.pi * 3.1 * t)
        phase = 2 * np.pi * np.cumsum(f0) / sr
        voiced = (np.sin(2 * np.pi * 0.4 * t) > -0.6).astype(float)
        wave = sum(np.sin(k * phase) / k for k in range(1, 12)) * voiced
        wave = 0.3 * wave / np.abs(wave).max() + 0.01 * rng.standard_normal(t.size)
        path = folder / "audio" / ("%s.wav" % name)
        sf.write(path, wave.astype("float32"), sr)
        clips[name] = str(path)
    info = {"index": str(next((folder / "logs").glob("*.index"))), "clips": clips}
    done.write_text(json.dumps(info))
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--assets", required=True)
    parser.add_argument("--root", default=str(HERE), help="checkout whose code is benchmarked")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--batch", type=int, default=6, help="files in the vc_multi run (0 to skip)")
    parser.add_argument("--format", default="wav")
    parser.add_argument("--clips", nargs="+", default=["short", "long"])
    parser.add_argument("--json")
    parser.add_argument("--dump", help="write one seeded output per clip to this .npz and exit")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    sys.argv = [sys.argv[0]]
    sys.path.insert(0, str(root))
    os.chdir(root)
    assets = Path(args.assets).resolve()
    os.environ["rmvpe_root"] = str(assets / "rmvpe")
    os.environ["weight_root"] = str(assets / "weights")
    os.environ["index_root"] = str(assets / "logs")
    os.environ["outside_index_root"] = str(assets / "logs")  # webui.py always sets both
    os.environ.setdefault("RVC_OFFLINE_FEATURE_CACHE", "0")

    import numpy as np
    import torch
    if args.threads:
        torch.set_num_threads(args.threads)
    info = build_assets(assets)

    import infer.hubert as hubert
    hubert.HUBERT_MODEL_PATH = assets / "hubert_base"
    from configs.config import Config
    from infer.audio import load_audio
    from infer.vc.modules import VC
    from infer import ultra

    vc = VC(Config())
    vc.get_vc("bench.pth", 0.33, 0.33)
    vc.hubert_model = hubert.load_hubert_model(vc.config.device, vc.config.is_half)
    index = info["index"]

    def sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def convert(audio, pitch=0):
        times = [0.0, 0.0, 0.0]
        sync()
        start = time.perf_counter()
        with ultra.offline():
            out = vc.pipeline.pipeline(vc.hubert_model, vc.net_g, 0, audio, times, pitch, "rmvpe", index,
                                       0.75, vc.if_f0, vc.tgt_sr, 0, 1.0, vc.version, 0.33)
        sync()
        return out, dict(content=times[0], pitch=times[1], synthesis=times[2],
                         total=time.perf_counter() - start)

    audios = {}
    for name in args.clips:
        audio = load_audio(info["clips"][name], 16000)
        audios[name] = audio / max(1.0, float(np.abs(audio).max()) / 0.95)

    if args.dump:
        result = {}
        for name, audio in audios.items():
            convert(audio)
            torch.manual_seed(0)
            result[name] = convert(audio)[0]
        np.savez(args.dump, **result)
        print("wrote", args.dump)
        return

    import faiss
    report = {"device": str(vc.config.device), "threads": torch.get_num_threads(), "stages": {}}
    load = []
    for _ in range(args.runs):
        start = time.perf_counter()
        ix = faiss.read_index(index)
        ix.reconstruct_n(0, ix.ntotal)
        load.append(time.perf_counter() - start)
    report["index_load"] = statistics.median(load)

    for name, audio in audios.items():
        convert(audio)  # warm-up for this length
        runs = [convert(audio)[1] for _ in range(args.runs)]
        report["stages"][name] = {k: statistics.median(r[k] for r in runs) for k in runs[0]}
        report["stages"][name]["seconds"] = len(audio) / 16000

    if args.batch:
        import shutil
        import tempfile
        work = Path(tempfile.mkdtemp(prefix="rvc-batch-"))
        src = work / "in"
        src.mkdir()
        names = list(info["clips"])
        for i in range(args.batch):
            shutil.copy(info["clips"][names[i % len(names)]], src / ("%02d.wav" % i))
        walls = []
        for _ in range(max(1, args.runs // 2)):
            dst = work / "out"
            shutil.rmtree(dst, ignore_errors=True)
            sync()
            start = time.perf_counter()
            for _ in vc.vc_multi(0, str(src), str(dst), None, 0, "rmvpe", index, 0.75, 0, 1.0, 0.33, args.format):
                pass
            sync()
            walls.append(time.perf_counter() - start)
            if len(list(dst.iterdir())) != args.batch:
                raise RuntimeError("batch wrote %d of %d files" % (len(list(dst.iterdir())), args.batch))
        report["batch"] = {"files": args.batch, "format": args.format, "wall": statistics.median(walls)}
        shutil.rmtree(work, ignore_errors=True)

    text = json.dumps(report, indent=2)
    print(text)
    if args.json:
        Path(args.json).write_text(text)


if __name__ == "__main__":
    main()
