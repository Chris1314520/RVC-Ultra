"""RVC-Ultra switches.

Every speedup in RVC-Ultra is read from an environment variable at the moment it
is used, so a value the user sets always wins. Offline conversion in the WebUI
runs inside `offline()`, which supplies the Ultra defaults only for the duration
of that conversion. Preprocessing and the realtime window never see them and
behave exactly like official RVC. Training skips work whose results are never used
and replays the discriminator from CUDA graphs (train/ultra_train.py); the weights
it learns are unchanged.

    RVC_ULTRA=0              official behaviour everywhere: offline conversion and training
    RVC_ULTRA_CUDA_GRAPH=1   keep official RVC's CUDA Graph replay for offline conversion
    RVC_ULTRA_TRAIN_GRAPH=0  train without the discriminator CUDA graphs

Official RVC turns CUDA Graph on when the GPU supports it. A graph is captured
for each new audio length, so it pays off only when the same length is converted
again and again; every new file pays a fresh capture. Ultra converts offline
eagerly instead, which is also what lets its other switches run (they step aside
whenever a graph is in use).
"""
from contextlib import contextmanager
import os

__version__ = "1.1.0"

# Switch -> value used when the user has not set it.
OFFLINE_DEFAULTS = {
    "RVC_RUST_ACCEL": "1",               # Rust kernels for index mixing and split points
    "RVC_SYNTH_DENSE_REL_LAYOUT": "1",   # dense relative-attention layout in the synthesizer
    "RVC_VOCODER_CUDA_LAYOUT": "full",   # channels-last FP16 vocoder convolutions
    "RVC_VOCODER_CENTER_ONLY": "1",      # vocode only the kept centre of each chunk
    "RVC_RMVPE_ACCEL": "tiled_native",   # tiled RMVPE with native BatchNorm statistics
    "RVC_RMVPE_COMPACT_DECODE": "1",     # decode pitch from the compact salience map
    "RVC_HUBERT_V1_PREFIX": "1",         # run only the HuBERT layers v1 voices use
    "RVC_OFFLINE_WORKSPACE_REUSE": "1",  # keep CUDA buffers between chunks of one file
    "RVC_OFFLINE_FEATURE_CACHE": "1",    # reuse pitch/features when the same take is re-converted
}


def enabled():
    return os.environ.get("RVC_ULTRA", "1") == "1"


def eager():
    return enabled() and os.environ.get("RVC_ULTRA_CUDA_GRAPH") != "1"


def value(name):
    """The switch as it applies to offline conversion right now."""
    if name in os.environ:
        return os.environ[name]
    return OFFLINE_DEFAULTS[name] if enabled() else "0"


@contextmanager
def offline():
    """Apply the Ultra defaults for one offline conversion, then restore the environment."""
    added = [name for name in OFFLINE_DEFAULTS if name not in os.environ]
    for name in added:
        os.environ[name] = value(name)
    graph = os.environ.get("RVC_CUDA_GRAPH")
    if eager():
        os.environ["RVC_CUDA_GRAPH"] = "0"
    try:
        yield
    finally:
        for name in added:
            os.environ.pop(name, None)
        if graph is None:
            os.environ.pop("RVC_CUDA_GRAPH", None)
        else:
            os.environ["RVC_CUDA_GRAPH"] = graph


def prepare(net_g, pipeline, device):
    """Per-voice setup that the switches above cannot do lazily."""
    pipeline.reuse_cuda_workspace = value("RVC_OFFLINE_WORKSPACE_REUSE") == "1"
    pipeline.use_offline_analysis_cache(value("RVC_OFFLINE_FEATURE_CACHE") == "1")
    if value("RVC_VOCODER_CUDA_LAYOUT") == "full":
        from tools.cuda_graph import cuda_graph_enabled
        from infer.module.vocoder_cuda import prepare_vocoder_cuda
        with offline():
            if not cuda_graph_enabled(device):
                prepare_vocoder_cuda(net_g.dec)
