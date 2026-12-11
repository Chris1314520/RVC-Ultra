"""Optional Rust CPU kernels. All formats and model execution remain upstream."""
import ctypes
from functools import lru_cache
import logging
import os
from pathlib import Path
import sys

import numpy as np

log = logging.getLogger(__name__)
_ENABLE = os.environ.get("RVC_RUST_ACCEL", "1") == "1"
_P = ctypes.c_void_p
_N = ctypes.c_size_t


@lru_cache(maxsize=1)
def _library():
    if not _ENABLE:
        return None
    name = {
        "win32": "rvc_studio_kernels.dll",
        "linux": "librvc_studio_kernels.so",
        "darwin": "librvc_studio_kernels.dylib",
    }.get(sys.platform)
    if name is None:
        return None
    target = Path(__file__).resolve().with_name(name)
    if not target.is_file():
        return None
    try:
        lib = ctypes.CDLL(os.fspath(target))
        lib.rvc_kernels_abi.argtypes = []
        lib.rvc_kernels_abi.restype = ctypes.c_uint32
        if lib.rvc_kernels_abi() != 1:
            raise ValueError("unexpected kernel ABI")
        lib.rvc_weighted_mix.argtypes = [_P, _N, _N, _P, _P, _N, _N, _P]
        lib.rvc_weighted_mix.restype = ctypes.c_int
        lib.rvc_split_points.argtypes = [_P, _N, _N, _N, _N, _P, _N]
        lib.rvc_split_points.restype = ctypes.c_int
        return lib
    except (OSError, ValueError, AttributeError) as error:
        log.warning("RVC Rust kernels unavailable; using NumPy: %s", error)
        return None


def _ready(array, dtype, rank):
    return (
        isinstance(array, np.ndarray)
        and array.ndim == rank
        and array.dtype == dtype
        and array.flags.c_contiguous
        and array.flags.aligned
    )


def weighted_mix(vectors, ids, weights):
    lib = _library()
    if (
        lib is not None
        and _ready(vectors, np.float32, 2)
        and _ready(ids, np.int64, 2)
        and _ready(weights, np.float32, 2)
        and vectors.shape[1] in (256, 768)
        and ids.shape == weights.shape
        and ids.shape[0] > 0
        and ids.shape[1] == 8
    ):
        # The native routine reads/writes initialized slices. Both caller and
        # kernel own only the output row, not the N x 8 x D temporaries.
        out = np.zeros((ids.shape[0], vectors.shape[1]), dtype=np.float32)
        ok = lib.rvc_weighted_mix(
            vectors.ctypes.data, vectors.shape[0], vectors.shape[1],
            ids.ctypes.data, weights.ctypes.data, ids.shape[0], ids.shape[1], out.ctypes.data,
        )
        if ok:
            return out
    return np.sum(vectors[ids] * np.expand_dims(weights, axis=2), axis=1)


def split_points(audio, padded, window, center, query):
    count = (audio.shape[0] - 1) // center if center > 0 else 0
    if center > 0 and count == 0:
        return []
    lib = _library()
    if (
        lib is not None
        # SciPy filtfilt returns a negative-stride view. The raw audio is
        # used only for its length; the FFI reads the separately padded buffer.
        and isinstance(audio, np.ndarray)
        and audio.ndim == 1
        and audio.dtype == np.float64
        and _ready(padded, np.float64, 1)
        and window > 0 and window % 2 == 0
        and 0 < query <= center
        and count > 0
        and padded.size == audio.size + window
    ):
        out = np.zeros(count, dtype=np.int64)
        if lib.rvc_split_points(
            padded.ctypes.data, audio.shape[0], window, center, query, out.ctypes.data, count
        ):
            return out.tolist()
    audio_sum = np.zeros_like(audio)
    for i in range(window):
        audio_sum += np.abs(padded[i : i - window])
    result = []
    for t in range(center, audio.shape[0], center):
        region = audio_sum[t - query : t + query]
        result.append(t - query + np.where(region == region.min())[0][0])
    return result
