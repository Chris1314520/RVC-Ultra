"""Make the 16 kHz mono test clips (float32 WAV) for the RMVPE trial.

python make_audio.py <out_dir> <recording.wav> <folder of exported clips>
short.wav: first 5 s of the recording; long.wav: the exported clips joined, cut to 60 s.
Both arms (PyTorch and Rust) read these same files.
"""
import glob
import os
import sys

import librosa
import numpy as np
import soundfile as sf

out, rec, folder = sys.argv[1], sys.argv[2], sys.argv[3]


def load16(path):
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    return librosa.resample(audio.mean(axis=1), orig_sr=sr, target_sr=16000).astype(np.float32)


short = load16(rec)[: 5 * 16000]
long = np.concatenate([load16(p) for p in sorted(glob.glob(os.path.join(folder, "*.wav")))])[: 60 * 16000]
for name, audio in (("short.wav", short), ("long.wav", long)):
    sf.write(os.path.join(out, name), audio, 16000, subtype="FLOAT")
    print(name, len(audio) / 16000, "s", float(np.abs(audio).max()))
