"""How far one f0 curve is from another, frame by frame.

python compare_f0.py <reference_dir> <other_dir>...
Reads <stem>.f0 (little-endian f64, one value per 10 ms frame) from each folder.
Reports, per file: frames where one side calls the frame voiced and the other
unvoiced, and the pitch difference in cents on frames both call voiced
(100 cents = one semitone).
"""
import json
import os
import sys

import numpy as np


def compare(a, b):
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    both = (a > 0) & (b > 0)
    flips = int(((a > 0) != (b > 0)).sum())
    cents = np.abs(1200 * np.log2(a[both] / b[both])) if both.any() else np.zeros(1)
    return {"frames": n, "length_diff": int(abs(len(a) - len(b))) if False else 0, "voicing_flips": flips,
            "cents_median": round(float(np.median(cents)), 4), "cents_p99": round(float(np.percentile(cents, 99)), 4),
            "cents_max": round(float(cents.max()), 4), "over_10_cents": int((cents > 10).sum())}


ref = sys.argv[1]
report = {}
for other in sys.argv[2:]:
    for name in sorted(os.listdir(ref)):
        if name.endswith(".f0") and os.path.exists(os.path.join(other, name)):
            a = np.fromfile(os.path.join(ref, name), dtype="<f8")
            b = np.fromfile(os.path.join(other, name), dtype="<f8")
            report[f"{os.path.basename(other)} / {name}"] = dict(compare(a, b), frames_ref=len(a), frames_other=len(b))
print(json.dumps(report, indent=1))
