"""Build the Rust kernels and copy the library next to infer/vc/native_accel.py.

    python native/build.py          # needs Rust (https://rustup.rs)

Without the library RVC-Ultra still runs; index mixing and split points fall back to NumPy.
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CRATE = ROOT / "native" / "rvc-studio-kernels"
NAME = {"win32": "rvc_studio_kernels.dll", "linux": "librvc_studio_kernels.so",
        "darwin": "librvc_studio_kernels.dylib"}[sys.platform]

subprocess.run(["cargo", "build", "--release", "--locked"], cwd=CRATE, check=True)
built = CRATE / "target" / "release" / NAME
target = ROOT / "infer" / "vc" / NAME
shutil.copy2(built, target)
print("copied", built.name, "->", target.relative_to(ROOT))
