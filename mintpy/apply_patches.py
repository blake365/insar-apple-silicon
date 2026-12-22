#!/usr/bin/env python3
"""Install the Numba kernels and patches into the active environment's MintPy.

    python apply_patches.py            # apply
    python apply_patches.py --check    # verify only, change nothing

The patches were made against MintPy 1.6.4 and tolerate small differences. If a
hunk fails, the script exits nonzero and leaves a .rej file next to the source.
Reinstalling MintPy undoes everything.
"""
import argparse
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KERNELS = {"wls_numba.py": "_wls_numba.py", "dem_err_numba.py": "_dem_err_numba.py"}
PATCHED = [
    "ifgram_inversion.py",
    "dem_error.py",
    "unwrap_error_bridging.py",
    "unwrap_error_phase_closure.py",
]
MARKERS = {
    "ifgram_inversion.py": "MINTPY_WLS_KERNEL",
    "dem_error.py": "MINTPY_WLS_KERNEL",
    "unwrap_error_bridging.py": "numba",
    "unwrap_error_phase_closure.py": "MINTPY_SKIP_DIAGNOSTIC_PLOTS",
}


def mintpy_dir() -> Path:
    spec = importlib.util.find_spec("mintpy")
    if spec is None or not spec.origin:
        sys.exit("mintpy not importable in this python — activate the env first")
    return Path(spec.origin).parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="verify only")
    args = ap.parse_args()

    mp = mintpy_dir()
    version = (mp / "version.py").exists() and subprocess.run(
        [sys.executable, "-c", "import mintpy; print(mintpy.__version__)"],
        capture_output=True, text=True).stdout.strip()
    print(f"mintpy at {mp} (reported version: {version})")

    ok = True
    if not args.check:
        for src, dst in KERNELS.items():
            shutil.copy2(HERE / src, mp / dst)
            print(f"installed kernel {dst}")
        for f in PATCHED:
            if MARKERS[f] in (mp / f).read_text():
                print(f"{f}: already patched, skipping")
                continue
            r = subprocess.run(
                ["patch", "--forward", "--fuzz=3", "-p0", str(mp / f)],
                stdin=open(HERE / "patches" / f"{f}.patch"),
                capture_output=True, text=True,
            )
            print(f"{f}: {'patched' if r.returncode == 0 else 'FAILED — see ' + f + '.rej'}")
            ok &= r.returncode == 0

    print("\n=== verification ===")
    for f, marker in MARKERS.items():
        present = marker in (mp / f).read_text()
        print(f"{f}: dispatch {'present' if present else 'MISSING'}")
        ok &= present
    for dst in KERNELS.values():
        present = (mp / dst).exists()
        print(f"{dst}: {'present' if present else 'MISSING'}")
        ok &= present
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
