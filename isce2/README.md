# ISCE2 topsStack

Eight patches for ISCE2 2.6.5 (`b7702cf`).

| Patch | What it does |
|---|---|
| 0001 | Full prototypes for `get_clock`, needed when the compiler defaults to C23 |
| 0002 | Fixes a `Poly2D` crash with NumPy 2 |
| 0003 | Run files wait for their last batch of background jobs |
| 0004 | Uses Apple's vDSP for 1D FFTs |
| 0005 | Caches the orbit interpolation bracket in each thread |
| 0006 | Starts each geo2rdr pixel from the previous line's solution |
| 0007 | Runs the ampcor jobs in `estimateRangeMisreg.py` in parallel |
| 0008 | Resamples SLCs on the GPU with Metal, falling back to Fortran |

0004 and 0008 only build on Apple Silicon. The others apply to any platform, though I have only tested them on a Mac.

## Build

You need Xcode, Homebrew GCC and CMake, and a conda environment with ISCE2's dependencies.

```bash
git clone --branch v2.6.5 https://github.com/isce-framework/isce2.git
cd isce2
git am ../insar-apple-silicon/isce2/patches/*.patch
mkdir ../build && cd ../build

export SDKROOT=$(xcrun --show-sdk-path)
CC=gcc-16 CXX=g++-16 FC=gfortran-16 cmake ../isce2 \
    -DCMAKE_INSTALL_PREFIX=../install \
    -DCMAKE_FIND_FRAMEWORK=LAST \
    -DCMAKE_C_FLAGS="-std=gnu99" \
    -DPython_EXECUTABLE=$CONDA_PREFIX/bin/python \
    -DPython_FIND_STRATEGY=LOCATION \
    -DPython_ROOT_DIR=$CONDA_PREFIX
make -j8 install
```

Then set the paths:

```bash
export ISCE_HOME=$PWD/../install/packages/isce2
export PYTHONPATH=$PWD/../install/packages:$PWD/../isce2/contrib/stack
export PATH=$PWD/../install/bin:$PATH      # topsStack calls looks.py from here
```

## Settings

| Variable | Default | Effect |
|---|---|---|
| `AMPCOR_WORKERS` | 2 | ampcor processes per pair. Keep it low if the run files already process several pairs at once |
| `METAL_RESAMP_PROFILE` | off | Set to 1 to print timings for each resampling stage |

Pass `-DUSE_VDSP=OFF` to CMake to go back to FFTW.

## Check a build

`tests/compare_builds.py` runs an unpatched and a patched build on synthetic data and compares them:

```bash
python tests/compare_builds.py --base install-stock --patched install --stack isce2/contrib/stack
```

On an M5 Pro with 8 OpenMP threads and a 1500 × 6000 image:

| | Stock 2.6.5 | Patched | Largest difference |
|---|---:|---:|---|
| geo2rdr | 6.0 s | 3.1 s | 4e-7 pixels |
| resample, including file I/O | 2.3 s | 0.2 s | 0.002 rad in phase, 1e-4 of peak in amplitude |
| ampcor | 9.6 s | 8.0 s | none |

The Metal version also fills a border about one pixel wide that Fortran leaves at zero.

## Full stack timing

A 24-date Sentinel-1 stack over Ridgecrest, on the same machine with 6 parallel jobs and 4 threads each:

| Step | Before | After |
|---|---:|---:|
| overlap geo2rdr | 1:05 | 0:33 |
| overlap resample | 1:33 | 0:33 |
| pair misregistration | 6:12 | 3:13 |
| full-burst geo2rdr | 10:02 | 5:39 |
| full-burst resample | 5:52 | 2:52 |
| everything else | 2:44 | 2:44 |
| **Total** | **27:16** | **about 15:34** |

These are from April 2026, on an earlier ISCE2 commit (`a492b8d`) and before the orbit cache was tied to a generation counter. I have not repeated the full run on 2.6.5.
Steps were timed separately, so the first column adds up to 12 seconds more than its total.

## What did not work

- **Warm-starting `topozero`** the way 0006 does for geo2rdr. In steep terrain, layover gives several valid heights at one slant range. Starting from the previous line can settle on the wrong one, which gave height errors of 2 km.
- **Stopping `topozero` iterations early.** The output was identical, and it was 2% slower.
- **`-ffast-math` on the orbit code.** No measurable change.
