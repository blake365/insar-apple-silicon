# MintPy

Numba kernels and four patches for [MintPy](https://github.com/insarlab/MintPy) 1.6.4.

MintPy solves the weighted network inversion one pixel at a time in a Python loop, and does the same for DEM error when it uses per-pixel geometry. The kernels here do the same math in compiled code on all cores.

| File | What it does |
|---|---|
| `wls_numba.py` | Weighted network inversion (`invert_network`) |
| `dem_err_numba.py` | DEM error with per-pixel geometry (`correct_topography`) |
| `patches/` | Calls the kernels from MintPy, runs bridging in parallel, makes one diagnostic plot optional |

## Install

With MintPy 1.6.4 and Numba in your active environment:

```bash
python apply_patches.py            # edits the installed MintPy
python apply_patches.py --check    # only reports what is installed
```

Reinstalling MintPy undoes it.

## Use

```bash
export MINTPY_WLS_KERNEL=numba
export OMP_NUM_THREADS=1
smallbaselineApp.py config.txt
```

Without `MINTPY_WLS_KERNEL=numba`, MintPy runs its own solvers. If a kernel fails, it prints a message and falls back to them.

Set `OMP_NUM_THREADS=1` even though the kernels use every core. MintPy geocodes with pykdtree, and the pykdtree 1.4.3 wheel brings its own copy of OpenMP. In my environment it crashes with more than one thread, and hangs if Numba is loaded too. The setting does not slow the kernels down.

| Variable | Default | Effect |
|---|---|---|
| `MINTPY_BRIDGING_WORKERS` | 6 | Processes for unwrapping correction by bridging |
| `MINTPY_SKIP_DIAGNOSTIC_PLOTS` | 0 | Set to 1 to skip `common_region_sample.png` |

The inversion kernel covers MintPy's default minimum-norm velocity solution with temporal coherence, for any weighting except `no`. The DEM kernel covers everything except `phaseVelocity = yes`. Other settings use MintPy's own code.

## Results

I ran MintPy's public [Fernandina example](https://zenodo.org/records/3952953) (98 dates, 288 interferograms, 270,000 pixels) with and without the kernels on an M5 Pro. I set `weightFunc = var` and turned off the tropospheric correction.

| | Stock | Patched |
|---|---:|---:|
| `invert_network` | 160 s | 3.0 s |
| Whole run, through `residual_RMS` | 4 min 49 s | 2 min 18 s |

On the pixels MintPy keeps after masking, the final time series differ by at most 0.006 mm.

Stock MintPy returned all zeros for 22 pixels, because SciPy's solver did not converge and MintPy skips the error. The kernel solves them, and 12 have high enough coherence to join the mask.

This example does not use per-pixel DEM geometry, so I timed that step with `bench_dem.py`: 5.7 s stock, 0.2 s patched, with DEM errors within 0.0005 m.

An earlier version cut a 24-date, 1.34-million-pixel Ridgecrest stack from 143 s to 43 s. I have not rerun it since fixing the bugs below.

## Test

```bash
pytest tests
python bench.py path/to/inputs/ifgramStack.h5 [dataset]
python bench_dem.py path/to/timeseries.h5 path/to/inputs/geometryRadar.h5
```

The tests compare both kernels with MintPy's own functions, with missing data, disconnected networks and small baselines.

## Two bugs worth knowing about

My first version had both of these, and other Numba code can have them too.

- **`fastmath=True` breaks NaN checks.** It lets the compiler assume NaN never happens, so it can remove `isnan()`. Most pixels with a missing interferogram came out as NaN. The kernels now use every fastmath flag except `nnan` and `ninf`.
- **A fixed ridge term biases DEM error.** The DEM column of the design matrix is tiny, so a ridge of 1e-8 was enough to shrink the result by about 20% when baselines were short. The ridge now scales with the matrix.
