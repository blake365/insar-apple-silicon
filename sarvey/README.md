# SARvey

Three patches for [SARvey](https://github.com/luhipi/sarvey) at `fd32e5e` (December 2026).

| Patch | What it does |
|---|---|
| 0001 | Fixes two crashes with NumPy 2.4 |
| 0002 | Cuts memory and run time on large point sets: no dense distance matrix, one pass over bad arcs, atmospheric phase removed in blocks |
| 0003 | Optional Numba kernels for temporal unwrapping |

```bash
git clone https://github.com/luhipi/sarvey.git
cd sarvey && git checkout fd32e5e
git am ../insar-apple-silicon/sarvey/patches/*.patch
export SARVEY_KERNEL=numba     # turns on patch 0003
```

## Results

I ran all five SARvey steps on the project's own test data, with temporal and with spatial unwrapping, against the original code plus patch 0001 (it crashes on NumPy 2.4 without it).

- **0002** gives the same output, apart from rounding of about 1e-6 rad.
- **0003** changes the phase by at most 0.005 rad. It makes no real difference to run time on a dataset this small.

On 20,000 synthetic arcs, the kernel takes 0.12 s on all cores of an M5 Pro. The original search takes 21 s on one core.

The kernel replaces the final optimizer step with a finer grid search, so it can settle on a different solution when the phase is ambiguous. In the synthetic test, 97% of arcs matched the original's temporal coherence to within 0.01.

SARvey asks anyone publishing results to cite Boykov and Kolmogorov (2004) for its PyMaxflow dependency. See its license file.
