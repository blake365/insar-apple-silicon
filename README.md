# insar-apple-silicon

Patches that make three open-source InSAR tools faster on Apple Silicon Macs. Together they cover Sentinel-1 processing from raw bursts to a displacement time series.

| Folder | Tool | What changes |
|---|---|---|
| [`isce2/`](isce2/) | [ISCE2](https://github.com/isce-framework/isce2) topsStack 2.6.5 | GPU resampling with Metal, Apple's FFT library, a faster geo2rdr |
| [`mintpy/`](mintpy/) | [MintPy](https://github.com/insarlab/MintPy) 1.6.4 | Numba kernels for network inversion and DEM error, parallel bridging |
| [`sarvey/`](sarvey/) | [SARvey](https://github.com/luhipi/sarvey) `fd32e5e` | Less memory on large point sets, Numba kernels for temporal unwrapping |

## Speedups

Measured on an M5 Pro, original code against patched:

| Tool | Step | Original | Patched | Speedup |
|---|---|---:|---:|---:|
| ISCE2 | Resampling SLCs | 2.3 s | 0.2 s | 12× |
| ISCE2 | geo2rdr | 6.0 s | 3.1 s | 1.9× |
| ISCE2 | ampcor | 9.6 s | 8.0 s | 1.2× |
| MintPy | Network inversion | 160 s | 3.0 s | 53× |
| MintPy | DEM error, per-pixel geometry | 5.7 s | 0.2 s | 30× |
| MintPy | Whole run, through `residual_RMS` | 4 min 49 s | 2 min 18 s | 2.1× |
| SARvey | Temporal unwrapping, 20,000 arcs | 21 s | 0.12 s | 175× |

- **ISCE2** ran on a synthetic 1500 × 6000 image with 8 threads. On a real 24-date Sentinel-1 stack, an earlier version of these patches cut topsStack from 27 minutes to about 16.
- **MintPy** ran on its public Fernandina example, with 98 dates and 288 interferograms.
- **SARvey** ran on synthetic arcs. The original used one core and the patched version used all of them. On SARvey's own small test dataset, the total run time barely changes.

The results match the original code closely, but not bit for bit. Each folder's README gives the differences and how I measured them.

## Use

You download each tool from its own project, then apply the patches here. Each folder has its own instructions and results, and you can use any one without the others.

Only the Metal and FFT patches need a Mac. The rest should work elsewhere, but I have only tested on an M5 Pro running macOS 27.

These are personal patches. None of the three projects has reviewed or endorsed them.

## License

The patches carry the license of the project they modify. `isce2/` is under [Apache 2.0](LICENSES/Apache-2.0.txt), with ISCE2's own notice in [`isce2/LICENSE`](isce2/LICENSE). `mintpy/` and `sarvey/` are under [GPL 3.0](LICENSES/GPL-3.0.txt).
