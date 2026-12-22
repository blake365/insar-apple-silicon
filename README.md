# insar-apple-silicon

Patches that make three open-source InSAR tools faster on Apple Silicon Macs. Together they cover Sentinel-1 processing from raw bursts to a displacement time series.

| Folder | Tool | What changes |
|---|---|---|
| [`isce2/`](isce2/) | [ISCE2](https://github.com/isce-framework/isce2) topsStack 2.6.5 | GPU resampling with Metal, Apple's FFT library, a faster geo2rdr |
| [`mintpy/`](mintpy/) | [MintPy](https://github.com/insarlab/MintPy) 1.6.4 | Numba kernels for network inversion and DEM error, parallel bridging |
| [`sarvey/`](sarvey/) | [SARvey](https://github.com/luhipi/sarvey) `fd32e5e` | Less memory on large point sets, Numba kernels for temporal unwrapping |

You download each tool from its own project, then apply the patches here. Each folder has its own instructions and results, and you can use any one without the others.

Only the Metal and FFT patches need a Mac. The rest should work elsewhere, but I have only tested on an M5 Pro running macOS 27.

These are personal patches. None of the three projects has reviewed or endorsed them.

## License

The patches carry the license of the project they modify. `isce2/` is under [Apache 2.0](LICENSES/Apache-2.0.txt), with ISCE2's own notice in [`isce2/LICENSE`](isce2/LICENSE). `mintpy/` and `sarvey/` are under [GPL 3.0](LICENSES/GPL-3.0.txt).
