"""Benchmark Numba WLS kernel vs MintPy's scipy-per-pixel baseline.

Reuses MintPy's data-prep path (ifgramStack read, weight calc, masking) so
only the hot loop differs. Runs both paths, compares outputs element-wise,
and reports wall + RSS.

Usage:
    python bench.py path/to/inputs/ifgramStack.h5 [dataset]

dataset is the unwrapped phase to invert, unwrapPhase by default. After unwrapping
correction it is e.g. unwrapPhase_phaseClosure or unwrapPhase_bridging_phaseClosure.
"""

from __future__ import annotations
import os
import resource
import sys
import time
import numpy as np
import h5py

# MintPy prep imports — we use them to build identical inputs
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mintpy.objects import ifgramStack
from mintpy.utils import ptime, readfile
from mintpy.ifgram_inversion import (
    calc_weight_sqrt, read_stack_obs, mask_stack_obs, run_ifgram_inversion_patch
)
from wls_numba import run_wls_numba


def rss_mb() -> float:
    # macOS reports ru_maxrss in bytes; Linux in KB.
    v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return v / (1024 * 1024) if sys.platform == 'darwin' else v / 1024


def prep_inputs(ifgram_file: str, obs_ds_name: str = 'unwrapPhase'):
    """Return (stack_obs, weight_sqrt, B, tbase_diff, mask, num_date, ref_phase, obs_ds_name)
    identical to what MintPy's run_ifgram_inversion_patch uses for the
    WLS+'var' path.

    obs_ds_name is the unwrapped phase dataset to invert.
    """
    stack_obj = ifgramStack(ifgram_file)
    stack_obj.open(print_msg=False)
    if obs_ds_name not in stack_obj.datasetNames:
        sys.exit(f'{obs_ds_name} is not in {ifgram_file}')
    print(f'[prep] obs dataset: {obs_ds_name}')

    date_list = stack_obj.get_date_list(dropIfgram=True)
    num_date = len(date_list)
    tbase = np.array(ptime.date_list2tbase(date_list)[0], np.float32) / 365.25
    tbase_diff = np.diff(tbase).reshape(-1, 1)

    date12_list = stack_obj.get_date12_list(dropIfgram=True)
    _A, B = stack_obj.get_design_matrix4timeseries(date12_list=date12_list)[:2]

    print(f'[prep] reading weight_sqrt (var weighting) ...', flush=True)
    weight_sqrt = calc_weight_sqrt(stack_obj, box=None,
                                   weight_func='var', dropIfgram=True,
                                   chunk_size=100000)

    print(f'[prep] reading stack_obs ({obs_ds_name}) ...', flush=True)
    ref_phase = stack_obj.get_reference_phase(unwDatasetName=obs_ds_name,
                                              skip_reference=False,
                                              dropIfgram=True)
    stack_obs = read_stack_obs(stack_obj, box=None, ref_phase=ref_phase,
                               obs_ds_name=obs_ds_name, dropIfgram=True)
    stack_obs[stack_obs == 0.] = np.nan
    stack_obs, _ = mask_stack_obs(stack_obs, stack_obj, box=None,
                                  stack_std=None, mask_ds_name=None,
                                  mask_threshold=0.4, dropIfgram=True)

    num_pixel = stack_obs.shape[1]
    mask = np.ones(num_pixel, dtype=np.bool_)
    mask &= ~np.all(np.isnan(stack_obs), axis=0)

    # match MintPy: skip pixels with zero avgSpatialCoh
    avg_coh_path = os.path.join(os.path.dirname(ifgram_file), '..', 'avgSpatialCoh.h5')
    avg_coh_path = os.path.abspath(avg_coh_path)
    if os.path.isfile(avg_coh_path):
        quality = readfile.read(avg_coh_path)[0].flatten()
        mask &= quality != 0.
        print(f'[prep] applied avgSpatialCoh != 0 mask '
              f'({int(mask.sum())} / {num_pixel} pixels selected)')

    return stack_obs, weight_sqrt, B, tbase_diff, mask, num_date, ref_phase, obs_ds_name


def main(ifgram_file: str, obs_ds_name: str = 'unwrapPhase'):
    os.environ.pop('MINTPY_WLS_KERNEL', None)  # keep the baseline on scipy
    print(f'=== Numba vs scipy WLS benchmark ===\n')
    print(f'ifgram_file: {ifgram_file}\n')

    # -- prep once (shared by both paths) --
    t0 = time.perf_counter()
    (stack_obs, weight_sqrt, B, tbase_diff, mask,
     num_date, ref_phase, obs_ds_name) = prep_inputs(ifgram_file, obs_ds_name)
    print(f'[prep] done in {time.perf_counter() - t0:.1f} s '
          f'(RSS={rss_mb():.0f} MB)\n')

    num_pair, num_pixel = stack_obs.shape
    print(f'shape: num_pair={num_pair}  num_date={num_date}  '
          f'num_pixel={num_pixel:,}  pixels_to_invert={int(mask.sum()):,}\n')

    # -- warm up Numba JIT on a tiny subset (compile cost doesn't count) --
    print('[numba] warming up JIT ...', flush=True)
    warm_mask = np.zeros(num_pixel, dtype=np.bool_)
    warm_mask[np.where(mask)[0][:64]] = True
    t = time.perf_counter()
    run_wls_numba(stack_obs, weight_sqrt, B, tbase_diff, warm_mask, num_date)
    print(f'[numba] JIT warmup done in {time.perf_counter() - t:.1f} s\n')

    # -- Numba path (timed) --
    rss_before = rss_mb()
    t = time.perf_counter()
    ts_n, tcoh_n, nobs_n = run_wls_numba(
        stack_obs, weight_sqrt, B, tbase_diff, mask, num_date,
        min_redundancy=1.0,
    )
    wall_numba = time.perf_counter() - t
    rss_after = rss_mb()
    print(f'[numba] wall: {wall_numba:.2f} s   RSS: {rss_before:.0f} → {rss_after:.0f} MB\n')

    # MintPy converts LOS phase from radians to meters inline: ts_meter = -λ/(4π) × ts_rad
    # (sign convention: negative ts = motion away from sat). Apply the same.
    with h5py.File(ifgram_file, 'r') as f:
        wavelength = float(f.attrs['WAVELENGTH'])
    ts_n *= -wavelength / (4.0 * np.pi)
    print(f'[numba] converted rad→m (wavelength={wavelength*100:.3f} cm)\n')

    # -- MintPy baseline path (timed) --
    print('[scipy] running MintPy run_ifgram_inversion_patch ...', flush=True)
    rss_before = rss_mb()
    t = time.perf_counter()
    ts_m, _ts_cov, tcoh_m, nobs_m, _box = run_ifgram_inversion_patch(
        ifgram_file,
        box=None,
        ref_phase=ref_phase,
        obs_ds_name=obs_ds_name,
        weight_func='var',
        water_mask_file=None,
        min_norm_velocity=True,
        mask_ds_name=None,
        mask_threshold=0.4,
        min_redundancy=1.0,
        calc_cov=False,
    )
    wall_scipy = time.perf_counter() - t
    rss_after = rss_mb()
    print(f'[scipy] wall: {wall_scipy:.2f} s   RSS: {rss_before:.0f} → {rss_after:.0f} MB\n')

    # MintPy returns reshaped to (num_date, num_row, num_col); flatten for
    # comparison
    ts_m_flat = ts_m.reshape(num_date, -1)
    tcoh_m_flat = tcoh_m.reshape(-1)
    nobs_m_flat = nobs_m.reshape(-1)

    # -- correctness comparison (over invert-mask pixels only) --
    idx = np.where(mask)[0]
    ts_diff = ts_n[:, idx] - ts_m_flat[:, idx]
    tcoh_diff = tcoh_n[idx] - tcoh_m_flat[idx]
    nobs_diff = nobs_n[idx].astype(np.int32) - nobs_m_flat[idx].astype(np.int32)

    print('=== correctness ===')
    print(f'  NaN values     : numba = {int(np.isnan(ts_n[:, idx]).sum())}   '
          f'scipy = {int(np.isnan(ts_m_flat[:, idx]).sum())}')
    print(f'  timeseries   : max|Δ| = {np.nanmax(np.abs(ts_diff)):.4e} m   '
          f'mean|Δ| = {np.nanmean(np.abs(ts_diff)):.4e} m')
    print(f'  temp. coherence: max|Δ| = {np.nanmax(np.abs(tcoh_diff)):.4e}   '
          f'mean|Δ| = {np.nanmean(np.abs(tcoh_diff)):.4e}')
    print(f'  num_inv_obs  : mismatched pixels = {int((nobs_diff != 0).sum())}')

    # -- speedup summary --
    print('\n=== timing ===')
    print(f'  scipy: {wall_scipy:6.2f} s')
    print(f'  numba: {wall_numba:6.2f} s')
    print(f'  speedup: {wall_scipy / wall_numba:.1f}×')


if __name__ == '__main__':
    if len(sys.argv) not in (2, 3):
        sys.exit('usage: python bench.py path/to/inputs/ifgramStack.h5 [dataset]')
    main(*sys.argv[1:])
