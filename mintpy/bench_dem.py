"""Benchmark + correctness check for dem_err_numba vs scipy pixel loop.

Runs correct_dem_error_patch twice with the same inputs — once with the
Numba kernel engaged (env var), once without — and compares the outputs.
"""

from __future__ import annotations
import os
import sys
import time
import numpy as np
from mintpy.dem_error import correct_dem_error_patch
from mintpy.utils import ptime, readfile
from mintpy.objects import timeseries as ts_obj_cls

if len(sys.argv) != 3:
    sys.exit('usage: python bench_dem.py path/to/timeseries.h5 path/to/inputs/geometryRadar.h5')
TS_FILE, GEOM_FILE = sys.argv[1:]


def build_G_defo():
    """Reproduce MintPy's default G_defo: polynomial order 2 in years, no step."""
    ts_obj = ts_obj_cls(TS_FILE)
    ts_obj.open(print_msg=False)
    date_list = ts_obj.dateList
    tbase = np.array(ptime.date_list2tbase(date_list)[0], np.float32).reshape(-1, 1) / 365.25
    # order 2 polynomial
    G_defo = np.hstack([tbase ** k for k in range(3)]).astype(np.float32)
    return G_defo, tbase, date_list


def run(label, engine):
    os.environ['MINTPY_WLS_KERNEL'] = engine
    G_defo, tbase, _ = build_G_defo()
    # date_flag = all True (no excluded dates)
    date_flag = np.ones(len(tbase), dtype=np.bool_)

    t = time.perf_counter()
    delta_z, ts_cor, ts_res, _box = correct_dem_error_patch(
        G_defo=G_defo,
        ts_file=TS_FILE,
        geom_file=GEOM_FILE,
        box=None,
        date_flag=date_flag,
        phase_velocity=False,
    )
    wall = time.perf_counter() - t
    print(f'[{label}] wall={wall:.2f} s   delta_z range=[{np.nanmin(delta_z):.3f}, {np.nanmax(delta_z):.3f}] m  |  meanabs={np.nanmean(np.abs(delta_z)):.3f}')
    return delta_z, ts_cor, ts_res, wall


def main():
    print('=== dem_error Numba vs scipy ===\n')

    # The first call may compile the kernel, so time the second one.
    os.environ['MINTPY_WLS_KERNEL'] = 'numba'
    run('numba', 'numba')
    dz_n, cor_n, res_n, wall_n = run('numba', 'numba')

    print()
    dz_s, cor_s, res_s, wall_s = run('scipy', '')

    dz_diff = dz_n - dz_s
    cor_diff = cor_n - cor_s
    res_diff = res_n - res_s
    print('\n=== correctness ===')
    print(f'  delta_z : max|Δ|={np.nanmax(np.abs(dz_diff)):.4e} m   mean|Δ|={np.nanmean(np.abs(dz_diff)):.4e}')
    print(f'  ts_cor  : max|Δ|={np.nanmax(np.abs(cor_diff)):.4e} m   mean|Δ|={np.nanmean(np.abs(cor_diff)):.4e}')
    print(f'  ts_res  : max|Δ|={np.nanmax(np.abs(res_diff)):.4e} m   mean|Δ|={np.nanmean(np.abs(res_diff)):.4e}')

    print('\n=== timing ===')
    print(f'  scipy: {wall_s:.2f} s')
    print(f'  numba: {wall_n:.2f} s')
    print(f'  speedup: {wall_s / wall_n:.1f}×')


if __name__ == '__main__':
    main()
