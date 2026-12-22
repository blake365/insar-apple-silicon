"""Compare the Numba kernels with MintPy's own solvers, pixel by pixel."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mintpy")
from mintpy.dem_error import estimate_dem_error
from mintpy.ifgram_inversion import estimate_timeseries

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dem_err_numba import run_dem_err_numba
from wls_numba import run_wls_numba

NUM_DATE, NUM_PIXEL = 24, 400


def network(max_step=3, cut=None):
    """Design matrices for a small-baseline network; `cut` drops pairs spanning that date gap."""
    t = np.arange(NUM_DATE) * 12 / 365.25
    pairs = [(i, j) for i in range(NUM_DATE) for j in range(i + 1, min(i + 1 + max_step, NUM_DATE))]
    if cut is not None:
        pairs = [(i, j) for i, j in pairs if not i < cut <= j]
    A = np.zeros((len(pairs), NUM_DATE), np.float32)
    B = np.zeros((len(pairs), NUM_DATE - 1), np.float32)
    for r, (i, j) in enumerate(pairs):
        A[r, i], A[r, j] = -1, 1
        B[r, i:j] = np.diff(t)[i:j]
    return A[:, 1:], B, np.diff(t).astype(np.float32).reshape(-1, 1), pairs


def observations(pairs, missing, rng):
    ts = np.cumsum(rng.normal(0, 0.5, (NUM_DATE, NUM_PIXEL)), 0)
    y = np.array([ts[j] - ts[i] for i, j in pairs]) + rng.normal(0, 0.2, (len(pairs), NUM_PIXEL))
    y[rng.random(y.shape) < missing] = np.nan
    return y.astype(np.float32), rng.uniform(1, 8, y.shape).astype(np.float32)


@pytest.mark.parametrize("missing,cut", [(0.0, None), (0.1, None), (0.5, None), (0.0, 12), (0.1, 12)])
def test_inversion_matches_mintpy(missing, cut):
    A, B, dt, pairs = network(cut=cut)
    y, w = observations(pairs, missing, np.random.default_rng(0))
    ts, coh, nobs = run_wls_numba(y, w, B, dt, np.ones(NUM_PIXEL, bool), NUM_DATE)
    assert np.isfinite(ts).all()
    for p in range(NUM_PIXEL):
        ref_ts, ref_coh, ref_n = estimate_timeseries(A, B, y[:, p], dt, weight_sqrt=w[:, p], print_msg=False)
        assert nobs[p] == ref_n
        np.testing.assert_allclose(ts[:, p], ref_ts[:, 0], atol=2e-3)
        np.testing.assert_allclose(coh[p], np.asarray(ref_coh).item(), atol=1e-4)


@pytest.mark.parametrize("baseline_std", [10, 30, 120])
@pytest.mark.parametrize("skip_dates", [False, True])
def test_dem_error_matches_mintpy(baseline_std, skip_dates):
    rng = np.random.default_rng(1)
    t = np.arange(NUM_DATE) * 12 / 365.25
    pbase = rng.normal(0, baseline_std, (NUM_DATE, 1)).astype(np.float32)
    rng_dist = rng.uniform(8e5, 9.5e5, NUM_PIXEL).astype(np.float32)
    sin_inc = np.sin(np.deg2rad(rng.uniform(30, 45, NUM_PIXEL))).astype(np.float32)
    G_defo = np.stack([t ** k for k in range(3)], 1).astype(np.float32)
    ts = (pbase / (rng_dist * sin_inc)) * rng.uniform(-60, 60, NUM_PIXEL)
    ts = (ts + G_defo @ rng.normal(0, 0.05, (3, NUM_PIXEL)) + rng.normal(0, 0.002, ts.shape)).astype(np.float32)
    flag = np.ones(NUM_DATE, bool)
    if skip_dates:
        flag[[3, 10, 17]] = False
    dz, cor, res = run_dem_err_numba(ts, pbase, rng_dist, sin_inc, G_defo, flag, np.ones(NUM_PIXEL, bool))
    for p in range(NUM_PIXEL):
        G = np.hstack([pbase / (rng_dist[p] * sin_inc[p]), G_defo]).astype(np.float64)
        ref_dz, ref_cor, ref_res = estimate_dem_error(ts[:, p], G, t.reshape(-1, 1), flag)
        np.testing.assert_allclose(dz[p], ref_dz.item(), atol=0.02)
        np.testing.assert_allclose(cor[:, p], ref_cor[:, 0], atol=1e-5)
        np.testing.assert_allclose(res[:, p], ref_res[:, 0], atol=1e-5)
