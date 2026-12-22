"""Numba-accelerated per-pixel DEM-error estimation for MintPy's
correct_topography step.

Replaces the scipy.linalg.lstsq-per-pixel loop in dem_error.py
(correct_dem_error_patch, estimate_dem_error branch) with a single
@njit(parallel=True) kernel that:
  - builds per-pixel design matrix G = [pbase_i / (range_dist * sin_inc),
    G_defo] where the geometric column depends on pbase/geom per pixel
    and G_defo is the shared deformation model
  - applies date_flag (subset of rows) before solving
  - solves unweighted LSQ via normal equations in double precision
  - produces delta_z, ts_cor, and ts_res in-place

Supports the phase (not phase_velocity) minimization path, which is
the default.
"""

from __future__ import annotations
import numpy as np
from numba import njit, prange


# Everything in fastmath=True except nnan and ninf. With those two, the compiler may
# assume NaN never occurs and mishandle missing data.
SAFE_FASTMATH = {"reassoc", "nsz", "arcp", "contract", "afn"}


@njit(parallel=True, cache=True, fastmath=SAFE_FASTMATH, boundscheck=False)
def dem_err_kernel(
    ts_data: np.ndarray,      # (num_date, num_pixel) float32
    pbase: np.ndarray,        # (num_date, num_pixel) or (num_date, 1) float32
    range_dist: np.ndarray,   # (num_pixel,) float32 or (1,) scalar-as-array
    sin_inc_angle: np.ndarray,# (num_pixel,) float32 or (1,) scalar-as-array
    G_defo: np.ndarray,       # (num_date, num_defo) float32 — shared
    date_flag: np.ndarray,    # (num_date,) bool
    idx_valid: np.ndarray,    # (num_pixel2inv,) int64
    ridge: float,
    pbase_per_pixel: bool,    # True if pbase is (num_date, num_pixel)
    geom_per_pixel: bool,     # True if range_dist is per-pixel (len == num_pixel)
    # outputs
    out_delta_z: np.ndarray,  # (num_pixel,) float32
    out_ts_cor: np.ndarray,   # (num_date, num_pixel) float32
    out_ts_res: np.ndarray,   # (num_date, num_pixel) float32
) -> None:
    num_date = ts_data.shape[0]
    num_defo = G_defo.shape[1]
    num_param = 1 + num_defo

    # count flagged dates
    n_flag = 0
    for i in range(num_date):
        if date_flag[i]:
            n_flag += 1

    for p in prange(idx_valid.shape[0]):
        idx = idx_valid[p]

        # geometry scale for this pixel
        rs = range_dist[idx] if geom_per_pixel else range_dist[0]
        si = sin_inc_angle[idx] if geom_per_pixel else sin_inc_angle[0]
        geom_scale = np.float32(1.0) / (rs * si)

        # Build full (num_date, num_param) design matrix G0 for this pixel,
        # and the row-subset G used in the solve (n_flag x num_param).
        G0 = np.empty((num_date, num_param), dtype=np.float32)
        y0 = np.empty(num_date, dtype=np.float32)
        for t in range(num_date):
            if pbase_per_pixel:
                G0[t, 0] = pbase[t, idx] * geom_scale
            else:
                G0[t, 0] = pbase[t, 0] * geom_scale
            for c in range(num_defo):
                G0[t, 1 + c] = G_defo[t, c]
            y0[t] = ts_data[t, idx]

        # Subset to flagged rows for the solve
        G = np.empty((n_flag, num_param), dtype=np.float32)
        y = np.empty(n_flag, dtype=np.float32)
        k = 0
        for t in range(num_date):
            if date_flag[t]:
                for c in range(num_param):
                    G[k, c] = G0[t, c]
                y[k] = y0[t]
                k += 1

        # Normal equations: G^T G X = G^T y. The ridge is relative to each
        # diagonal term. The baseline column is about 1e-4 in size, so a fixed
        # ridge large enough to matter elsewhere biases the DEM error toward zero.
        GtG = np.zeros((num_param, num_param), dtype=np.float64)
        Gty = np.zeros(num_param, dtype=np.float64)
        for r in range(n_flag):
            for c in range(num_param):
                Gty[c] += np.float64(G[r, c]) * y[r]
                Grc = np.float64(G[r, c])
                for cc in range(num_param):
                    GtG[c, cc] += Grc * G[r, cc]
        for c in range(num_param):
            GtG[c, c] = GtG[c, c] * (1.0 + ridge) if GtG[c, c] > 0.0 else 1.0

        X = np.linalg.solve(GtG, Gty)

        # Outputs (computed against G0 and y0, i.e. the full time series)
        dz = X[0]
        out_delta_z[idx] = dz

        # ts_cor[t] = y0[t] - G0[t, 0] * dz
        # ts_res[t] = y0[t] - G0[t, :] @ X
        for t in range(num_date):
            gx = np.float32(0.0)
            for c in range(num_param):
                gx += G0[t, c] * X[c]
            out_ts_cor[t, idx] = y0[t] - G0[t, 0] * dz
            out_ts_res[t, idx] = y0[t] - gx


def run_dem_err_numba(ts_data, pbase, range_dist, sin_inc_angle,
                     G_defo, date_flag, mask,
                     ridge: float = 1e-12,
                     out_delta_z=None, out_ts_cor=None, out_ts_res=None):
    """Driver for the DEM-error Numba kernel.

    Parameters
    ----------
    ts_data : (num_date, num_pixel) float32
    pbase   : (num_date, num_pixel) or (num_date, 1) float32
    range_dist, sin_inc_angle : (num_pixel,) float32 or 1-element array
    G_defo  : (num_date, num_defo) float32  — shared design matrix
    date_flag : (num_date,) bool
    mask    : (num_pixel,) bool — True = invert this pixel
    ridge : regularization, relative to the diagonal of G^T G

    Returns
    -------
    delta_z : (num_pixel,) float32
    ts_cor  : (num_date, num_pixel) float32
    ts_res  : (num_date, num_pixel) float32
    """
    ts_data = np.ascontiguousarray(ts_data, dtype=np.float32)
    pbase = np.ascontiguousarray(pbase, dtype=np.float32)
    G_defo = np.ascontiguousarray(G_defo, dtype=np.float32)
    date_flag = np.ascontiguousarray(date_flag, dtype=np.bool_)

    num_date, num_pixel = ts_data.shape

    pbase_per_pixel = (pbase.shape[1] == num_pixel)
    if range_dist.size == num_pixel:
        range_dist_arr = np.ascontiguousarray(range_dist.flatten(), dtype=np.float32)
        sin_inc_arr = np.ascontiguousarray(sin_inc_angle.flatten(), dtype=np.float32)
        geom_per_pixel = True
    else:
        range_dist_arr = np.array([float(range_dist.flat[0])], dtype=np.float32)
        sin_inc_arr = np.array([float(sin_inc_angle.flat[0])], dtype=np.float32)
        geom_per_pixel = False

    idx_valid = np.where(mask)[0].astype(np.int64)
    delta_z = out_delta_z if out_delta_z is not None else np.zeros(num_pixel, dtype=np.float32)
    ts_cor = out_ts_cor if out_ts_cor is not None else np.zeros((num_date, num_pixel), dtype=np.float32)
    ts_res = out_ts_res if out_ts_res is not None else np.zeros((num_date, num_pixel), dtype=np.float32)

    dem_err_kernel(ts_data, pbase, range_dist_arr, sin_inc_arr,
                   G_defo, date_flag, idx_valid, float(ridge),
                   pbase_per_pixel, geom_per_pixel,
                   delta_z, ts_cor, ts_res)

    return delta_z, ts_cor, ts_res
