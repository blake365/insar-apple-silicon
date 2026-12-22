"""Numba-accelerated WLS pixel loop for MintPy's invert_network step.

Replaces the scipy.linalg.lstsq-per-pixel loop in ifgram_inversion.py
(run_ifgram_inversion_patch, WLS pixel-by-pixel branch) with a single
@njit(parallel=True) kernel that:
  - handles NaN masking via per-pixel weight=0
  - solves WLS via normal equations + linalg.solve, with a small ridge
    term for rank-deficient pixels
  - computes temporal coherence inline (no second per-pixel call)
  - assembles the cumsum-based time series

The kernel replicates MintPy's algorithm for:
    min_norm_velocity=True, weight_func='var', inv_quality_name='temporalCoherence'

which is the default path for unwrapPhase input.
"""

from __future__ import annotations
import math
import numpy as np
from numba import njit, prange


# Everything in fastmath=True except nnan and ninf. With those two, the compiler may
# assume NaN never occurs and drop the isnan() check that skips missing data.
SAFE_FASTMATH = {"reassoc", "nsz", "arcp", "contract", "afn"}


@njit(parallel=True, cache=True, fastmath=SAFE_FASTMATH, boundscheck=False)
def wls_kernel(
    stack_obs: np.ndarray,      # (num_pair, num_pixel) float32, NaN = invalid
    weight_sqrt: np.ndarray,    # (num_pair, num_pixel) float32
    B: np.ndarray,              # (num_pair, num_date-1) float32
    tbase_diff: np.ndarray,     # (num_date-1,) float32
    idx_valid: np.ndarray,      # (num_pixel2inv,) int64 — flat indices into num_pixel axis
    num_date: int,
    min_redundancy: float,
    tikhonov_eps: float,
    # outputs
    out_ts: np.ndarray,         # (num_date, num_pixel) float32
    out_tcoh: np.ndarray,       # (num_pixel,) float32
    out_num_obs: np.ndarray,    # (num_pixel,) int16
) -> None:
    num_pair = B.shape[0]
    num_unk = B.shape[1]                # = num_date - 1

    # A row of B is nonzero over the intervals its pair spans, which gives the
    # pair's two dates.
    first_date = np.zeros(num_pair, dtype=np.int64)
    last_date = np.zeros(num_pair, dtype=np.int64)
    for i in range(num_pair):
        found = False
        for j in range(num_unk):
            if B[i, j] != 0.0:
                if not found:
                    first_date[i] = j
                    found = True
                last_date[i] = j + 1

    for p in prange(idx_valid.shape[0]):
        idx = idx_valid[p]

        # Build effective y / sqrt(w) with invalid (NaN) rows zeroed.
        y_eff = np.empty(num_pair, dtype=np.float32)
        w_eff = np.empty(num_pair, dtype=np.float32)
        valid = np.empty(num_pair, dtype=np.bool_)
        num_valid = 0
        for i in range(num_pair):
            yi = stack_obs[i, idx]
            if math.isnan(yi):
                y_eff[i] = 0.0
                w_eff[i] = 0.0
                valid[i] = False
            else:
                y_eff[i] = yi
                w_eff[i] = weight_sqrt[i, idx]
                valid[i] = True
                num_valid += 1

        # Redundancy check, as in MintPy: every date except the first must appear
        # in at least min_redundancy valid pairs; otherwise skip the pixel.
        per_date = np.zeros(num_date, dtype=np.int64)
        for i in range(num_pair):
            if valid[i]:
                per_date[first_date[i]] += 1
                per_date[last_date[i]] += 1
        ok = True
        for d in range(1, num_date):
            if per_date[d] < min_redundancy:
                ok = False
                break
        if not ok:
            continue

        # Normal equations: (B^T W B) X = B^T W y   with W = diag(w^2)
        BtWB = np.zeros((num_unk, num_unk), dtype=np.float64)
        BtWy = np.zeros(num_unk, dtype=np.float64)
        for i in range(num_pair):
            w2 = np.float64(w_eff[i]) * w_eff[i]
            if w2 == 0.0:
                continue
            wy = w2 * y_eff[i]
            for j in range(num_unk):
                Bij = B[i, j]
                if Bij == 0.0:
                    continue
                BtWy[j] += Bij * wy
                Bij_w2 = Bij * w2
                for k in range(num_unk):
                    BtWB[j, k] += Bij_w2 * B[i, k]

        # Tikhonov-stabilize: (B^T W B + eps*I) X = B^T W y
        # The ridge only matters when missing data disconnects the network.
        for j in range(num_unk):
            BtWB[j, j] += tikhonov_eps

        # Solve — LAPACK gesv
        X = np.linalg.solve(BtWB, BtWy)

        # Timeseries via cumsum of X * tbase_diff
        out_ts[0, idx] = 0.0
        cum = 0.0
        for d in range(num_unk):
            cum += X[d] * tbase_diff[d]
            out_ts[d + 1, idx] = cum

        # Temporal coherence over valid obs only: |sum(exp(1j*(y - B@X)))| / num_valid
        real_sum = np.float32(0.0)
        imag_sum = np.float32(0.0)
        for i in range(num_pair):
            if valid[i]:
                Bx = np.float32(0.0)
                for j in range(num_unk):
                    Bx += B[i, j] * X[j]
                e = y_eff[i] - Bx
                real_sum += np.float32(math.cos(e))
                imag_sum += np.float32(math.sin(e))
        out_tcoh[idx] = math.sqrt(real_sum * real_sum + imag_sum * imag_sum) / num_valid
        out_num_obs[idx] = num_valid


def run_wls_numba(stack_obs, weight_sqrt, B, tbase_diff, mask, num_date,
                  min_redundancy: float = 1.0, tikhonov_eps: float = 1e-9,
                  out_ts=None, out_inv_quality=None, out_num_inv_obs=None):
    """Driver that wraps the kernel and returns the same outputs as
    MintPy's run_ifgram_inversion_patch would.

    If out_* arrays are provided, they are filled in-place (only pixels
    in `mask` are written); otherwise fresh arrays are allocated.

    Parameters
    ----------
    stack_obs : (num_pair, num_pixel) float32
    weight_sqrt : (num_pair, num_pixel) float32
    B : (num_pair, num_date-1) float32
    tbase_diff : (num_date-1,) float32  (shape will be reshaped from column)
    mask : (num_pixel,) bool — True = invert this pixel
    num_date : int
    min_redundancy : float — as in MintPy
    tikhonov_eps : float — ridge added to the diagonal

    Returns
    -------
    ts : (num_date, num_pixel) float32
    inv_quality : (num_pixel,) float32  (temporal coherence)
    num_inv_obs : (num_pixel,) int16
    """
    num_pair, num_pixel = stack_obs.shape
    stack_obs = np.ascontiguousarray(stack_obs, dtype=np.float32)
    weight_sqrt = np.ascontiguousarray(weight_sqrt, dtype=np.float32)
    B = np.ascontiguousarray(B, dtype=np.float32)
    tbase_diff = np.ascontiguousarray(tbase_diff, dtype=np.float32).flatten()

    idx_valid = np.where(mask)[0].astype(np.int64)
    ts = out_ts if out_ts is not None else np.zeros((num_date, num_pixel), dtype=np.float32)
    tcoh = out_inv_quality if out_inv_quality is not None else np.zeros(num_pixel, dtype=np.float32)
    num_obs = out_num_inv_obs if out_num_inv_obs is not None else np.zeros(num_pixel, dtype=np.int16)

    wls_kernel(stack_obs, weight_sqrt, B, tbase_diff, idx_valid,
               num_date, float(min_redundancy), float(tikhonov_eps),
               ts, tcoh, num_obs)

    return ts, tcoh, num_obs
