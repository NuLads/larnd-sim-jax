"""Expected multiple-scattering displacement of a stopping proton from its fitted line.

A proton of range L scatters in angle as it slows down. Per plane, the projected
angle does a random walk with the Highland rate

    d<θ²>/ds = (13.6 MeV / βcp(R))² / X0,     X0 = 14 cm (LAr), R = residual range

(reco/kalman/filter.py: ms_sigma_theta, βp from the NIST range table; the
logarithmic correction of the Highland formula is left out). The position
across the track is the integral of the angle. A line reco fits a straight line
through the hits, so what matters is the displacement from the least-squares
line through the whole track, not from the start direction.

`displacement_table` simulates such walks for a grid of track lengths and
returns the rms displacement per plane, σ1(L, u), against the fractional
position u = R / L along the track (u = 0 at the stop). `sample_offsets` draws
one random realisation for a given track, for inputs that need a scattered
track rather than its ensemble width. Neither uses per-track truth.
"""
import numpy as np

from reco.kalman.filter import ms_sigma_theta

STEP = 0.02          # cm, random-walk step
N_U = 50             # fractional-position bins


def _walks(L, n, rng, step=STEP):
    """(n, m) displacements from the least-squares line, per plane, and the R of each step."""
    m = max(int(round(L / step)), 4)
    s = (np.arange(m) + 0.5) * (L / m)            # arc length from the start
    R = L - s                                     # residual range
    k = ms_sigma_theta(R, L / m) ** 2             # angle variance added per step
    dtheta = rng.standard_normal((n, m)) * np.sqrt(k)[None, :]
    y = np.cumsum(np.cumsum(dtheta, axis=1) * (L / m), axis=1)
    A = np.c_[np.ones(m), s - s.mean()]           # least-squares line y = a + b s
    coef = np.linalg.lstsq(A, y.T, rcond=None)[0]
    return y - (A @ coef).T, R


def displacement_table(L_grid=None, n_walk=4000, seed=12345):
    """Return (L_grid, u_centres, sigma1[len(L), N_U]) in cm."""
    if L_grid is None:
        L_grid = np.r_[np.arange(0.5, 10.0, 0.5), np.arange(10.0, 41.0, 1.0)]
    rng = np.random.default_rng(seed)
    edges = np.linspace(0.0, 1.0, N_U + 1)
    u_c = 0.5 * (edges[1:] + edges[:-1])
    sig = np.zeros((len(L_grid), N_U))
    for i, L in enumerate(L_grid):
        r, R = _walks(L, n_walk, rng)
        b = np.clip(np.digitize(R / L, edges) - 1, 0, N_U - 1)
        v = np.bincount(b, weights=(r ** 2).mean(axis=0), minlength=N_U) / np.maximum(np.bincount(b, minlength=N_U), 1)
        sig[i] = np.sqrt(v)
    return np.asarray(L_grid, float), u_c, sig


def sigma1(table, L, R):
    """Per-plane rms displacement [cm] at residual range(s) R on a track of length L."""
    Lg, u_c, sig = table
    u = np.clip(np.asarray(R, float) / max(L, 1e-6), 0.0, 1.0)
    j = np.clip(np.searchsorted(Lg, L) - 1, 0, len(Lg) - 2)
    f = np.clip((L - Lg[j]) / (Lg[j + 1] - Lg[j]), 0.0, 1.0)
    row = (1 - f) * sig[j] + f * sig[j + 1]
    return np.interp(u, u_c, row)


def sample_offsets(L, R, rng, step=STEP):
    """One random realisation: displacement [cm] in two perpendicular planes at residual ranges R."""
    out = []
    for _ in range(2):
        r, Rw = _walks(L, 1, rng, step)
        out.append(np.interp(R, Rw[::-1], r[0, ::-1]))
    return np.stack(out, axis=1)
