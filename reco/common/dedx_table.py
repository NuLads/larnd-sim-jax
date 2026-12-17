"""NIST proton dE/dx vs range table — matches reconstruct_seg_01.py."""
import os
import numpy as np
from scipy.interpolate import interp1d

_TABLE_PATH = os.path.join(os.path.dirname(__file__), "NIST_proton_read.txt")
_RHO = 1.38  # g/cm^3  (same as reconstruct_seg_01.py)


def _load_table():
    # Columns (whitespace-separated):
    #   col 0 = KE [MeV], col 1 = dE/dx [MeV cm^2/g], col 2 = range [g/cm^2]
    arr = np.loadtxt(_TABLE_PATH, skiprows=1)
    dEdx = arr[:, 1] * _RHO           # MeV/cm
    Range = arr[:, 2] / _RHO          # cm
    return Range, dEdx


_RANGE, _DEDX = _load_table()
_INTERP = interp1d(
    _RANGE, _DEDX, kind="cubic",
    bounds_error=False, fill_value=(_DEDX[0], _DEDX[-1]),
)


def dEdx_by_range(residual_range):
    """Return proton dE/dx [MeV/cm] at a given residual range [cm]."""
    return _INTERP(residual_range)
