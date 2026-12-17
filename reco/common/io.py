"""I/O helpers for the stopping-proton reconstruction.

Input  (hit-level, from larndsim):     per-track group `batch_{i}` with
                                       `pix_x, pix_y, pix_z, Q, ticks, adc, eventID`.
Output (segmented, dx=0.01 cm):        single `segments` dataset with the
                                       fields used by larndsim's data loader
                                       (see e.g. output_23771825_0000-edepsim_lbl_
                                       …_reco_pos_dE_seg_step_0.01cm_range_0.05cm.h5).

Note the drift-axis swap: the input stores drift along `pix_z`; the
larndsim data loader expects drift along `x`. All reco modules therefore
map  (drift, y, lateral) ← (pix_z, pix_y, pix_x).
"""
import os
from typing import Iterator, Tuple

import h5py
import numpy as np


SEGMENT_DTYPE = np.dtype([
    ("event_id",       "<u4"),
    ("vertex_id",      "<u8"),
    ("file_vertex_id", "<u8"),
    ("segment_id",     "<u4"),
    ("z_end",          "<f4"),
    ("traj_id",        "<i4"),
    ("file_traj_id",   "<u4"),
    ("tran_diff",      "<f4"),
    ("z_start",        "<f4"),
    ("x_end",          "<f4"),
    ("y_end",          "<f4"),
    ("n_electrons",    "<u4"),
    ("pdg_id",         "<i4"),
    ("x_start",        "<f4"),
    ("y_start",        "<f4"),
    ("t_start",        "<f4"),
    ("t0_start",       "<f8"),
    ("t0_end",         "<f8"),
    ("t0",             "<f8"),
    ("dx",             "<f4"),
    ("long_diff",      "<f4"),
    ("pixel_plane",    "<i4"),
    ("t_end",          "<f4"),
    ("dEdx",           "<f4"),
    ("dE",             "<f4"),
    ("t",              "<f4"),
    ("y",              "<f4"),
    ("x",              "<f4"),
    ("z",              "<f4"),
    ("n_photons",      "<f4"),
    ("range",          "<f4"),
    ("range_dE",       "<f4"),
])


def iter_tracks(path, limit=None) -> Iterator[Tuple[int, int, np.ndarray, np.ndarray, np.ndarray]]:
    """Yield (batch_index, event_id, pts_[Nx3 in LArndsim drift-swapped order], Q, ticks).
    Point order per row: (x=drift, y, z=lateral) — matches reconstruct_seg_01.py."""
    with h5py.File(path, "r") as f:
        batches = sorted(f.keys(), key=lambda s: int(s.split("_")[1]))
        if limit is not None:
            batches = batches[:limit]
        for b in batches:
            g = f[b]
            if "pix_x" not in g:
                continue
            n_hits = g["pix_x"].shape[0]
            if n_hits == 0:
                # Empty batches do occur in the hit file (fully-absorbed or
                # cut tracks). Skip rather than crash downstream clustering.
                continue
            # Drop padding hits. The JAX larndsim writes fixed-length arrays
            # per batch; unused slots are parked at the origin pixel
            # (pix_x = pix_y = 0.222) and tagged with eventID=0 (which is a
            # VALID event-id for the first real event, so we can't filter on
            # eventID alone). The reliable signature is pix_x ≈ pix_y ≈ 0.222.
            px = np.asarray(g["pix_x"][:], dtype=float)
            py = np.asarray(g["pix_y"][:], dtype=float)
            pz = np.asarray(g["pix_z"][:], dtype=float)
            pad_mask = (np.abs(px - 0.222) < 1e-3) & (np.abs(py - 0.222) < 1e-3)
            keep = ~pad_mask
            if not keep.any():
                continue
            ev_all = g["eventID"][:]
            # Pick the dominant non-padding eventID (= real track).
            ev_real = ev_all[keep]
            vals, counts = np.unique(ev_real, return_counts=True)
            ev = int(vals[np.argmax(counts)])
            # drift ← pix_z, y ← pix_y, lateral ← pix_x  (same swap as original)
            pts = np.stack([pz[keep], py[keep], px[keep]], axis=1)
            Q = np.asarray(g["Q"][:], dtype=float)[keep]
            tk = np.asarray(g["ticks"][:], dtype=float)[keep]
            yield int(b.split("_")[1]), ev, pts, Q, tk


def write_segments(path, segments):
    """Write a `segments` dataset at `path`. Overwrites if exists."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("segments", data=segments, compression="gzip", compression_opts=4)
