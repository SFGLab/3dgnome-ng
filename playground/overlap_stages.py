"""Trace of the overlaps of the chain by stage: the start of the smooth stage, its end and the cross block relaxation.

    python playground/overlap_stages.py CONFIG DATA_DIR REGION [-n 4] [--key section.name=value ...]

Runs the region on the config with every key given, on the numba executors, and records every call of the numba
smooth kernel with its chain before and after. A call with the orientation term is the smooth stage of a block and
a call without it is the relaxation. An overlap is a pair of beads that are not chain neighbours closer than 0.7 of
the median bond of the chain, the count of the battery. Printed per stage, per thousand beads:

- the overlaps of the chain at the start of the call and at its end,
- the share of the overlaps with a bead within two beads of a fixed bead, a node,
- the pairs of nodes closer than 1.33 bonds at the start, per thousand nodes, and the share of the overlaps at the
  end that join two stretches whose four nodes are within three bonds of each other.

Reads `data/` of the directory it is started in.
"""

from __future__ import annotations

import argparse
import configparser
import os
import threading
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
from scipy.spatial import cKDTree

import gnome3d.mc.numba as mc_numba
from gnome3d.data import ContactData
from gnome3d.io import parse_region
from gnome3d.settings import Settings
from gnome3d.simulate import simulate

parser = argparse.ArgumentParser()
parser.add_argument("config")
parser.add_argument("data_dir")
parser.add_argument("region")
parser.add_argument("-n", type=int, default=4)
parser.add_argument("--key", action="append", default=[])
args = parser.parse_args()

records: list[dict[str, Any]] = []
lock = threading.Lock()
original = mc_numba.mc_smooth_numba


def recorded(pos, dtn, fixed, step, s, chars=None, *rest, **kw):  # noqa: ANN001, ANN002, ANN003, ANN202
    before = np.array(pos, dtype=np.float64)
    score = original(pos, dtn, fixed, step, s, chars, *rest, **kw)
    with lock:
        records.append(
            {
                "before": before,
                "after": np.array(pos, dtype=np.float64),
                "fixed": np.array(fixed, dtype=np.bool_),
                "stage": "smooth" if chars is not None else "relax",
            }
        )
    return score


mc_numba.mc_smooth_numba = recorded


def overlaps(pos: np.ndarray, bond: float) -> np.ndarray:
    pr = cKDTree(pos).query_pairs(0.7 * bond, output_type="ndarray")
    return pr[np.abs(pr[:, 0] - pr[:, 1]) > 1]


def stretch_ends(fixed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns for each bead the fixed bead at or before it and the one at or after it."""
    n = fixed.shape[0]
    idx = np.arange(n)
    f = np.flatnonzero(fixed)
    if f.size == 0:
        return np.zeros(n, dtype=np.int64), np.full(n, n - 1, dtype=np.int64)
    k = np.searchsorted(f, idx, side="right") - 1
    left = f[np.clip(k, 0, f.size - 1)]
    left[k < 0] = f[0]
    k2 = np.searchsorted(f, idx, side="left")
    right = f[np.clip(k2, 0, f.size - 1)]
    return left, right


cfg = configparser.ConfigParser()
cfg.read(args.config)
for kv in args.key:
    key, value = kv.split("=", 1)
    section, name = key.split(".", 1)
    cfg[section][name] = value
s = Settings()
s._load_from_parser(cfg)  # pyright: ignore[reportPrivateUsage]
s.data_dir = args.data_dir.rstrip("/") + "/"
s.mc_executor_arcs = "threaded"
s.mc_executor_estimate_dist = "threaded"
bed = parse_region(args.region)
data = ContactData.from_files(s, [bed.chr], bed)
simulate(s, data, [bed.chr], args.n, region=bed)

for stage in ("smooth", "relax"):
    recs = [r for r in records if r["stage"] == stage]
    beads = nodes = 0
    ov_before = ov_after = near_node = 0
    close_nodes = 0
    tangled = 0
    for r in recs:
        after, before, fixed = r["after"], r["before"], r["fixed"]
        n = after.shape[0]
        if n < 4:
            continue
        bond = float(np.median(np.linalg.norm(np.diff(after, axis=0), axis=1)))
        b0, b1 = overlaps(before, bond), overlaps(after, bond)
        beads += n
        ov_before += len(b0)
        ov_after += len(b1)
        f = np.flatnonzero(fixed)
        nodes += f.size
        if f.size:
            dist = np.min(np.abs(np.arange(n)[:, None] - f[None, :]), axis=1)
            near_node += int(((dist[b1[:, 0]] <= 2) | (dist[b1[:, 1]] <= 2)).sum()) if len(b1) else 0
            fp = cKDTree(before[f]).query_pairs(1.33 * bond, output_type="ndarray")
            close_nodes += int((np.abs(fp[:, 0] - fp[:, 1]) > 1).sum()) if len(fp) else 0
            left, right = stretch_ends(fixed)
            for i, j in b1:
                ends_i = before[[left[i], right[i]]]
                ends_j = before[[left[j], right[j]]]
                if np.min(np.linalg.norm(ends_i[:, None, :] - ends_j[None, :, :], axis=2)) < 3.0 * bond:
                    tangled += 1
    if beads == 0:
        print(f"{stage}: no call")
        continue
    print(
        f"{stage:6s} calls {len(recs):4d}  beads {beads:7d}  overlaps per 1000 beads at the start {1000 * ov_before / beads:7.1f}"
        f" at the end {1000 * ov_after / beads:7.1f}  share near a node {near_node / max(ov_after, 1):.2f}"
        f"  node pairs within 1.33 bonds at the start per 1000 nodes {1000 * close_nodes / max(nodes, 1):6.1f}"
        f"  overlaps between stretches with ends within 3 bonds {tangled / max(ov_after, 1):.2f}"
    )
