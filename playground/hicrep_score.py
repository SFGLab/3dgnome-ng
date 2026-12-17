"""Scores the pooled ensemble map of each tool with the SCC of the hicrep package against two references.

    python playground/hicrep_score.py [--microc DIR] HIC.npz DATA_DIR STEP_DIR [STEP_DIR ...]

HIC.npz holds raw Hi-C matrices at 25 kb under the keys `cell|chrom|origin`. The second reference is
the ChIA-PET singletons of the cell, DATA_DIR/<cell>/<cell>_singletons_lessthan3.bedpe, binned by the
midpoint of each end and weighted by the PET count. With `--microc` a third reference is the Micro-C map
DIR/microc_<cell>_5000.npz of chr1 from 0, summed to 25 kb, for an arm inside it. An arm directory is named
`<cell>_<chrom>_<start>_<end>_<tool>`. The model map is the one of `ensemble_score.py`, bead pairs within
the battery's contact radius summed over the structures.

The SCC is the per chromosome body of `hicrep.hicrepSCC`: diagonals 1 to dBPMax, both maps divided by
their totals, a mean filter of half size h and `sccByDiag`, which drops the cells zero in both maps and
weights a diagonal by its size and the variance of its ranks. The column `battery` is `_scc` of the
battery over every diagonal for comparison.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "playground"))

from hicrep.utils import meanFilterSparse, trimDiags  # noqa: E402
from hicrep.hicrep import sccByDiag  # noqa: E402
from validation_battery import CONTACT_BEADS, load  # noqa: E402

from legacy.validation.metrics.hic import _scc, simulated_contacts  # noqa: E402

RES = 25_000
D_BP_MAX = 5_000_000
HS = (0, 1, 5)
TOOLS = ("ours", "cudammc", "multimm_md", "multimm_min")
NAME = re.compile(r"^(?P<cell>[A-Z0-9]+)_(?P<chrom>chr\w+?)_(?P<start>\d+)_(?P<end>\d+)_(?P<tool>.+)$")


def hicrep_scc(a: np.ndarray, b: np.ndarray, res: int, h: int, d_bp_max: int = D_BP_MAX) -> float:
    """Returns the hicrep SCC of two square maps as `hicrepSCC` computes it for one chromosome."""
    n_diags = min(1 + d_bp_max // res, a.shape[0])
    m1 = trimDiags(sp.coo_matrix(np.triu(a)), n_diags, False)
    m2 = trimDiags(sp.coo_matrix(np.triu(b)), n_diags, False)
    m1 = sp.coo_matrix(m1.astype(float) / m1.sum())
    m2 = sp.coo_matrix(m2.astype(float) / m2.sum())
    if h > 0:
        m1, m2 = meanFilterSparse(m1, h), meanFilterSparse(m2, h)
    return float(sccByDiag(m1, m2, n_diags))


def coarsen(m: np.ndarray, k: int) -> np.ndarray:
    """Sums k by k blocks of a square map."""
    n = m.shape[0] // k * k
    return m[:n, :n].reshape(n // k, k, n // k, k).sum(axis=(1, 3))


def chiapet_map(path: Path, chrom: str, start: int, end: int, res: int) -> np.ndarray:
    """Bins the intrachromosomal PETs of a window by the midpoints of their ends, weighted by count."""
    rows = np.loadtxt(path, dtype=str, usecols=(0, 1, 2, 3, 4, 5, 6))
    rows = rows[(rows[:, 0] == chrom) & (rows[:, 3] == chrom)]
    m1 = (rows[:, 1].astype(np.int64) + rows[:, 2].astype(np.int64)) // 2
    m2 = (rows[:, 4].astype(np.int64) + rows[:, 5].astype(np.int64)) // 2
    w = rows[:, 6].astype(float)
    n = (end - start) // res
    ok = (m1 >= start) & (m1 < start + n * res) & (m2 >= start) & (m2 < start + n * res)
    i, j = (m1[ok] - start) // res, (m2[ok] - start) // res
    out = np.zeros((n, n))
    np.add.at(out, (i, j), w[ok])
    np.add.at(out, (j, i), w[ok])
    out[np.diag_indices(n)] /= 2
    return out


def microc_map(path: Path, start: int, n: int, res: int) -> np.ndarray:
    """Sums a Micro-C slice of chr1, pixels `bin1`, `bin2` and `count` from `start`, to n bins of res from start."""
    z = np.load(path)
    i = (int(z["start"]) + z["bin1"] * int(z["binsize"]) - start) // res
    j = (int(z["start"]) + z["bin2"] * int(z["binsize"]) - start) // res
    ok = (i >= 0) & (j >= 0) & (i < n) & (j < n)
    out = np.zeros((n, n))
    np.add.at(out, (i[ok], j[ok]), z["count"][ok])
    lower = ok & (i != j)
    np.add.at(out, (j[lower], i[lower]), z["count"][lower])
    return out


def model_map(arm: Path, start: int, n: int, res: int) -> np.ndarray:
    """Sums the contact maps of the structures of an arm on the grid of n bins from start."""
    bins = start + res * np.arange(n, dtype=np.int64)
    sim = np.zeros((n, n))
    for c in sorted(arm.glob("*.cif")):
        p, m, _, _ = load(c)
        r = CONTACT_BEADS * float(np.median(np.linalg.norm(np.diff(p, axis=0), axis=1)))
        sim += simulated_contacts(p, m, bins, res, r)
    return sim


def main() -> None:
    microc: Path | None = None
    if sys.argv[1] == "--microc":
        microc = Path(sys.argv[2])
        del sys.argv[1:3]
    hic = np.load(sys.argv[1])
    data = Path(sys.argv[2])
    origins: dict[tuple[str, str], int] = {}
    for k in hic.files:
        cell, chrom, origin = k.split("|")
        origins[(cell, chrom)] = int(origin)
    head = "step\tcell\tregion\ttool\tn\treference\tres\tbattery\t" + "\t".join(f"hicrep_h{h}" for h in HS)
    print(head)
    for step in map(Path, sys.argv[3:]):
        arms = sorted(d for d in step.iterdir() if d.is_dir() and NAME.match(d.name))
        for arm in arms:
            g = NAME.match(arm.name)
            assert g is not None
            cell, chrom, tool = g["cell"], g["chrom"], g["tool"]
            if tool not in TOOLS:
                continue
            start, end = int(g["start"]) // RES * RES, int(g["end"])
            n = (end - start) // RES
            origin = origins[(cell, chrom)]
            off = (start - origin) // RES
            hic_m = hic[f"{cell}|{chrom}|{origin}"][off : off + n, off : off + n].astype(float)
            pet = chiapet_map(data / cell / f"{cell}_singletons_lessthan3.bedpe", chrom, start, end, RES)
            sim = model_map(arm, start, n, RES)
            n_cif = len(list(arm.glob("*.cif")))
            region = f"{chrom}:{start}-{end}"
            refs = [("hic_half_b", hic_m), ("chiapet_singletons", pet)]
            mc = microc / f"microc_{cell}_5000.npz" if microc else None
            if mc is not None and mc.exists() and chrom == "chr1" and end <= 60_000_000:
                refs.append(("microc", microc_map(mc, start, n, RES)))
            for ref_name, ref in refs:
                for k in (1, 4):
                    a, b = (sim, ref) if k == 1 else (coarsen(sim, k), coarsen(ref, k))
                    res = RES * k
                    vals = [_scc(a, b, a.shape[0] - 1)] + [hicrep_scc(a, b, res, h) for h in HS]
                    print(
                        f"{step.name}\t{cell}\t{region}\t{tool}\t{n_cif}\t{ref_name}\t{res}\t"
                        + "\t".join(f"{v:.4f}" for v in vals),
                        flush=True,
                    )


if __name__ == "__main__":
    main()
