"""Writes the methylation of a whole genome bisulfite experiment as a bigWig, for a track of the site.

    python web/scripts/make_methylation_track.py IN.bed.gz OUT.bw [--min-coverage 5]

IN is a bedMethyl file, as ENCODE gives the methylation state at CpG of an experiment: a line a
cytosine with the reads that cover it in column 10 and the percentage of them that are methylated in
column 11. OUT has that percentage as a share from 0 to 1 over the base of each cytosine.

A cytosine with fewer reads than --min-coverage is left out. With few reads the share is one of a
few values, 0, a half or 1. It says little. Five reads is the choice of this script and no
measured value. A cytosine that is left out has no value in the track.

The file needs memory for one chromosome at a time. The chromosomes are those of the first 22, X
and Y that the file has, in the order of the file, which a bigWig asks to be sorted.
"""

from __future__ import annotations

import argparse
import gzip
import sys
from pathlib import Path

import numpy as np
import pyBigWig

CHROMS = [f"chr{i}" for i in range(1, 23)] + ["chrX", "chrY"]


def rows(path: Path, min_coverage: int):  # noqa: ANN201
    """Yields chromosome, starts and shares of a bedMethyl file, a chromosome at a time. The lines
    of a chromosome are together in the file."""
    chrom, starts, shares = "", [], []
    opened = gzip.open(path, "rt") if path.name.endswith(".gz") else path.open()
    with opened as f:
        for line in f:
            if line.startswith(("#", "track", "browser")):
                continue
            c = line.split("\t", 11)
            if c[0] != chrom:
                if starts:
                    yield chrom, np.array(starts, np.int64), np.array(shares, np.float32)
                chrom, starts, shares = c[0], [], []
            if int(c[9]) >= min_coverage:
                starts.append(int(c[1]))
                shares.append(float(c[10]) / 100.0)
    if starts:
        yield chrom, np.array(starts, np.int64), np.array(shares, np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("bed", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--min-coverage", type=int, default=5)
    a = ap.parse_args()
    kept: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for chrom, starts, shares in rows(a.bed, a.min_coverage):
        if chrom not in CHROMS:
            continue
        if chrom in kept:
            sys.exit(f"{a.bed}: the lines of {chrom} are in two places of the file. Sort the file by chromosome and start, then run this script again.")
        order = np.argsort(starts, kind="stable")
        starts, shares = starts[order], shares[order]
        # Two lines on one base are the two strands of a file that has the position of the pair. The first is kept.
        first = np.r_[True, np.diff(starts) > 0]
        kept[chrom] = (starts[first], shares[first])
        print(f"{chrom}: {int(first.sum()):,} cytosines with {a.min_coverage} reads or more", flush=True)
    if not kept:
        sys.exit(f"{a.bed}: no line of chr1 to chr22, chrX or chrY has {a.min_coverage} reads or more.")
    bw = pyBigWig.open(str(a.out), "w")
    bw.addHeader([(c, int(kept[c][0][-1]) + 1) for c in kept])
    for c, (starts, shares) in kept.items():
        bw.addEntries([c] * len(starts), starts.tolist(), ends=(starts + 1).tolist(), values=shares.astype(float).tolist())
    bw.close()
    total = sum(len(v[0]) for v in kept.values())
    print(f"wrote {a.out}: {total:,} cytosines on {len(kept)} chromosomes")


if __name__ == "__main__":
    main()
