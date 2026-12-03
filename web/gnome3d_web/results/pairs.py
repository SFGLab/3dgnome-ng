"""The pairs of places a visitor lists, with the 3D distance of each pair in the structures of two jobs."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..jobs import store
from .compare import _rank_p, _spread
from .shapes import PairChanges, SkippedLine
from .views import MAX_GAP, nearest, positions

MAX_PAIRS = 500
MAX_TEXT = 200_000
_REGION = re.compile(r"(?:chr)?(\w+):([\d,]+)(?:-([\d,]+))?", re.IGNORECASE)

# A place of a line: its chromosome, its position in bp and the words of the line for it.
Place = tuple[str, int, str]


class NoPlace(ValueError):
    """A word of a line that is no place, with the reason."""


def _whole(text: str) -> int | None:
    bare = text.replace(",", "")
    return int(bare) if bare.isdigit() else None


def _place(word: str, tss: dict[str, tuple[str, int]]) -> Place:
    """Returns the place of a word: a position, the middle of a region or the TSS of a gene.

    @raises NoPlace for a word that is none of them
    """
    m = _REGION.fullmatch(word)
    if m:
        start, end = _whole(m.group(2)), _whole(m.group(3) or m.group(2))
        if start is None or end is None or end < start:
            raise NoPlace(f"{word} is not a position or a region")
        return f"chr{m.group(1)}", (start + end) // 2, word
    gene = tss.get(word.upper())
    if gene is None:
        raise NoPlace(f"{word} is not a position such as chr1:12,063,000 and not a gene of this cell type")
    return gene[0], gene[1], word


def parse(text: str, tss: dict[str, tuple[str, int]]) -> tuple[list[tuple[int, Place, Place, str]], list[SkippedLine]]:
    """Returns the pairs of a list and the lines that are no pair.

    A line has two places and a name after them, which may be left out. A place is a position, a
    region or a gene name. A line of six columns or more whose columns 2, 3, 5 and 6 are whole
    numbers is a BEDPE line: its two regions are the places and its seventh column is the name.
    Empty lines and lines that start with # are left out.

    @param tss the chromosome and the TSS of each gene by its name in capitals
    """
    pairs: list[tuple[int, Place, Place, str]] = []
    skipped: list[SkippedLine] = []
    for n, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if len(pairs) >= MAX_PAIRS:
            skipped.append({"line": n, "text": line[:120], "reason": f"A list can have up to {MAX_PAIRS} pairs."})
            continue
        w = line.split()
        try:
            if len(w) >= 6 and all(_whole(w[k]) is not None for k in (1, 2, 4, 5)):
                first = _place(f"{w[0]}:{w[1]}-{w[2]}", tss)
                second = _place(f"{w[3]}:{w[4]}-{w[5]}", tss)
                name = w[6] if len(w) > 6 and _whole(w[6]) is None else ""
            elif len(w) >= 2:
                first, second, name = _place(w[0], tss), _place(w[1], tss), " ".join(w[2:])
                # A pair without a name that has a gene is shown by the words of its two places.
                if not name and not (_REGION.fullmatch(w[0]) and _REGION.fullmatch(w[1])):
                    name = f"{w[0]} to {w[1]}"
            else:
                raise NoPlace("A line needs two places")
        except NoPlace as e:
            skipped.append({"line": n, "text": line[:120], "reason": f"{e}."})
            continue
        pairs.append((n, first, second, name[:80]))
    return pairs, skipped


def _chrom(job: Path) -> str:
    return str(store.status(job).get("region", "")).partition(":")[0]


def compare_pairs(a: Path, b: Path, text: str, genes: pd.DataFrame) -> PairChanges:
    """Returns the distance of each listed pair in the structures of job a and of job b: the mean and
    the SD of each job, the ratio b over a and the p of a Mann-Whitney U test, in the order of the
    list. A line that is no pair and a pair that one of the jobs does not model are returned as
    skipped, each with its reason. Positions are read as they are in both jobs.

    @param genes the gene table of the cell type of job a, for a place given as a gene name
    """
    tss = {str(g).upper(): (str(c), int(t)) for g, c, t in zip(genes["name"], genes["chrom"], genes["tss"], strict=True)}
    pairs, skipped = parse(text[:MAX_TEXT], tss)
    sides = []
    for job, who in ((a, "this job"), (b, "the other job")):
        pos, mid = positions(job)
        sides.append((_chrom(job), pos, mid, who))
    rows = []
    for n, first, second, name in pairs:
        reason = ""
        values: list[list[float]] = []
        for chrom, pos, mid, who in sides:
            beads = []
            for where, bp, word in (first, second):
                k, off = nearest(mid, bp)
                if where != chrom:
                    reason = f"{word} is on {where} and {who} models {chrom}."
                elif abs(off) > MAX_GAP:
                    reason = f"{word} is {abs(off) / 1000:.0f} kb from the nearest bead of {who}."
                beads.append(k)
            if reason:
                break
            if beads[0] == beads[1]:
                reason = f"The two places are in the same bead of {who}."
                break
            values.append([round(float(np.linalg.norm(p[beads[0]] - p[beads[1]])), 3) for p in pos])
        if reason:
            skipped.append({"line": n, "text": f"{first[2]} {second[2]}", "reason": reason})
            continue
        x, y = _spread(values[0]), _spread(values[1])
        rows.append(
            {
                "line": n,
                "name": name,
                "chrom": first[0],
                "a_bp": first[1],
                "b_bp": second[1],
                "linear_bp": abs(second[1] - first[1]),
                "a": x,
                "b": y,
                "ratio": y["mean"] / x["mean"] if x["mean"] > 0 else 1.0,
                "p": _rank_p(values[0], values[1]),
            }
        )
    return {"rows": rows, "skipped": sorted(skipped, key=lambda s: s["line"])}  # type: ignore[typeddict-item]
