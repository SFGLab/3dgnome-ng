"""The values of a track on stretches of the genome, the beads of a job or the bins of a preview."""

from __future__ import annotations

import numpy as np
from personal3d.lift import Lift

from .read import Window

# A value is kept to this many significant digits. A page shows fewer.
DIGITS = 5


def _integral(start: np.ndarray, end: np.ndarray, weight: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Returns the integral of the stretches from the far left to each position of `at`. A stretch
    adds its weight on every base it covers and stretches that overlap add up."""
    if len(start) == 0:
        return np.zeros(len(at))
    knots = np.concatenate([start, end]).astype(np.float64)
    slope = np.concatenate([weight, -weight]).astype(np.float64)
    order = np.argsort(knots, kind="stable")
    knots, slope = knots[order], np.cumsum(slope[order])
    total = np.concatenate([[0.0], np.cumsum(slope[:-1] * np.diff(knots))])
    return np.interp(at, knots, total, left=0.0, right=total[-1])


def _over(start: np.ndarray, end: np.ndarray, weight: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Returns the integral of the stretches over each span from lo to hi."""
    return _integral(start, end, weight, hi.astype(np.float64)) - _integral(start, end, weight, lo.astype(np.float64))


def on_spans(w: Window, lo: np.ndarray, hi: np.ndarray) -> list[float | None]:
    """Returns the value of a track on each span from lo to hi.

    A signal has the mean over the bases of the span that the track covers and None when it
    covers none. Intervals have the share of the span they cover. States have the number of the
    state that covers most of the span and None when no state covers a base of it.
    """
    lo, hi = np.asarray(lo, np.int64), np.asarray(hi, np.int64)
    ones = np.ones(len(w.start))
    if w.kind == "signal":
        covered = _over(w.start, w.end, ones, lo, hi)
        total = _over(w.start, w.end, w.value.astype(np.float64), lo, hi)
        return [None if c < 0.5 else _round(t / c) for t, c in zip(total, covered, strict=True)]
    if w.kind == "intervals":
        covered = _over(w.start, w.end, ones, lo, hi)
        length = np.maximum(hi - lo, 1)
        return [round(float(min(1.0, c / n)), 3) for c, n in zip(covered, length, strict=True)]
    per = np.stack([_over(w.start[w.value == k], w.end[w.value == k], ones[w.value == k], lo, hi) for k in range(len(w.states))]) if w.states else np.zeros((1, len(lo)))
    best = per.argmax(axis=0)
    return [None if per[k, i] < 0.5 else float(k) for i, k in enumerate(best)]


def _round(x: float) -> float:
    return float(f"{x:.{DIGITS}g}")


def preview(w: Window, start: int, end: int, bins: int) -> list[float | None]:
    """Returns the values of a track on equal bins over a region."""
    edges = np.linspace(start, end, bins + 1).round().astype(np.int64)
    return on_spans(w, edges[:-1], np.maximum(edges[1:], edges[:-1] + 1))


def spread(w: Window) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Returns the lowest and the highest value of a signal and its values at 2% and 98% of the
    bases it covers, None for a signal without a row and for the other kinds."""
    if w.kind != "signal" or len(w.value) == 0:
        return None
    order = np.argsort(w.value, kind="stable")
    v = w.value[order].astype(np.float64)
    weight = np.cumsum(np.maximum(w.end - w.start, 1)[order])
    at = np.searchsorted(weight, np.array([0.02, 0.98]) * weight[-1])
    lo, hi = (float(v[min(k, len(v) - 1)]) for k in at)
    return (_round(float(v[0])), _round(float(v[-1]))), (_round(lo), _round(hi))


def lifted(w: Window, lift: Lift) -> Window:
    """Returns a window in the coordinates of a haplotype. A stretch is cut at the ends of every
    variant. A piece inside a deletion is dropped, a piece inside an inversion is turned and a
    piece inside a duplication is there twice."""
    cuts = np.unique(np.array([p for _, a, b, _ in lift.events for p in (a, b)], dtype=np.int64))
    if len(cuts) == 0 or len(w.start) == 0:
        return w
    # The pieces of each stretch between the cuts that fall inside it.
    first = np.searchsorted(cuts, w.start, side="right")
    last = np.searchsorted(cuts, w.end, side="left")
    pieces = last - first + 1
    row = np.repeat(np.arange(len(w.start)), pieces)
    k = np.arange(len(row)) - np.repeat(np.cumsum(pieces) - pieces, pieces)
    at = first[row] + k
    start = np.where(k == 0, w.start[row], cuts[np.clip(at - 1, 0, len(cuts) - 1)])
    end = np.where(k == pieces[row] - 1, w.end[row], cuts[np.clip(at, 0, len(cuts) - 1)])
    value = w.value[row]
    a, b = lift.many(start), lift.many(end - 1)
    twin_a, twin_b = lift.copies(start), lift.copies(end - 1)
    kept, twin = (a >= 0) & (b >= 0), (twin_a >= 0) & (twin_b >= 0)
    lo = np.concatenate([np.minimum(a, b)[kept], np.minimum(twin_a, twin_b)[twin]])
    hi = np.concatenate([np.maximum(a, b)[kept], np.maximum(twin_a, twin_b)[twin]]) + 1
    value = np.concatenate([value[kept], value[twin]])
    order = np.argsort(lo, kind="stable")
    return Window(w.kind, w.format, lo[order], hi[order], value[order], w.states, w.chroms)
