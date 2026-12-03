"""The check of an uploaded or linked track and the window an upload keeps for a region."""

from __future__ import annotations

import json
from pathlib import Path

from .. import remote
from ..files import write_whole
from ..uploads import store
from ..uploads.checks import Check, Problem
from . import bins
from .read import TrackError, Window, is_bigwig, read_file
from .shapes import TrackFound

WINDOW, FOUND = "window.npz", "found.json"
# The bins of the preview of a check.
BINS = 240
FORMAT = {"bedgraph": "bedGraph", "bedmethyl": "bedMethyl", "bed": "BED", "bigwig": "bigWig"}
Region = tuple[str, int, int]


def _n(count: int, one: str, many: str) -> str:
    return f"{count:,} {one if count == 1 else many}"


def text(region: Region) -> str:
    return f"{region[0]}:{region[1]}-{region[2]}"


def found(w: Window, region: Region) -> TrackFound:
    """Returns what the page shows of the window of a track."""
    spread = bins.spread(w)
    return {
        "kind": w.kind,
        "format": w.format,
        "rows": len(w.start),
        "limits": spread[0] if spread else None,
        "range": spread[1] if spread else None,
        "states": w.states,
        "preview": bins.preview(w, region[1], region[2], BINS),
        "chroms": w.chroms,
    }


def summary(f: TrackFound) -> str:
    """Returns the line of the dialog about a track that has rows in the region."""
    name = FORMAT[f["format"]]
    if f["kind"] == "signal":
        lo, hi = f["limits"] or (0.0, 0.0)
        return f"A signal from a {name} file. {_n(f['rows'], 'row is', 'rows are')} in the region, with values from {lo:g} to {hi:g}."
    if f["kind"] == "states":
        return f"{_n(len(f['states']), 'state', 'states')} from a {name} file. {_n(f['rows'], 'stretch is', 'stretches are')} in the region."
    return f"Intervals from a {name} file. {_n(f['rows'], 'interval is', 'intervals are')} in the region."


def empty(f: TrackFound, region: Region) -> Problem:
    """Returns the refusal of a track with no row in the region."""
    seen = ", ".join(f["chroms"][:5])
    return Problem(0, f"No row of the file is in {region[0]}:{region[1]:,}-{region[2]:,}.", f"The file has rows on {seen}. Check the genome build of the file and the region." if seen else "Check the genome build of the file and the region.")


def cut(d: Path, region: Region, allow_private: bool) -> Window:
    """Reads the window of the track of an upload for a region, from its file, from its link or from
    the file of a track of the site.

    @raises TrackError for a file that is no track
    @raises remote.RemoteError for a link that cannot be read
    """
    m = store.meta(d)
    link, hosted = m.get("link"), m.get("hosted")
    if link:
        return remote.track_window(link, *region, allow_private)
    return read_file(Path(hosted) if hosted else store.data_file(d), *region)


def keep(d: Path, w: Window, region: Region) -> TrackFound:
    """Writes the window of an upload and what the check found in it, with the region they are for."""
    f = found(w, region)
    w.save(d / WINDOW)
    write_whole(d / FOUND, json.dumps({"region": text(region), "found": f}))
    return f


def check(d: Path, region: Region, allow_private: bool) -> Check:
    """Checks the track of an upload against a region and keeps its window."""
    try:
        w = cut(d, region, allow_private)
    except TrackError as e:
        return Check(False, error=Problem(e.line, e.found, e.fix))
    f = keep(d, w, region)
    if f["rows"] == 0:
        return Check(False, error=empty(f, region), track=f)
    return Check(True, summary(f), track=f)


def window_for(d: Path, region: Region, allow_private: bool) -> tuple[Window, TrackFound]:
    """Returns the window of the track of an upload for a region and what it holds. The kept
    window is the answer for the region of the check. Another region is cut from the file or the
    link again.

    @raises TrackError, remote.RemoteError as `cut` does
    """
    kept = json.loads((d / FOUND).read_text()) if (d / FOUND).is_file() else None
    if kept and kept["region"] == text(region):
        f: TrackFound = kept["found"]
        return Window.load(d / WINDOW, f["kind"], f["format"], f["states"]), f
    w = cut(d, region, allow_private)
    return w, found(w, region)


def source(d: Path) -> tuple[str, str, str]:
    """Returns the name a track of an upload is shown by, its link and the id of a track of the
    site, each empty for a track that has none."""
    m = store.meta(d)
    return str(m.get("link_name", m["name"])), str(m.get("link", "")), str(m.get("hosted_id", ""))


def source_file(d: Path) -> Path | None:
    """Returns the uploaded file of a track, None for a track read from a link or held by the site."""
    m = store.meta(d)
    return None if m.get("link") or m.get("hosted") else store.data_file(d)


__all__ = ["BINS", "check", "cut", "is_bigwig", "source", "source_file", "window_for"]
