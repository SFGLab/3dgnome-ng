"""The tracks of a job: their files in the job directory, their values on its beads and the
private copy of a shared job that takes a track."""

from __future__ import annotations

import contextlib
import json
import os
import secrets
import shutil
import time
from pathlib import Path

import numpy as np
from personal3d.lift import Lift

from ..catalog.model import Catalog
from ..errors import Refused
from ..files import write_whole
from ..jobs import store
from ..jobs.request import JobRequest
from ..jobs.run import request_variants
from . import bins, uploads
from .read import Window
from .shapes import Track, TrackFound, TrackIntervals, TrackRecord

DIR = store.TRACKS_DIR
RECORD, WINDOW, BEADS = "track.json", "window.npz", "beads.json"
ORIGIN = "origin.json"
MAX_TRACKS = 8
MAX_NAME = 60
# The slots of the palette of the page.
COLOURS = 6
Region = tuple[str, int, int]


def records(job: Path) -> list[TrackRecord]:
    """Returns the records of the tracks of a job, the first added first."""
    found = [json.loads(p.read_text()) for p in (job / DIR).glob(f"*/{RECORD}")] if (job / DIR).is_dir() else []
    return sorted(found, key=lambda r: (r["created"], r["id"]))


def _dir(job: Path, tid: str) -> Path:
    d = job / DIR / tid
    if not store.KEY.fullmatch(tid) or not (d / RECORD).is_file():
        raise KeyError(tid)
    return d


def _name(name: str, fallback: str) -> str:
    return (" ".join(name.split()) or fallback)[:MAX_NAME]


def _range(lo: object, hi: object) -> tuple[float, float]:
    try:
        a, b = float(lo), float(hi)  # type: ignore[arg-type]
    except (TypeError, ValueError) as e:
        raise Refused("The colour scale of a track needs two numbers.", "range") from e
    if not (np.isfinite(a) and np.isfinite(b)) or a >= b:
        raise Refused("The light end of the colour scale must be lower than its dark end.", "range")
    return a, b


def first_range(f: TrackFound) -> tuple[float, float] | None:
    """Returns the range of the colour scale of a new signal: its values at 2% and 98%, its limits
    when those two are one value. A signal with one value has a range of one from it."""
    if f["kind"] != "signal" or f["range"] is None or f["limits"] is None:
        return None
    lo, hi = f["range"]
    if lo >= hi:
        lo, hi = f["limits"]
    return (lo, hi) if lo < hi else (lo, lo + 1.0)


def add(job: Path, upload: Path, name: str, colour: int, region: Region, allow_private: bool) -> TrackRecord:
    """Adds the track of a checked upload to a job and returns its record. The window of the
    region of the job is kept in the job with the uploaded file.

    @raises Refused for a job with MAX_TRACKS tracks and for a track with no row in the region
    """
    have = records(job)
    if len(have) >= MAX_TRACKS:
        raise Refused(f"A job can have up to {MAX_TRACKS} tracks. Remove one first.", "tracks")
    w, f = uploads.window_for(upload, region, allow_private)
    shown, link, hosted = uploads.source(upload)
    if f["rows"] == 0:
        raise Refused(f"{shown} has no data in {region[0]}:{region[1]:,}-{region[2]:,}. Check the genome build of the file and the region.", "tracks")
    tid = secrets.token_urlsafe(9)
    d = job / DIR / tid
    d.mkdir(parents=True)
    w.save(d / WINDOW)
    file = uploads.source_file(upload)
    if file is not None:
        _link_or_copy(file, d / file.name)
    record: TrackRecord = {
        "id": tid,
        "name": _name(name, shown),
        "kind": f["kind"],
        "format": f["format"],
        "colour": int(colour) % COLOURS,
        "range": first_range(f),
        "limits": f["limits"],
        "states": f["states"],
        "source": shown,
        "created": time.time(),
    }
    if link:
        record["link"] = link
    if hosted:
        record["hosted"] = hosted
    write_whole(d / RECORD, json.dumps(record, indent=1))
    listed = store.read_json(job / store.UPLOADS).get("uploads", [])
    store.write_json(job / store.UPLOADS, {"uploads": sorted({*listed, upload.name})})
    return record


def change(job: Path, tid: str, name: str | None = None, colour: int | None = None, lo: object = None, hi: object = None) -> TrackRecord:
    """Writes a new name, colour or range into the record of a track and returns the record.

    @raises KeyError for a track the job does not have
    @raises Refused for a range that is none
    """
    d = _dir(job, tid)
    record: TrackRecord = json.loads((d / RECORD).read_text())
    if name is not None:
        record["name"] = _name(name, record["source"])
    if colour is not None:
        record["colour"] = int(colour) % COLOURS
    if (lo is not None or hi is not None) and record["kind"] == "signal":
        record["range"] = _range(lo, hi)
    write_whole(d / RECORD, json.dumps(record, indent=1))
    return record


def remove(job: Path, tid: str) -> None:
    """Removes a track from a job with its files.

    @raises KeyError for a track the job does not have
    """
    shutil.rmtree(_dir(job, tid))


def _beads(job: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """Returns the starts and the ends of the beads of a job, None for a job without structures."""
    files = store.structures(job)
    if not files or not files[0].is_file():
        return None
    _, start, end, _ = store.read_cif(files[0])
    return np.asarray(start, np.int64), np.asarray(end, np.int64)


def _values(job: Path, record: TrackRecord, lift: Lift | None, spans: tuple[np.ndarray, np.ndarray]) -> list[float | None]:
    """Returns the values of a track on the beads of a job, in the coordinates of its haplotype."""
    w = Window.load(job / DIR / record["id"] / WINDOW, record["kind"], record["format"], record["states"])
    return bins.on_spans(bins.lifted(w, lift) if lift else w, *spans)


def listing(job: Path, catalog: Catalog) -> list[Track]:
    """Returns the tracks of a job with their values on its beads. The values are kept once the
    job is done. A job without structures has its tracks without values."""
    spans = _beads(job)
    done = store.status(job).get("state") == "done"
    out: list[Track] = []
    lift: Lift | None = None
    read = False
    for r in records(job):
        kept = job / DIR / r["id"] / BEADS
        if kept.is_file():
            values = json.loads(kept.read_text())
        elif spans is None:
            values = []
        else:
            if not read:
                _, svs, _ = request_variants(JobRequest(**store.request(job)), catalog)
                lift, read = (Lift(svs) if svs else None), True
            values = _values(job, r, lift, spans)
            if done:
                write_whole(kept, json.dumps(values))
        out.append({**r, "values": values})
    return out


# The most stretches of a track a page takes as places.
MAX_INTERVALS = 500


def intervals(job: Path, tid: str, chrom: str) -> TrackIntervals:
    """Returns the stretches of an intervals or states track of a job, the first MAX_INTERVALS.

    @raises KeyError for a track the job does not have
    @raises Refused for a signal, which has no stretches
    """
    d = _dir(job, tid)
    record: TrackRecord = json.loads((d / RECORD).read_text())
    if record["kind"] == "signal":
        raise Refused(f"{record['name']} is a signal and has no intervals.", "track")
    w = Window.load(d / WINDOW, record["kind"], record["format"], record["states"])
    names = [s["name"] for s in record["states"]]
    rows = [{"start": int(s), "end": int(e), "name": names[int(v)] if names else ""} for s, e, v in zip(w.start[:MAX_INTERVALS], w.end[:MAX_INTERVALS], w.value[:MAX_INTERVALS], strict=True)]
    return {"chrom": chrom, "intervals": rows, "more": max(0, len(w.start) - MAX_INTERVALS)}  # type: ignore[typeddict-item]


def job_region(job: Path, catalog: Catalog) -> Region:
    """Returns the region of the request of a job, in reference coordinates."""
    region, _, _ = request_variants(JobRequest(**{**store.request(job), "sv_set": "", "upload_vcf": ""}), catalog)
    return region.chrom, region.start, region.end


def _link_or_copy(src: Path, dst: Path) -> None:
    """Gives a file a second name. Copies it where the two places are on two file systems."""
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def private_copy(private_dir: Path, job: Path) -> Path:
    """Makes a private job with the files of a shared job and returns its directory. The files
    are hard links, which take no room. The small records of the job are copied. The copy has
    the key of its source in origin.json and no kept answer of a page."""
    copy = private_dir / secrets.token_urlsafe(18)
    copy.mkdir(parents=True)
    for p in sorted(job.rglob("*")):
        rel = p.relative_to(job)
        if p.is_dir():
            (copy / rel).mkdir(parents=True, exist_ok=True)
        elif p.name.endswith(".tmp") or (p.parent == job and p.name.startswith("explore_")):
            continue
        elif p.parent == job and p.suffix == ".json":
            with contextlib.suppress(FileNotFoundError):
                shutil.copyfile(p, copy / rel)
        else:
            (copy / rel).parent.mkdir(parents=True, exist_ok=True)
            _link_or_copy(p, copy / rel)
    store.write_json(copy / ORIGIN, {"job": job.name, "copied": time.time()})
    return copy
