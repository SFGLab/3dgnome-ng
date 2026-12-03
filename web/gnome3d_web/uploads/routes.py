"""The routes of the uploads. They take a file, a link to a contact map and a link to a track and
give the loops of an upload in a region."""

from __future__ import annotations

import io
import shutil
from urllib.parse import urlparse

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse

from .. import remote
from ..density import hosted_density
from ..regions import RegionError, parse_region
from ..answers import REFUSALS, Refusal
from ..context import Here, Site
from ..tracks import uploads as track_uploads
from . import checks, store
from .shapes import LoopDrawn, UploadResult

# An upload over the cap is 413 and a link read past the limit of reads at once is 503.
router = APIRouter(responses={**REFUSALS, 413: {"model": Refusal}, 503: {"model": Refusal}})


def region_of(site: Site, cell: str, text: str) -> tuple[str, int, int] | None:
    """Returns the region an upload is checked against, None when the form has none yet."""
    if not text:
        return None
    r = parse_region(text, site.base_cell(cell).genes(), site.max_span())
    return (r.chrom, r.start, r.end)


@router.post("/api/uploads", response_model=UploadResult, status_code=201)
async def api_upload(site: Here, request: Request, kind: str = Form(...), file: UploadFile = File(...), cell: str = Form(""), region: str = Form(""), factor: str = Form("")) -> JSONResponse:  # noqa: B008
    s = site.settings
    cap = s.upload_max_mb << 20
    if int(request.headers.get("content-length", "0")) > cap + (1 << 16):
        return JSONResponse({"error": f"{file.filename} is larger than {s.upload_max_mb} MB, the largest upload that this server accepts"}, 413)
    if kind not in checks.KINDS:
        return JSONResponse({"error": f"{kind!r} is not one of {', '.join(checks.KINDS)}", "field": "kind"}, 400)
    try:
        reg = region_of(site, cell, region)
    except RegionError as e:
        return JSONResponse({"error": str(e), "field": "region"}, 400)
    try:
        d = store.store(file.file, file.filename or kind, kind, s.uploads_dir, cap, {"factor": factor} if factor else None)
    except store.UploadTooLarge as e:
        return JSONResponse({"error": str(e)}, 413)
    if kind == "track":
        if reg is None:
            shutil.rmtree(d)
            return JSONResponse({"error": "Enter the region first.", "fix": "The server reads only the part of the track that is inside the region.", "field": "region"}, 400)
        c = track_uploads.check(d, reg, s.link_allow_private)
    else:
        c = checks.check(kind, store.data_file(d), reg)
    store.record_check(d, c)
    return JSONResponse(store.result(d, c), 201)


@router.post("/api/uploads/link", response_model=UploadResult, status_code=201)
def api_upload_link(site: Here, url: str = Form(...), cell: str = Form(""), region: str = Form(""), kind: str = Form("contacts")) -> JSONResponse:
    """Reads the region from a linked file and stores it as an upload. The kind is contacts for a
    contact map and track for a bigWig."""
    if kind not in ("contacts", "track"):
        return JSONResponse({"error": f"A {kind} file cannot be given as a link. A link can be a contact map or a track.", "field": "kind"}, 400)
    if not site.link_slots.acquire(blocking=False):
        fix = "Or upload the file." if kind == "track" else "Or choose Local .hic file or BEDPE of the region."
        return JSONResponse({"error": "The server is reading other links. Try again in a minute.", "fix": fix, "field": "url"}, 503)
    try:
        return read_track_link(site, url, cell, region) if kind == "track" else read_link(site, url, cell, region)
    finally:
        site.link_slots.release()


def read_track_link(site: Site, url: str, cell: str, region: str) -> JSONResponse:
    """Reads the region from a linked bigWig and stores its window as the upload of a track."""
    s = site.settings
    try:
        reg = region_of(site, cell, region)
    except RegionError as e:
        return JSONResponse({"error": str(e), "field": "region"}, 400)
    if reg is None:
        return JSONResponse({"error": "Enter the region first.", "fix": "The server reads only the region from the file.", "field": "region"}, 400)
    try:
        size, final = remote.probe_track(url, s.link_allow_private)
        w = remote.track_window(final, *reg, s.link_allow_private)
    except remote.RemoteError as e:
        return JSONResponse({"error": str(e), "fix": e.fix, "field": "url"}, 400)
    stem = urlparse(url).path.rsplit("/", 1)[-1]
    extra = {"link": final, "link_name": stem, "link_size": str(size)}
    d = store.store(io.BytesIO(b""), f"{stem}.link", "track", s.uploads_dir, s.upload_max_mb << 20, extra)
    f = track_uploads.keep(d, w, reg)
    c = checks.Check(False, error=track_uploads.empty(f, reg), track=f) if f["rows"] == 0 else checks.Check(True, track_uploads.summary(f), track=f)
    store.record_check(d, c)
    return JSONResponse(store.result(d, c), 201)


def read_link(site: Site, url: str, cell: str, region: str) -> JSONResponse:
    """Reads the region from a linked contact map and stores its contacts as an upload."""
    s = site.settings
    try:
        reg = region_of(site, cell, region)
    except RegionError as e:
        return JSONResponse({"error": str(e), "field": "region"}, 400)
    if reg is None:
        return JSONResponse({"error": "Enter the region first.", "fix": "The server reads only the bins of the region from the file.", "field": "region"}, 400)
    base = site.base_cell(cell)
    try:
        per_mb = hosted_density(base.path("singletons"), reg[0])
        text, size, summary = remote.link_window(url, *reg, per_mb, base.name, s.link_allow_private)
    except remote.RemoteError as e:
        return JSONResponse({"error": str(e), "fix": e.fix, "field": "url"}, 400)
    stem = urlparse(url).path.rsplit("/", 1)[-1]
    extra = {"link": url, "link_name": stem, "link_size": str(size)}
    d = store.store(io.BytesIO(text), f"{stem}.{reg[0]}_{reg[1]}_{reg[2]}.bedpe", "contacts", s.uploads_dir, s.upload_max_mb << 20, extra)
    c = checks.Check(True, summary)
    store.record_check(d, c)
    return JSONResponse(store.result(d, c), 201)


@router.post("/api/uploads/hosted", response_model=UploadResult, status_code=201)
def api_upload_hosted(site: Here, cell: str = Form(...), track: str = Form(...), region: str = Form("")) -> JSONResponse:
    """Reads the region from a track the site holds for a cell type and stores its window as the
    upload of a track. A job takes it as it takes an uploaded track."""
    s = site.settings
    try:
        reg = region_of(site, cell, region)
    except RegionError as e:
        return JSONResponse({"error": str(e), "field": "region"}, 400)
    if reg is None:
        return JSONResponse({"error": "Enter the region first.", "fix": "The server reads only the part of the track that is inside the region.", "field": "region"}, 400)
    listed = site.catalog.cell_types.get(cell)
    held = listed.tracks.get(track) if listed else None
    if held is None:
        return JSONResponse({"error": f"The site has no track {track!r} for {cell}.", "field": "track"}, 404)
    extra = {"hosted": str(held.path), "hosted_id": held.id, "link_name": held.label, "link_size": str(held.path.stat().st_size)}
    d = store.store(io.BytesIO(b""), f"{held.id}.hosted", "track", s.uploads_dir, s.upload_max_mb << 20, extra)
    c = track_uploads.check(d, reg, s.link_allow_private)
    store.record_check(d, c)
    return JSONResponse(store.result(d, c), 201)


@router.get("/api/uploads/{uid}/preview", response_model=list[LoopDrawn])
def api_upload_preview(site: Here, uid: str, region: str, cell: str = "") -> JSONResponse:
    d = store.find(site.settings.uploads_dir, uid)
    if d is None:
        raise HTTPException(404)
    try:
        reg = region_of(site, cell, region)
    except RegionError as e:
        return JSONResponse({"error": str(e)}, 400)
    return JSONResponse(store.preview(d, reg) if reg else [])
