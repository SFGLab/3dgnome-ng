"""The routes of the tracks of a job, for a shared and for a private job."""

from __future__ import annotations

from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.responses import JSONResponse, Response

from ..answers import REFUSALS, job_of, packed_json
from ..context import Here
from ..errors import Refused
from ..jobs import store as job_store
from ..remote import RemoteError
from ..uploads import store as upload_store
from . import store
from .read import TrackError
from .shapes import Track, TrackAdded, TrackIntervals, TrackRecord


def job_routes(kind: str) -> APIRouter:
    """Returns the routes of the tracks of one job. `kind` is the address of the job, jobs or p. A
    shared job gives its tracks, which are none. It takes a track into a private copy of itself.
    A private job also changes and removes its tracks."""
    routes = APIRouter(prefix=f"/api/{kind}/{{key}}/tracks", responses=REFUSALS)

    @routes.get("", name=f"{kind}_tracks", response_model=list[Track])
    def tracks(site: Here, request: Request, key: str) -> Response:
        return packed_json(request, store.listing(job_of(site, kind, key), site.catalog))

    @routes.post("", name=f"{kind}_track_add", response_model=TrackAdded, status_code=201)
    def add(site: Here, key: str, upload: str = Form(...), name: str = Form(""), colour: int = Form(0)) -> JSONResponse:
        """Adds the track of a checked upload to a finished job. A shared job is copied to a
        private job first and the answer has the url of the copy."""
        job = job_of(site, kind, key)
        if job_store.status(job).get("state") != "done":
            raise Refused("A track can be added only to a finished job. This job has no structures yet.", "tracks")
        s = site.settings
        d = upload_store.usable(s.uploads_dir, upload, "track", "upload")
        if kind == "p" and len(store.records(job)) >= store.MAX_TRACKS:
            raise Refused(f"A job can have up to {store.MAX_TRACKS} tracks. Remove one first.", "tracks")
        target = store.private_copy(s.private_dir, job) if kind == "jobs" else job
        try:
            record = store.add(target, d, name, colour, store.job_region(target, site.catalog), s.link_allow_private)
        except (Refused, TrackError, RemoteError) as e:
            if target != job:
                job_store.delete_private(target)
            raise Refused(str(e), "tracks") from e
        return JSONResponse({"url": f"/p/{target.name}", "id": record["id"]}, 201)

    if kind != "p":
        return routes

    @routes.get("/{tid}/intervals", name="p_track_intervals", response_model=TrackIntervals)
    def intervals(site: Here, key: str, tid: str) -> JSONResponse:
        """Returns the stretches of an intervals or states track, for a list of places."""
        job = job_of(site, kind, key)
        try:
            return JSONResponse(store.intervals(job, tid, store.job_region(job, site.catalog)[0]))
        except KeyError:
            raise HTTPException(404) from None

    @routes.patch("/{tid}", name="p_track_change", response_model=TrackRecord)
    def change(site: Here, key: str, tid: str, name: str | None = Form(None), colour: int | None = Form(None), lo: float | None = Form(None), hi: float | None = Form(None)) -> JSONResponse:
        """Gives a track a new name, colour or range of its colour scale."""
        job = job_of(site, kind, key)
        try:
            return JSONResponse(store.change(job, tid, name, colour, lo, hi))
        except KeyError:
            raise HTTPException(404) from None

    @routes.delete("/{tid}", name="p_track_remove", status_code=204, response_class=Response)
    def remove(site: Here, key: str, tid: str) -> Response:
        try:
            store.remove(job_of(site, kind, key), tid)
        except KeyError:
            raise HTTPException(404) from None
        return Response(status_code=204)

    return routes
