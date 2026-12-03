"""The export of the jobs of a visitor as one zip, sent while it is written."""

from __future__ import annotations

import io
import json
import re
import time
import zipfile
from collections.abc import Callable, Iterator
from pathlib import Path

from ..lists.shapes import ListedJob
from . import store

CHUNK = 1 << 20
MISSING = "removed or not found"
README = """3D-GNOME NG, the jobs of your list, exported on {day}.

jobs.json
    Your list. Each job has its name, its label, its link, the time it was added, its state,
    its request and the name of its folder in this archive.
<folder>/
    The files of one job: request.json, status.json, engine.log, the tables of the job and
    its structures under models/.
<folder>/uploads/
    The files that you uploaded for a private job, as the job read them.

A job that is no longer on the server is listed in jobs.json with the state "{missing}"
and has no folder.
"""


class _Sink(io.RawIOBase):
    """Takes the bytes of a zip in order and gives them out in pieces. It cannot seek."""

    def __init__(self) -> None:
        self.parts: list[bytes] = []

    def writable(self) -> bool:
        return True

    def write(self, data) -> int:  # noqa: ANN001
        self.parts.append(bytes(data))
        return len(data)

    def take(self) -> Iterator[bytes]:
        parts, self.parts = self.parts, []
        yield from parts


def folder(n: int, entry: ListedJob) -> str:
    """Returns the name of the folder of the nth job, its number and its name or label in plain characters."""
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", entry["name"] or entry["label"]).strip("._")[:60]
    return f"{n:02d}_{text}" if text else f"{n:02d}"


def export_zip(find: Callable[[str], Path | None], entries: list[ListedJob], link: Callable[[str], str]) -> Iterator[bytes]:
    """Yields a zip of the jobs of a list. It has the list as jobs.json, the public files of each
    job in a folder and the uploads of a private job under uploads/ of that folder.

    @param find returns the directory of the job of a url, None for a job the site does not have
    @param entries the entries of the list
    @param link returns the address of a job from its url
    """
    sink = _Sink()
    jobs: list[tuple[str, Path]] = []
    listed = []
    for n, entry in enumerate(entries, 1):
        job = find(entry["url"])
        row: dict[str, object] = {
            "name": entry["name"],
            "label": entry["label"],
            "link": link(entry["url"]),
            "added": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(float(entry["at"]) / 1000)),
            "state": MISSING,
        }
        if job is not None:
            name = folder(n, entry)
            row |= {"state": store.status(job)["state"], "request": store.public_request(store.request(job)), "folder": name}
            jobs.append((name, job))
        listed.append(row)
    with zipfile.ZipFile(sink, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("README.txt", README.format(day=time.strftime("%Y-%m-%d", time.gmtime()), missing=MISSING))
        z.writestr("jobs.json", json.dumps(listed, indent=2) + "\n")
        yield from sink.take()
        for name, job in jobs:
            members = [(p, str(p.relative_to(job))) for p in store.public_files(job)]
            members += [(p, f"uploads/{inside}") for p, inside in store.own_files(job)]
            for p, inside in members:
                stated = store.public_file(job, p.name) if p.parent == job and not inside.startswith("uploads/") else None
                if stated is not None:
                    z.writestr(f"{name}/{inside}", stated)
                    yield from sink.take()
                    continue
                try:
                    info = zipfile.ZipInfo.from_file(p, f"{name}/{inside}")
                    info.compress_type = zipfile.ZIP_DEFLATED
                    with p.open("rb") as src, z.open(info, "w") as dst:
                        while chunk := src.read(CHUNK):
                            dst.write(chunk)
                            yield from sink.take()
                except FileNotFoundError:
                    # The job was removed while the archive was written.
                    continue
                yield from sink.take()
    yield from sink.take()
