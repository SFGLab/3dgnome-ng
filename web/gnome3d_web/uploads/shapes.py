"""The shapes of the record of an upload and of the answer the dialog gets about it."""

from __future__ import annotations

from typing import Literal

from typing_extensions import NotRequired, TypedDict

from ..tracks.shapes import TrackFound

Kind = Literal["loops", "anchors", "contacts", "enhancers", "vcf", "expression", "track"]


class Meta(TypedDict):
    """meta.json of an upload. A check adds `ok`. A contact map read by a link has the link, the
    name and the size of the remote file. Loops have their factor. A track of the site has the
    place of its file in place of an uploaded one."""

    id: str
    kind: Kind
    name: str
    size: int
    created: float
    ok: NotRequired[bool]
    factor: NotRequired[str]
    link: NotRequired[str]
    link_name: NotRequired[str]
    link_size: NotRequired[str]
    # A track of the site: the place of its file and its id in the catalog.
    hosted: NotRequired[str]
    hosted_id: NotRequired[str]


class ProblemFound(TypedDict):
    line: int
    found: str
    fix: str


class UploadResult(TypedDict):
    id: str
    kind: Kind
    name: str
    size: int
    ok: bool
    summary: str
    error: ProblemFound | None
    # The samples of an expression table and whether its values are whole numbers.
    samples: list[str]
    counts: bool
    # What the check of a track found in the region, None for the other kinds.
    track: TrackFound | None


# A loop of an upload inside a region, as its two anchor middles and its count.
LoopDrawn = tuple[int, int, int]
