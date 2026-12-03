"""The shapes of a track, of what a check found in its file and of its record in a job."""

from __future__ import annotations

from typing import Literal

from typing_extensions import NotRequired, TypedDict

Kind = Literal["signal", "intervals", "states"]


class State(TypedDict):
    """A state of a track. `rgb` is the colour its file gives, as #RRGGBB, None without one."""

    name: str
    rgb: str | None


class TrackFound(TypedDict):
    """What the check of a track found in the region.

    `rows` are the rows inside the region. `limits` are the lowest and the highest value of a
    signal there and `range` the values at 2% and 98% of the covered bases. `preview` has one
    number or None per bin over the region: the mean of a signal, the covered share of intervals,
    the number of the state that covers most of the bin. `chroms` are the first chromosomes of
    the file, for a track with no row in the region.
    """

    kind: Kind
    format: str
    rows: int
    limits: tuple[float, float] | None
    range: tuple[float, float] | None
    states: list[State]
    preview: list[float | None]
    chroms: list[str]


class TrackRecord(TypedDict):
    """track.json of a track of a job."""

    id: str
    name: str
    kind: Kind
    format: str
    # The slot of the colour of the track in the palette of the page.
    colour: int
    range: tuple[float, float] | None
    limits: tuple[float, float] | None
    states: list[State]
    # The name of the uploaded file, the link the track was read from or the label of a track of the site.
    source: str
    link: NotRequired[str]
    # The id of a track of the site in the catalog, for a track that is one.
    hosted: NotRequired[str]
    created: float


class Track(TrackRecord):
    """A track as the page has it. `values` has one entry per bead of the job, as the preview of
    a check has one per bin. It is empty until the job has its structures."""

    values: list[float | None]


class TrackInterval(TypedDict):
    start: int
    end: int
    # The state of a stretch of a states track, empty for intervals.
    name: str


class TrackIntervals(TypedDict):
    """The stretches of an intervals or states track inside the region of its job, in reference
    coordinates and in order. `more` counts those past the most a page takes."""

    chrom: str
    intervals: list[TrackInterval]
    more: int


class TrackAdded(TypedDict):
    """The job that has a new track and the id of the track. The url is the one of a private
    copy when the track was sent to a shared job."""

    url: str
    id: str
