"""The reading of a track file into its window, the part of the track inside a region."""

from __future__ import annotations

import gzip
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .shapes import Kind, State

# A BED file with more names in its fourth column holds intervals, not states. The chromatin state
# models in use have 15, 18 or 25 states.
MAX_STATES = 30
# The lines read to find the columns of a text file.
SNIFF = 2000
CHUNK = 500_000
BIGWIG = (".bw", ".bigwig")
_RGB = re.compile(r"(\d{1,3}),(\d{1,3}),(\d{1,3})")


class TrackError(ValueError):
    """A file that is no track, with the line, what was found there and the fix."""

    def __init__(self, found: str, fix: str, line: int = 0) -> None:
        super().__init__(found)
        self.found, self.fix, self.line = found, fix, line


@dataclass
class Window:
    """The part of a track inside a region, in reference coordinates and in order of start. A
    signal has a value per stretch and states have the number of a state per stretch."""

    kind: Kind
    format: str
    start: np.ndarray
    end: np.ndarray
    value: np.ndarray
    states: list[State] = field(default_factory=list)
    # The first chromosomes of the file, for the words about a track with no row in the region.
    chroms: list[str] = field(default_factory=list)

    def save(self, path: Path) -> None:
        np.savez_compressed(path, start=self.start, end=self.end, value=self.value)

    @classmethod
    def load(cls, path: Path, kind: Kind, fmt: str, states: list[State]) -> Window:
        with np.load(path) as z:
            return cls(kind, fmt, z["start"], z["end"], z["value"], states)


def is_bigwig(name: str) -> bool:
    return name.lower().endswith(BIGWIG)


def same_chrom(a: str, b: str) -> bool:
    return a.removeprefix("chr") == b.removeprefix("chr")


def _open(path: Path):  # noqa: ANN202
    with path.open("rb") as f:
        packed = f.read(2) == b"\x1f\x8b"
    return gzip.open(path, "rt", encoding="utf-8", errors="replace", newline=None) if packed else path.open(encoding="utf-8", errors="replace", newline=None)


def _number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def _sniff(path: Path) -> tuple[int, int, str]:
    """Returns the lines before the first row, the columns of the rows and the format, which is
    bedgraph, bedmethyl or bed.

    @raises TrackError for a file without rows or with a row that is not chr start end
    """
    skip, rows = 0, []
    with _open(path) as f:
        for i, line in enumerate(f, start=1):
            s = line.strip()
            if not s or s.startswith(("#", "track", "browser")):
                if not rows:
                    skip = i
                continue
            cols = s.split()
            if len(cols) < 3 or not cols[1].isdigit() or not cols[2].isdigit():
                raise TrackError(f"Line {i} does not start with a chromosome, a start and an end.", "Use a BED or bedGraph file with a chromosome, a start and an end on every line, or a bigWig.", i)
            rows.append(cols)
            if len(rows) >= SNIFF:
                break
    if not rows:
        raise TrackError("The file has no rows.", "Use a BED or bedGraph file with one interval per line, or a bigWig.")
    width = min(len(r) for r in rows)
    if width >= 4 and all(_number(r[3]) for r in rows):
        return skip, width, "bedgraph"
    if width >= 11 and all(_number(r[9]) and _number(r[10]) for r in rows):
        return skip, width, "bedmethyl"
    return skip, width, "bed"


def _chunks(path: Path, skip: int, cols: list[int], names: list[str], numeric: bool):  # noqa: ANN202
    """Yields the columns of a text file in tables of CHUNK rows. `numeric` reads the fourth of
    them as a number."""
    kinds: dict[str, object] = {"chrom": "category", "start": np.int64, "end": np.int64}
    if len(names) > 3:
        kinds[names[3]] = np.float64 if numeric else str
    if len(names) > 4:
        kinds[names[4]] = str
    return pd.read_csv(_open(path), sep=r"\s+", header=None, skiprows=skip, comment="#", usecols=cols, names=names, dtype=kinds, chunksize=CHUNK, engine="c", na_filter=False)  # pyright: ignore[reportCallIssue, reportArgumentType]


def _bad_line(path: Path, column: int, want: str) -> TrackError:
    """Returns the error of the first row whose column is not a number."""
    with _open(path) as f:
        for i, line in enumerate(f, start=1):
            s = line.strip()
            if not s or s.startswith(("#", "track", "browser")):
                continue
            cols = s.split()
            if len(cols) <= column or not _number(cols[column]) or (column < 3 and not cols[column].isdigit()):
                found = cols[column] if len(cols) > column else "nothing"
                return TrackError(f"Line {i} has {found!r} in column {column + 1}.", f"This column needs {want} on every line.", i)
    return TrackError("The file could not be read as a table.", "Use a BED or bedGraph file with tab separated columns, or a bigWig.")


def _spans(t: pd.DataFrame, chrom: str, start: int, end: int) -> pd.DataFrame:
    """Returns the rows of a table on a chromosome that overlap a region, each as a stretch of at
    least one base. A row whose end is its start is the base of a one based position."""
    here = [c for c in t["chrom"].cat.categories if same_chrom(str(c), chrom)]
    t = t.loc[t["chrom"].isin(here)]
    if t.empty:
        return t
    s, e = t["start"].to_numpy(), t["end"].to_numpy()
    point = e <= s
    t = t.assign(start=np.where(point, np.maximum(s - 1, 0), s), end=np.where(point, np.maximum(s, 1), e))
    return t.loc[(t["end"] > start) & (t["start"] < end)]


def read_text(path: Path, chrom: str, start: int, end: int) -> Window:
    """Reads a BED, bedGraph, Bismark coverage or bedMethyl file into its window.

    @raises TrackError for a file that is none of them
    """
    skip, width, fmt = _sniff(path)
    signal = fmt != "bed"
    value_col = 3 if fmt == "bedgraph" else 10
    named = fmt == "bed" and width >= 4
    cols = [0, 1, 2] + ([value_col] if signal else [3] if named else []) + ([8] if named and width >= 9 else [])
    names = ["chrom", "start", "end"] + (["value"] if signal else ["name"] if named else []) + (["rgb"] if named and width >= 9 else [])
    kept, chroms = [], []
    covered: dict[str, int] = {}
    colours: dict[str, str | None] = {}
    try:
        for t in _chunks(path, skip, cols, names, signal):
            for c in t["chrom"].cat.categories:
                if c not in chroms:
                    chroms.append(str(c))
            # A file with many names holds intervals and its names are not counted further.
            if named and len(covered) <= MAX_STATES:
                length = (t["end"] - t["start"]).clip(lower=1)
                for name, total in length.groupby(t["name"], sort=False).sum().items():
                    covered[str(name)] = covered.get(str(name), 0) + int(total)
                if "rgb" in t:
                    for name, rgb in t.drop_duplicates("name")[["name", "rgb"]].itertuples(index=False):
                        colours.setdefault(str(name), _hex(str(rgb)))
            kept.append(_spans(t, chrom, start, end))
    except (ValueError, pd.errors.ParserError) as e:
        for column, want in ((1, "the start in base pairs"), (2, "the end in base pairs"), (value_col, "a number")) if signal else ((1, "the start in base pairs"), (2, "the end in base pairs")):
            bad = _bad_line(path, column, want)
            if bad.line:
                raise bad from e
        raise TrackError("The file could not be read as a table.", "Use a BED or bedGraph file with tab separated columns, or a bigWig.") from e
    rows = pd.concat(kept, ignore_index=True).sort_values("start", kind="stable") if kept else pd.DataFrame(columns=names)
    s = np.maximum(rows["start"].to_numpy(np.int64), start)
    e = np.minimum(rows["end"].to_numpy(np.int64), end)
    if signal:
        return Window("signal", fmt, s, e, rows["value"].to_numpy(np.float32), chroms=chroms[:6])
    if named and len(covered) <= MAX_STATES:
        order = sorted(covered, key=lambda name: (-covered[name], name))
        number = {name: k for k, name in enumerate(order)}
        states: list[State] = [{"name": name, "rgb": colours.get(name)} for name in order]
        return Window("states", fmt, s, e, np.array([number[str(name)] for name in rows["name"]], np.int16), states, chroms[:6])
    return Window("intervals", fmt, s, e, np.ones(len(rows), np.float32), chroms=chroms[:6])


def _hex(rgb: str) -> str | None:
    """Returns the colour of the ninth column of a BED line as #RRGGBB, None for a column that is
    no colour or is black, the colour of a file that sets none."""
    m = _RGB.fullmatch(rgb.strip())
    if not m:
        return None
    r, g, b = (int(x) for x in m.groups())
    if max(r, g, b) > 255 or (r, g, b) == (0, 0, 0):
        return None
    return f"#{r:02X}{g:02X}{b:02X}"


def read_bigwig(source: str, chrom: str, start: int, end: int) -> Window:
    """Reads the window of a bigWig file from a path or an address.

    @raises TrackError for a file that is no bigWig
    """
    import pyBigWig  # noqa: PLC0415

    # A build of pyBigWig without libcurl takes an address for the path of a file.
    if source.startswith(("http://", "https://")) and not pyBigWig.remote:
        raise TrackError("This server cannot read a bigWig from a link.", "Upload the file.")
    try:
        bw = pyBigWig.open(source)
    except RuntimeError as e:
        raise TrackError("The file could not be opened as a bigWig.", "Use a bigWig, or a BED or bedGraph file.") from e
    if bw is None or not bw.isBigWig():
        raise TrackError("The file is not a bigWig.", "A bigBed file is not supported. Use a bigWig, or a BED or bedGraph file.")
    try:
        sizes: dict[str, int] = bw.chroms()
        name = next((c for c in sizes if same_chrom(c, chrom)), None)
        chroms = list(sizes)[:6]
        if name is None:
            return Window("signal", "bigwig", np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.float32), chroms=chroms)
        hi = min(end, sizes[name])
        found = bw.intervals(name, start, hi) if hi > start else None
    finally:
        bw.close()
    rows = np.array(found or [], dtype=np.float64).reshape(-1, 3)
    s = np.maximum(rows[:, 0].astype(np.int64), start)
    e = np.minimum(rows[:, 1].astype(np.int64), end)
    return Window("signal", "bigwig", s, e, rows[:, 2].astype(np.float32), chroms=chroms)


def read_file(path: Path, chrom: str, start: int, end: int) -> Window:
    """Reads the window of a track file by its name, a bigWig or a text file."""
    return read_bigwig(str(path), chrom, start, end) if is_bigwig(path.name) else read_text(path, chrom, start, end)
