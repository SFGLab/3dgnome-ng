"""Custom tracks: the reading of their files, their values on beads, their place in a job and their routes."""

from __future__ import annotations

import gzip
import io
import json
import os
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from fixture import make_data
from test_remote import serve

REGION = ("chr1", 0, 3_000_000)
FORM = {"cell_type": "GMX", "region": "chr1:0-3000000", "factors": "CTCF", "n_models": "2"}
WHERE = {"cell": "GMX", "region": "chr1:0-3000000"}
# A signal that is the number of its megabase: 0 below 1 Mb, 1 below 2 Mb and 2 below 3 Mb.
BEDGRAPH = "track type=bedGraph\nchr1\t0\t1000000\t0\nchr1\t1000000\t2000000\t1\nchr1\t2000000\t3000000\t2\nchr2\t0\t500\t9\n"
STATES = "chr1\t0\t1500000\tQuiet\t0\t.\t0\t0\t0,0,0\nchr1\t1500000\t2000000\tActive\t0\t.\t0\t0\t255,0,0\nchr1\t2500000\t3000000\tActive\t0\t.\t0\t0\t255,0,0\n"


def window(rows: list[tuple[int, int, float]], kind: str = "signal") -> Any:
    from gnome3d_web.tracks.read import Window

    a = np.array(rows, dtype=np.float64).reshape(-1, 3)
    return Window(kind, "bedgraph", a[:, 0].astype(np.int64), a[:, 1].astype(np.int64), a[:, 2].astype(np.float32))  # type: ignore[arg-type]


def test_a_text_file_with_a_number_in_its_fourth_column_is_a_signal(tmp_path: Path) -> None:
    from gnome3d_web.tracks.read import read_text

    (tmp_path / "m.bedGraph").write_text(BEDGRAPH)
    w = read_text(tmp_path / "m.bedGraph", "chr1", 500_000, 2_500_000)
    assert (w.kind, w.format) == ("signal", "bedgraph"), "a bedGraph file is a signal"
    assert w.start.tolist() == [500_000, 1_000_000, 2_000_000] and w.end.tolist() == [1_000_000, 2_000_000, 2_500_000], "the rows are cut at the ends of the region: " + str((w.start, w.end))
    assert w.value.tolist() == [0.0, 1.0, 2.0] and w.chroms == ["chr1", "chr2"], "the values are the fourth column and the file states its chromosomes"
    with gzip.open(tmp_path / "b.cov.gz", "wt") as f:
        f.write("1\t101\t101\t75.0\t3\t1\n1\t205\t205\t0\t0\t4\n")
    w = read_text(tmp_path / "b.cov.gz", "chr1", 0, 1000)
    assert w.kind == "signal" and w.start.tolist() == [100, 204] and w.end.tolist() == [101, 205], "a row of a Bismark coverage file is the base of its one based position, on a chromosome without the prefix"
    (tmp_path / "bm.bed").write_text("chr1\t100\t101\tm\t10\t+\t100\t101\t255,0,0\t10\t80.0\nchr1\t300\t301\tm\t4\t-\t300\t301\t255,0,0\t4\t25\n")
    w = read_text(tmp_path / "bm.bed", "chr1", 0, 1000)
    assert (w.kind, w.format, w.value.tolist()) == ("signal", "bedmethyl", [80.0, 25.0]), "bedMethyl is a signal of its eleventh column"


def test_a_bed_file_holds_states_for_a_few_names_and_intervals_otherwise(tmp_path: Path) -> None:
    from gnome3d_web.tracks.read import MAX_STATES, read_text

    (tmp_path / "s.bed").write_text(STATES)
    w = read_text(tmp_path / "s.bed", *REGION)
    assert w.kind == "states" and w.states == [{"name": "Quiet", "rgb": None}, {"name": "Active", "rgb": "#FF0000"}], "the states are in the order of the bases they cover, black is no colour of a file: " + str(w.states)
    assert w.value.tolist() == [0, 1, 1], "a stretch has the number of its state"
    (tmp_path / "p.bed").write_text("".join(f"chr1\t{i * 1000}\t{i * 1000 + 500}\tpeak{i}\n" for i in range(MAX_STATES + 1)))
    w = read_text(tmp_path / "p.bed", *REGION)
    assert w.kind == "intervals" and len(w.start) == MAX_STATES + 1 and w.states == [], "a file with more names than states holds intervals"
    (tmp_path / "three.bed").write_text("chr1\t10\t20\nchr1\t30\t40\n")
    assert read_text(tmp_path / "three.bed", *REGION).kind == "intervals", "a file with three columns holds intervals"


@pytest.mark.parametrize(
    ("text", "line", "found"),
    [
        ("chr1\tx\t5\n", 1, "Line 1 does not start with a chromosome, a start and an end."),
        ("# only a comment\n", 0, "The file has no rows."),
        ("chr1\t1\t5\t0.5\n" * 2500 + "chr1\t5\t9\tabc\n", 2501, "Line 2501 has 'abc' in column 4."),
    ],
)
def test_a_file_that_is_no_track_is_refused_with_its_line(tmp_path: Path, text: str, line: int, found: str) -> None:
    from gnome3d_web.tracks.read import TrackError, read_text

    (tmp_path / "bad.bed").write_text(text)
    with pytest.raises(TrackError) as e:
        read_text(tmp_path / "bad.bed", *REGION)
    assert (e.value.line, e.value.found) == (line, found) and e.value.fix, "the refusal has the line, what was found and the fix: " + str((e.value.line, e.value.found, e.value.fix))


def test_a_bigwig_is_read_from_its_window(tmp_path: Path) -> None:
    from gnome3d_web.tracks.read import TrackError, read_bigwig, read_file

    path = bigwig(tmp_path / "m.bw")
    w = read_file(path, "chr1", 1_500_000, 2_500_000)
    assert (w.kind, w.format) == ("signal", "bigwig") and w.start[0] == 1_500_000 and w.end[-1] == 2_500_000, "the window of a bigWig is cut at the region"
    assert w.value.tolist() == [1.0, 2.0] and w.chroms == ["chr1", "chr2"], "the values are those of the file: " + str(w.value)
    assert len(read_bigwig(str(path), "chr9", 0, 100).start) == 0, "a chromosome the file lacks has no row"
    (tmp_path / "not.bw").write_text("chr1\t0\t5\t1\n")
    with pytest.raises(TrackError):
        read_bigwig(str(tmp_path / "not.bw"), "chr1", 0, 100)


def test_a_build_without_libcurl_refuses_a_link(monkeypatch: pytest.MonkeyPatch) -> None:
    import pyBigWig

    from gnome3d_web.tracks.read import TrackError, read_bigwig

    monkeypatch.setattr(pyBigWig, "remote", 0)
    with pytest.raises(TrackError) as e:
        read_bigwig("http://127.0.0.1:9/signal.bigWig", "chr1", 0, 100)
    assert e.value.found == "This server cannot read a bigWig from a link." and e.value.fix == "Upload the file.", "the refusal states the case and the fix: " + str(e.value)


def bigwig(path: Path) -> Path:
    """Writes a bigWig with the signal of BEDGRAPH on chr1."""
    import pyBigWig

    bw = pyBigWig.open(str(path), "w")
    bw.addHeader([("chr1", 3_000_000), ("chr2", 1_000_000)])
    bw.addEntries(["chr1", "chr1", "chr1"], [0, 1_000_000, 2_000_000], ends=[1_000_000, 2_000_000, 3_000_000], values=[0.0, 1.0, 2.0])
    bw.close()
    return path


def test_a_signal_on_a_span_is_the_mean_over_its_covered_bases() -> None:
    from gnome3d_web.tracks import bins

    w = window([(0, 1000, 0.2), (1000, 2000, 0.8), (2500, 3000, 1.0)])
    got = bins.on_spans(w, np.array([0, 500, 2000, 2000, 2400]), np.array([1000, 1500, 2500, 3000, 2600]))
    assert got == [0.2, 0.5, None, 1.0, 1.0], "a span has the mean over the bases the track covers and None without one: " + str(got)
    assert bins.preview(w, 0, 3000, 6) == [0.2, 0.2, 0.8, 0.8, None, 1.0], "the preview has the values on equal bins"
    assert bins.spread(w) == ((0.2, 1.0), (0.2, 1.0)), "the spread has the limits and the values at 2% and 98% of the covered bases"
    wide = window([(0, 9800, 1.0), (9800, 9900, 50.0), (9900, 10000, 0.0)])
    assert bins.spread(wide) == ((0.0, 50.0), (1.0, 1.0)), "a value on a hundredth of the bases is outside the range of the scale"
    assert bins.spread(window([])) is None and bins.on_spans(window([]), np.array([0]), np.array([10])) == [None], "a signal without a row has no spread and no value"


def test_intervals_and_states_on_a_span() -> None:
    from gnome3d_web.tracks import bins

    w = window([(0, 250, 1), (500, 600, 1)], "intervals")
    assert bins.on_spans(w, np.array([0, 1000]), np.array([1000, 2000])) == [0.35, 0.0], "intervals have the share of the span they cover"
    w = window([(0, 1000, 1), (1000, 3000, 0), (3000, 3200, 1)], "states")
    w.states = [{"name": "Quiet", "rgb": None}, {"name": "Active", "rgb": None}]
    assert bins.on_spans(w, np.array([0, 900, 3500]), np.array([1000, 1300, 4000])) == [1.0, 0.0, None], "states have the state that covers most of the span"


@pytest.mark.parametrize("svs", [[("DEL", 1500, 2500)], [("INV", 1500, 2500)], [("DUP", 1500, 2500)], [("DEL", 500, 800), ("DUP", 2000, 3000)], [("DEL", 1001, 2000)], []])
def test_a_track_in_haplotype_coordinates_is_the_lift_of_every_base(svs: list[tuple[str, int, int]]) -> None:
    from personal3d.lift import Lift
    from personal3d.variants import SV

    from gnome3d_web.tracks import bins

    w = window([(0, 1000, 1), (1000, 2000, 2), (2000, 3000, 3), (3000, 4000, 4)])
    lift = Lift([SV("chr1", a, b, kind) for kind, a, b in svs])
    moved = bins.lifted(w, lift)
    reference = np.repeat(w.value, 1000)
    want: dict[int, float] = {}
    for p in range(4000):
        h = lift(p)
        if h is not None:
            want[h] = float(reference[p])
    for p, h in enumerate(lift.copies(np.arange(4000))):
        if h >= 0:
            want[int(h)] = float(reference[p])
    got: dict[int, float] = {}
    for s, e, v in zip(moved.start, moved.end, moved.value, strict=True):
        for p in range(int(s), int(e)):
            assert p not in got, f"two stretches hold the base {p}"
            got[p] = float(v)
    assert got == want, "each base of the haplotype has the value of the reference base it comes from"


@pytest.fixture(scope="module")
def site(tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    root = Path(str(tmp_path_factory.mktemp("work")))
    data = make_data(root / "data")
    os.environ.update(
        DATA_DIR=str(data), RESULTS_DIR=str(root / "results"), QUEUE="inline", FRONTEND_DIST=str(root / "missing"), LINK_ALLOW_PRIVATE="1", BASE_PATH="",
        ENGINE_CMD=f"{sys.executable} {Path(__file__).resolve().parent / 'fake_engine.py'}",
    )  # fmt: skip
    from fastapi.testclient import TestClient

    from gnome3d_web.app import create_app

    c = TestClient(create_app())

    def upload(text: str | bytes, name: str = "m.bedGraph", where: dict[str, str] = WHERE) -> dict[str, Any]:
        return c.post("/api/uploads", data={"kind": "track", **where}, files={"file": (name, text.encode() if isinstance(text, str) else text)}).json()

    return SimpleNamespace(c=c, root=root, data=data, results=root / "results", upload=upload)


def beads(job: Path) -> tuple[np.ndarray, np.ndarray]:
    from gnome3d_web.jobs import store

    _, start, end, _ = store.read_cif(store.structures(job)[0])
    return np.asarray(start), np.asarray(end)


def test_the_check_of_a_track_states_what_it_found_in_the_region(site: SimpleNamespace) -> None:
    up = site.upload(BEDGRAPH)
    found = up["track"]
    assert up["ok"] and up["kind"] == "track" and up["summary"] == "A signal from a bedGraph file. 3 rows are in the region, with values from 0 to 2.", "the check says what the file holds: " + str(up["summary"])
    assert (found["kind"], found["format"], found["rows"], found["limits"]) == ("signal", "bedgraph", 3, [0.0, 2.0]) and len(found["preview"]) == 240, "the answer has the kind, the rows, the limits and a preview: " + str({k: v for k, v in found.items() if k != "preview"})
    assert found["preview"][0] == 0.0 and found["preview"][120] == 1.0 and found["preview"][-1] == 2.0, "the preview follows the signal over the region"
    up = site.upload(STATES, "s.bed")
    assert up["ok"] and up["summary"] == "2 states from a BED file. 3 intervals are in the region." and [s["name"] for s in up["track"]["states"]] == ["Quiet", "Active"], "states are counted: " + up["summary"]
    assert up["track"]["preview"][0] == 0.0 and up["track"]["preview"][-1] == 1.0 and up["track"]["preview"][170] is None, "the preview of states has the number of a state and None where no state is"
    up = site.upload("chr7\t0\t100\t1\nchr8\t0\t100\t2\n", "elsewhere.bedGraph")
    assert not up["ok"] and up["error"]["found"] == "The file has no data in chr1:0-3,000,000." and "chr7, chr8" in up["error"]["fix"], "a track with no row in the region fails with the chromosomes of its file: " + str(up["error"])
    up = site.upload("chr1\tx\t5\n", "bad.bed")
    assert not up["ok"] and up["error"]["line"] == 1 and up["track"] is None, "a file that is no track fails with its line: " + str(up["error"])
    r = site.c.post("/api/uploads", data={"kind": "track", "cell": "GMX"}, files={"file": ("m.bedGraph", BEDGRAPH.encode())})
    assert r.status_code == 400 and r.json()["field"] == "region" and not any(p.is_dir() and not (p / "meta.json").is_file() for p in (site.results / "uploads").iterdir()), "a track without a region is refused and leaves no upload: " + r.text


def test_a_job_of_a_request_with_tracks_is_private_and_has_their_values_on_its_beads(site: SimpleNamespace) -> None:
    c = site.c
    signal, states = site.upload(BEDGRAPH)["id"], site.upload(STATES, "s.bed")["id"]
    own = {"tracks": [{"upload": signal, "name": "  methylation  level ", "colour": 2}, {"upload": states, "name": "", "colour": 4}]}
    r = c.post("/api/jobs", data={**FORM, "own": json.dumps(own)})
    assert r.status_code == 201 and r.json()["url"].startswith("/p/"), "a request with a track starts a private job: " + r.text
    url = r.json()["url"]
    job = site.results / "private" / url.split("/")[-1]
    summary = c.get(f"/api{url}/summary").json()
    assert summary["state"] == "done" and "own" not in summary["request"], "the job finishes and its request has no own data of the engine: " + str(summary["request"])
    tracks = c.get(f"/api{url}/tracks").json()
    assert [(t["name"], t["kind"], t["colour"], t["source"]) for t in tracks] == [("methylation level", "signal", 2, "m.bedGraph"), ("s.bed", "states", 4, "s.bed")], "the job has its tracks in the order they were added: " + str([(t["name"], t["kind"]) for t in tracks])
    start, end = beads(job)
    values = tracks[0]["values"]
    mid = (start + end) // 2
    assert len(values) == len(start) and all(v == float(m // 1_000_000) for v, m, s, e in zip(values, mid, start, end, strict=True) if s // 1_000_000 == (e - 1) // 1_000_000), "a bead inside a megabase has the value of that megabase"
    assert tracks[0]["range"] == [0.0, 2.0] and tracks[0]["limits"] == [0.0, 2.0] and tracks[1]["range"] is None, "a signal has the range of its scale and states have none"
    assert set(tracks[1]["values"]) == {0.0, 1.0, None}, "states have the number of a state on a bead and None between them: " + str(set(tracks[1]["values"]))
    assert (job / "tracks" / tracks[0]["id"] / "beads.json").is_file(), "the values of a finished job are kept"
    assert json.loads((job / "uploads.json").read_text())["uploads"] == sorted([signal, states]), "the job keeps the names of the uploads of its tracks"
    listed = [entry(url)]
    names = set(zipfile.ZipFile(io.BytesIO(c.post("/api/export", data={"jobs": json.dumps(listed)}).content)).namelist())
    kept = f"01_job/uploads/tracks/{tracks[0]['id']}"
    assert {f"{kept}/m.bedGraph", f"{kept}/track.json"} <= names and not any(n.endswith(("window.npz", "beads.json")) for n in names), "the export has the file and the record of a track: " + str(sorted(n for n in names if "tracks" in n))


def entry(url: str) -> dict[str, object]:
    return {"url": url, "label": "job", "name": "", "at": 1_795_000_000_000}


def test_a_track_added_to_a_shared_job_goes_to_a_private_copy(site: SimpleNamespace) -> None:
    c = site.c
    shared = c.post("/api/jobs", data={**FORM, "region": "chr1:0-2800000"}).json()["url"]
    source = site.results / "jobs" / shared.split("/")[-1]
    before = sorted(str(p.relative_to(source)) for p in source.rglob("*"))
    assert c.get(f"/api{shared}/tracks").json() == [], "a shared job has no track"
    up = site.upload(BEDGRAPH, where={"cell": "GMX", "region": "chr1:0-2800000"})["id"]
    r = c.post(f"/api{shared}/tracks", data={"upload": up, "name": "methylation", "colour": "1"})
    assert r.status_code == 201 and r.json()["url"].startswith("/p/"), "the track goes to a private job: " + r.text
    url, tid = r.json()["url"], r.json()["id"]
    copy = site.results / "private" / url.split("/")[-1]
    assert sorted(str(p.relative_to(source)) for p in source.rglob("*")) == before and c.get(f"/api{shared}/tracks").json() == [], "the shared job is as it was"
    assert json.loads((copy / "origin.json").read_text())["job"] == source.name, "the copy states its source"
    first = next((source / "models").glob("*.cif"))
    assert (copy / "models" / first.name).stat().st_ino == first.stat().st_ino, "a structure of the copy is the file of the source under a second name"
    a, b = c.get(f"/api{shared}/summary").json(), c.get(f"/api{url}/summary").json()
    assert (b["state"], b["structures"], b["region"], b["request"]) == (a["state"], a["structures"], a["region"], a["request"]), "the copy is the same job: " + str((b["state"], b["structures"]))
    assert c.get(f"/api{url}/structure/1").json()["beads"] == c.get(f"/api{shared}/structure/1").json()["beads"], "with the same structures"
    tracks = c.get(f"/api{url}/tracks").json()
    assert [t["id"] for t in tracks] == [tid] and len(tracks[0]["values"]) == len(beads(copy)[0]), "the copy has the track on its beads"
    assert c.delete(f"/api{url}").status_code == 204 and not copy.exists() and first.is_file() and c.get(f"/api{shared}/summary").json()["state"] == "done", "the deletion of the copy leaves the shared job whole"


def test_the_tracks_of_a_private_job_are_added_changed_and_removed_by_its_token(site: SimpleNamespace) -> None:
    c = site.c
    from gnome3d_web.tracks.store import MAX_TRACKS

    first = site.upload(BEDGRAPH)["id"]
    url = c.post("/api/jobs", data={**FORM, "own": json.dumps({"tracks": [{"upload": first, "name": "one", "colour": 0}]})}).json()["url"]
    r = c.post(f"/api{url}/tracks", data={"upload": site.upload(STATES, "s.bed")["id"], "name": "two", "colour": "3"})
    assert r.status_code == 201 and r.json()["url"] == url, "a private job takes a track itself: " + r.text
    tid = c.get(f"/api{url}/tracks").json()[0]["id"]
    r = c.patch(f"/api{url}/tracks/{tid}", data={"name": "renamed", "colour": "5", "lo": "0.5", "hi": "1.5"})
    assert r.status_code == 200 and (r.json()["name"], r.json()["colour"], r.json()["range"]) == ("renamed", 5, [0.5, 1.5]), "a track takes a new name, colour and range: " + r.text
    assert c.get(f"/api{url}/tracks").json()[0]["name"] == "renamed" and c.get(f"/api{url}/tracks").json()[0]["limits"] == [0.0, 2.0], "the change is kept and the limits of the signal stay"
    r = c.patch(f"/api{url}/tracks/{tid}", data={"lo": "2", "hi": "1"})
    assert r.status_code == 400 and r.json()["field"] == "range", "a range whose low end is not below its high end is refused: " + r.text
    assert c.patch(f"/api{url}/tracks/nosuchtrack", data={"name": "x"}).status_code == 404 and c.delete(f"/api{url}/tracks/nosuchtrack").status_code == 404, "a track the job lacks is a 404"
    assert c.delete(f"/api{url}/tracks/{tid}").status_code == 204 and [t["name"] for t in c.get(f"/api{url}/tracks").json()] == ["two"], "a track is removed"
    assert not (site.results / "private" / url.split("/")[-1] / "tracks" / tid).exists(), "with its files"
    for k in range(MAX_TRACKS - 1):
        assert c.post(f"/api{url}/tracks", data={"upload": first, "name": f"t{k}"}).status_code == 201, f"track {k + 2} of {MAX_TRACKS} is taken"
    r = c.post(f"/api{url}/tracks", data={"upload": first})
    assert r.status_code == 400 and f"up to {MAX_TRACKS} tracks" in r.json()["error"], "a job with every track it may have takes no more: " + r.text
    assert c.post(f"/api{url}/tracks", data={"upload": "nosuchupload"}).status_code == 400, "an upload the site lacks is refused"
    shared = c.post("/api/jobs", data=FORM).json()["url"]
    assert c.patch(f"/api{shared}/tracks/{tid}", data={"name": "x"}).status_code == 405 and c.delete(f"/api{shared}/tracks/{tid}").status_code == 405, "a shared job has no route that changes a track"


def test_a_track_of_a_job_with_a_deletion_is_moved_to_its_haplotype(site: SimpleNamespace) -> None:
    c = site.c
    # The first haplotype of P1 lacks chr1:900,000-960,000. A track that marks 960,000 to 1,000,000
    # is 60 kb further left on that haplotype.
    up = site.upload("chr1\t960000\t1000000\n", "after.bed")["id"]
    url = c.post("/api/jobs", data={**FORM, "sv_set": "DEMO", "sample": "P1", "haplotype": "0", "own": json.dumps({"tracks": [{"upload": up, "name": "after", "colour": 0}]})}).json()["url"]
    job = site.results / "private" / url.split("/")[-1]
    assert c.get(f"/api{url}/summary").json()["n_svs"] == 1, "the job has the deletion"
    start, end = beads(job)
    values = np.array(c.get(f"/api{url}/tracks").json()[0]["values"])
    marked = values > 0
    assert marked.any() and start[marked].min() >= 899_000 and end[marked].max() <= 941_000, "the beads of the track are where the stretch is on the haplotype: " + str((start[marked].min(), end[marked].max()))


def test_a_job_that_cannot_take_a_track_is_not_started(site: SimpleNamespace) -> None:
    c = site.c
    up = site.upload(BEDGRAPH)["id"]
    before = set((site.results / "private").iterdir())
    r = c.post("/api/jobs", data={**FORM, "region": "chr1:2990000-3000000", "own": json.dumps({"tracks": [{"upload": site.upload("chr1\t0\t100\t1\n")["id"], "name": "left", "colour": 0}]})})
    assert r.status_code == 400 and "has no data in chr1:2,990,000-3,000,000" in r.json()["error"] and set((site.results / "private").iterdir()) == before, "a track with no row in the region of the job refuses the job and leaves none: " + r.text
    r = c.post("/api/jobs", data={**FORM, "own": json.dumps({"tracks": [{"upload": up}] * 9})})
    assert r.status_code == 400 and "up to 8 tracks" in r.json()["error"], "a request with too many tracks is refused: " + r.text
    r = c.post("/api/jobs", data={**FORM, "own": json.dumps({"tracks": "one"})})
    assert r.status_code == 400 and r.json()["field"] == "own", "tracks that are no list are refused: " + r.text


def test_a_track_is_cut_again_for_a_region_that_is_not_the_one_of_its_check(site: SimpleNamespace) -> None:
    c = site.c
    up = site.upload(BEDGRAPH, where={"cell": "GMX", "region": "chr1:0-1000000"})
    assert up["track"]["rows"] == 1, "the check saw the first megabase"
    url = c.post("/api/jobs", data={**FORM, "own": json.dumps({"tracks": [{"upload": up["id"], "name": "all", "colour": 0}]})}).json()["url"]
    track = c.get(f"/api{url}/tracks").json()[0]
    assert track["limits"] == [0.0, 2.0] and set(track["values"]) >= {0.0, 1.0, 2.0}, "the job has the track over its own region: " + str(track["limits"])


def test_a_linked_bigwig_is_read_by_range_requests(site: SimpleNamespace, tmp_path: Path) -> None:
    c = site.c
    bigwig(tmp_path / "signal.bigWig")
    (tmp_path / "page.bw").write_text("not a bigWig")
    server, base = serve(tmp_path, ranges=True)
    try:
        r = c.post("/api/uploads/link", data={"url": f"{base}/signal.bigWig", "kind": "track", **WHERE})
        up = r.json()
        assert r.status_code == 201 and up["ok"] and up["kind"] == "track" and up["name"] == "signal.bigWig", "the link is read as a track: " + r.text[:300]
        assert up["summary"] == "A signal from a bigWig file. 3 rows are in the region, with values from 0 to 2." and up["size"] == (tmp_path / "signal.bigWig").stat().st_size, "with the rows of the region and the size of the remote file: " + up["summary"]
        url = c.post("/api/jobs", data={**FORM, "region": "chr1:500000-2500000", "own": json.dumps({"tracks": [{"upload": up["id"], "name": "", "colour": 1}]})}).json()["url"]
        track = c.get(f"/api{url}/tracks").json()[0]
        assert track["source"] == "signal.bigWig" and track["link"].endswith("/signal.bigWig") and track["limits"] == [0.0, 2.0], "a job with another region reads the link again: " + str({k: v for k, v in track.items() if k != "values"})
        job = site.results / "private" / url.split("/")[-1]
        assert sorted(p.name for p in (job / "tracks" / track["id"]).iterdir()) == ["beads.json", "track.json", "window.npz"], "a track of a link has no file in the job"
        r = c.post("/api/uploads/link", data={"url": f"{base}/page.bw", "kind": "track", **WHERE})
        assert r.status_code == 400 and r.json()["field"] == "url" and "bigWig" in r.json()["error"], "a file that is no bigWig is refused: " + r.text
        r = c.post("/api/uploads/link", data={"url": f"{base}/signal.bedGraph", "kind": "track", **WHERE})
        assert r.status_code == 400 and r.json()["error"] == "The link must point to a bigWig file, .bw or .bigWig.", "a link of another format is refused: " + r.text
        r = c.post("/api/uploads/link", data={"url": f"{base}/signal.bigWig", "kind": "track", "cell": "GMX"})
        assert r.status_code == 400 and r.json()["field"] == "region", "a link without a region is refused: " + r.text
        assert c.post("/api/uploads/link", data={"url": f"{base}/signal.bigWig", "kind": "loops", **WHERE}).status_code == 400, "a link of a kind that no link gives is refused"
    finally:
        server.shutdown()


def test_a_chromatin_state_file_of_fifteen_states_holds_states(tmp_path: Path) -> None:
    from gnome3d_web.tracks.read import read_text

    names = ["Quies", "TxWk", "TssFlnkD", "TssFlnkU", "Het", "TssFlnk", "Tx", "Tss", "Enh2", "ReprPC", "ZNF/Rpts", "EnhG2", "Biv", "EnhG1", "Enh1"]
    (tmp_path / "hmm.bed").write_text("".join(f"chr1\t{i * 1000}\t{(i + 1) * 1000 + (15 - i)}\t{n}\t1\t.\t0\t0\t{10 * i},0,200\n" for i, n in enumerate(names)))
    w = read_text(tmp_path / "hmm.bed", "chr1", 0, 20_000)
    assert w.kind == "states" and [s["name"] for s in w.states] == names and w.states[1]["rgb"] == "#0A00C8", "a file of fifteen names holds fifteen states with their colours: " + str([s["name"] for s in w.states])


def test_a_methylation_file_becomes_a_bigwig_of_the_share_of_methylated_reads(tmp_path: Path) -> None:
    import subprocess

    from gnome3d_web.tracks.read import read_bigwig

    lines = [
        ("chr1", 100, "+", 10, 80), ("chr1", 101, "-", 4, 100), ("chr1", 300, "+", 5, 20), ("chr1", 300, "-", 9, 60),
        ("chrUn_x", 5, "+", 50, 50), ("chr2", 40, "+", 6, 0),
    ]  # fmt: skip
    text = "".join(f'{c}\t{s}\t{s + 1}\t"0"\t{n}\t{strand}\t{s}\t{s + 1}\t255,0,0\t{n}\t{pct}\tCG\tCG\t9\n' for c, s, strand, n, pct in lines)
    import gzip as gz

    with gz.open(tmp_path / "wgbs.bed.gz", "wt") as f:
        f.write(text)
    script = Path(__file__).resolve().parents[1] / "scripts" / "make_methylation_track.py"
    r = subprocess.run([sys.executable, str(script), str(tmp_path / "wgbs.bed.gz"), str(tmp_path / "m.bw")], capture_output=True, text=True, check=False)
    assert r.returncode == 0 and "3 cytosines on 2 chromosomes" in r.stdout, "the script writes the cytosines with five reads or more: " + r.stdout + r.stderr
    w = read_bigwig(str(tmp_path / "m.bw"), "chr1", 0, 1000)
    assert w.start.tolist() == [100, 300] and w.end.tolist() == [101, 301] and np.allclose(w.value, [0.8, 0.2]), "a cytosine has the share of its methylated reads, the first of two lines on one base: " + str((w.start, w.value))
    assert np.allclose(read_bigwig(str(tmp_path / "m.bw"), "chr2", 0, 1000).value, [0.0]) and w.chroms == ["chr1", "chr2"], "a chromosome outside the first 22, X and Y is left out"


def test_a_hosted_track_is_added_to_a_cell_type_and_taken_by_a_job(tmp_path: Path) -> None:
    import subprocess

    data = make_data(tmp_path / "data")
    (tmp_path / "hmm.bed").write_text(STATES)
    bigwig(tmp_path / "methylation.bw")
    script = Path(__file__).resolve().parents[1] / "scripts" / "add_hosted_track.py"

    def add(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run([sys.executable, str(script), str(data), *args], capture_output=True, text=True, check=False)

    r = add("GMX", "states", str(tmp_path / "hmm.bed"), "--label", "Chromatin states, ChromHMM", "--colour", "2", "--note", "ENCODE")
    assert r.returncode == 0 and "2 states: Quiet, Active" in r.stdout, "the script says what the file holds: " + r.stdout + r.stderr
    assert add("GMX", "methylation", str(tmp_path / "methylation.bw"), "--label", "CpG methylation, WGBS").returncode == 0, "a bigWig is taken too"
    catalog = json.loads((data / "catalog.json").read_text())
    assert catalog["cell_types"]["GMX"]["tracks"]["states"] == {"label": "Chromatin states, ChromHMM", "file": "tracks/hmm.bed", "colour": 2, "note": "ENCODE"}, "the catalog has the track: " + str(catalog["cell_types"]["GMX"]["tracks"])
    assert (data / "cell_types" / "GMX" / "tracks" / "hmm.bed").is_file() and (data / "catalog.json.before-track-GMX-states").is_file(), "the file is in the cell type and the catalog before is kept"
    assert add("GMX", "states", str(tmp_path / "hmm.bed"), "--label", "again").returncode != 0, "a track of an id the cell type has is refused"
    (tmp_path / "bad.bed").write_text("chr1\tx\t5\n")
    r = add("GMX", "bad", str(tmp_path / "bad.bed"), "--label", "bad")
    assert r.returncode != 0 and "Line 1 does not start with a chromosome, a start and an end" in r.stderr and "bad" not in json.loads((data / "catalog.json").read_text())["cell_types"]["GMX"]["tracks"], "a file the site cannot read is refused and the catalog stays: " + r.stderr
    assert add("NOSUCH", "x", str(tmp_path / "hmm.bed"), "--label", "x").returncode != 0, "a cell type the catalog lacks is refused"

    os.environ.update(
        DATA_DIR=str(data), RESULTS_DIR=str(tmp_path / "results"), QUEUE="inline", FRONTEND_DIST=str(tmp_path / "missing"), BASE_PATH="",
        ENGINE_CMD=f"{sys.executable} {Path(__file__).resolve().parent / 'fake_engine.py'}",
    )  # fmt: skip
    from fastapi.testclient import TestClient

    from gnome3d_web.app import create_app

    c = TestClient(create_app())
    listed = c.get("/api/catalog").json()["cell_types"]["GMX"]["tracks"]
    assert listed == [{"id": "states", "label": "Chromatin states, ChromHMM", "note": "ENCODE", "colour": 2}, {"id": "methylation", "label": "CpG methylation, WGBS", "note": "", "colour": 0}], "the catalog of the form lists the tracks of the cell type: " + str(listed)
    r = c.post("/api/uploads/hosted", data={"cell": "GMX", "track": "methylation", "region": "chr1:0-3000000"})
    up = r.json()
    assert r.status_code == 201 and up["ok"] and up["kind"] == "track" and up["name"] == "CpG methylation, WGBS" and up["track"]["format"] == "bigwig", "a track of the site becomes the upload of a track: " + r.text[:300]
    states = c.post("/api/uploads/hosted", data={"cell": "GMX", "track": "states", "region": "chr1:0-3000000"}).json()
    shared = c.post("/api/jobs", data=FORM).json()["url"]
    url = c.post(f"/api{shared}/tracks", data={"upload": up["id"], "name": "", "colour": "0"}).json()["url"]
    assert c.post(f"/api{url}/tracks", data={"upload": states["id"], "name": "States", "colour": "2"}).status_code == 201, "the copy takes the second track"
    tracks = c.get(f"/api{url}/tracks").json()
    assert [(t["name"], t["kind"], t.get("hosted"), t["source"]) for t in tracks] == [("CpG methylation, WGBS", "signal", "methylation", "CpG methylation, WGBS"), ("States", "states", "states", "Chromatin states, ChromHMM")], "the job has both with the ids of the tracks of the site: " + str([(t["name"], t.get("hosted")) for t in tracks])
    job = tmp_path / "results" / "private" / url.split("/")[-1]
    assert sorted(p.name for p in (job / "tracks" / tracks[0]["id"]).iterdir()) == ["beads.json", "track.json", "window.npz"], "a track of the site has no file in the job"
    assert set(tracks[0]["values"]) >= {0.0, 1.0, 2.0}, "with its values on the beads"
    assert c.post("/api/uploads/hosted", data={"cell": "GMX", "track": "nosuch", "region": "chr1:0-3000000"}).status_code == 404, "a track the cell type lacks is a 404"
    assert c.post("/api/uploads/hosted", data={"cell": "own", "track": "states", "region": "chr1:0-3000000"}).status_code == 404, "your own cell type has no track of the site"
    assert c.post("/api/uploads/hosted", data={"cell": "GMX", "track": "states"}).status_code == 400, "a track without a region is refused"


def test_a_track_of_intervals_gives_its_stretches_as_places(site: SimpleNamespace) -> None:
    c = site.c
    peaks = site.upload("chr1\t100000\t102000\nchr1\t900000\t905000\n", "peaks.bed")["id"]
    own = {"tracks": [{"upload": peaks, "name": "peaks", "colour": 0}, {"upload": site.upload(STATES, "s.bed")["id"], "name": "states", "colour": 1}, {"upload": site.upload(BEDGRAPH)["id"], "name": "signal", "colour": 2}]}
    url = c.post("/api/jobs", data={**FORM, "own": json.dumps(own)}).json()["url"]
    a, b, sig = (t["id"] for t in c.get(f"/api{url}/tracks").json())
    r = c.get(f"/api{url}/tracks/{a}/intervals")
    assert r.status_code == 200 and r.json() == {"chrom": "chr1", "intervals": [{"start": 100000, "end": 102000, "name": ""}, {"start": 900000, "end": 905000, "name": ""}], "more": 0}, "intervals are the stretches of the track in order: " + r.text
    states = c.get(f"/api{url}/tracks/{b}/intervals").json()["intervals"]
    assert [s["name"] for s in states] == ["Quiet", "Active", "Active"], "a stretch of a states track has its state: " + str(states)
    r = c.get(f"/api{url}/tracks/{sig}/intervals")
    assert r.status_code == 400 and "is a signal and has no intervals" in r.json()["error"], "a signal has no stretches: " + r.text
    assert c.get(f"/api{url}/tracks/nosuchtrack/intervals").status_code == 404, "a track the job lacks is a 404"

