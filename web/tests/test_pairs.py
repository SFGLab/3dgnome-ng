"""The pairs of places a visitor lists and their distances in two jobs."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fixture import make_data

FORM = {"cell_type": "GMX", "region": "chr1:0-3000000", "factors": "CTCF", "n_models": "3"}
TSS = {"ALPHA": ("chr1", 1_300_000), "BETA": ("chr1", 2_500_000)}


def test_a_line_is_two_places_and_a_name() -> None:
    from gnome3d_web.results.pairs import MAX_PAIRS, parse

    text = "# mine\n\nalpha chr1:2,449,000 promoter to enhancer\nchr1:800000-802000 1:1,300,500\nchr1\t900000\t901000\tchr1\t2100000\t2102000\tloopA\t5\nchr1 1 2 chr1 5 9 7\n"
    pairs, skipped = parse(text, TSS)
    assert [(n, a[:2], b[:2], name) for n, a, b, name in pairs] == [
        (3, ("chr1", 1_300_000), ("chr1", 2_449_000), "promoter to enhancer"),
        (4, ("chr1", 801_000), ("chr1", 1_300_500), ""),
        (5, ("chr1", 900_500), ("chr1", 2_101_000), "loopA"),
        (6, ("chr1", 1), ("chr1", 7), ""),
    ], "a gene is its TSS, a region its middle, a BEDPE line its two regions and a count in column seven no name: " + str(pairs)
    assert skipped == [], "comments and empty lines are no lines of the list"
    assert [name for _, _, _, name in parse("ALPHA BETA\nalpha chr1:5\nchr1:5 chr1:9\n", TSS)[0]] == ["ALPHA to BETA", "alpha to chr1:5", ""], "a pair without a name that has a gene is shown by its two places"
    pairs, skipped = parse("NOPE chr1:5\nonly\nchr1:9-3 chr1:5\n", TSS)
    assert pairs == [] and [(s["line"], s["reason"]) for s in skipped] == [
        (1, "NOPE is not a position such as chr1:12,063,000 and not a gene of this cell type."),
        (2, "A line needs two places."),
        (3, "chr1:9-3 is not a position or a region."),
    ], "a line that is no pair has its reason: " + str(skipped)
    pairs, skipped = parse("chr1:1 chr1:2\n" * (MAX_PAIRS + 2), TSS)
    assert len(pairs) == MAX_PAIRS and len(skipped) == 2 and f"up to {MAX_PAIRS} pairs" in skipped[0]["reason"], "a list has a most of pairs"


@pytest.fixture(scope="module")
def site(tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    root = Path(str(tmp_path_factory.mktemp("work")))
    data = make_data(root / "data")
    os.environ.update(
        DATA_DIR=str(data), RESULTS_DIR=str(root / "results"), QUEUE="inline", FRONTEND_DIST=str(root / "missing"), BASE_PATH="",
        ENGINE_CMD=f"{sys.executable} {Path(__file__).resolve().parent / 'fake_engine.py'}",
    )  # fmt: skip
    from fastapi.testclient import TestClient

    from gnome3d_web.app import create_app

    c = TestClient(create_app())
    a = c.post("/api/jobs", data=FORM).json()["url"]
    b = c.post("/api/jobs", data={**FORM, "factors": "CTCF+RNAPII"}).json()["url"]
    return SimpleNamespace(c=c, a=a, b=b)


def test_the_distance_of_each_pair_is_given_for_both_jobs(site: SimpleNamespace) -> None:
    c = site.c
    text = "ALPHA chr1:2,449,000 first\nchr1:800,000 chr1:1,300,000\nNOPE chr1:5\nchr2:100 chr1:1,000,000\nchr1:1,001,000 chr1:1,001,100\nchr1:9,000,000 chr1:1,000,000\n"
    r = c.post("/api/compare/pairs", data={"a": site.a, "b": site.b, "text": text})
    assert r.status_code == 200, r.text[:300]
    rows, skipped = r.json()["rows"], r.json()["skipped"]
    assert [(row["line"], row["name"], row["chrom"], row["linear_bp"]) for row in rows] == [(1, "first", "chr1", 2_449_000 - rows[0]["a_bp"]), (2, "", "chr1", 500_000)], "the pairs the jobs model are rows in the order of the list: " + str(rows)
    assert all(row["a"]["mean"] > 0 and row["b"]["mean"] > 0 and row["ratio"] == pytest.approx(row["b"]["mean"] / row["a"]["mean"]) and row["p"] is not None for row in rows), "a row has the mean of each job, the ratio and a p: " + str(rows[0])
    summary = c.get(f"/api{site.a}/distance?a={rows[1]['a_bp']}&b={rows[1]['b_bp']}").json()
    assert rows[1]["a"]["mean"] == pytest.approx(summary["mean"], rel=1e-3), "the distance of a pair in a job is the one the job page measures"
    assert [s["line"] for s in skipped] == [3, 4, 5, 6], "the other lines are skipped: " + str(skipped)
    reasons = [s["reason"] for s in skipped]
    assert "not a gene" in reasons[0] and reasons[1] == "chr2:100 is on chr2 and this job models chr1." and reasons[2] == "The two places are in the same bead of this job." and "kb from the nearest bead of this job" in reasons[3], "each with its reason: " + str(reasons)
    assert c.post("/api/compare/pairs", data={"a": site.a, "b": site.b}).json() == {"rows": [], "skipped": []}, "an empty list has no row"
    assert c.post("/api/compare/pairs", data={"a": site.a, "b": "/jobs/nosuchjob0", "text": text}).status_code == 404, "a job the site lacks is a 404"
