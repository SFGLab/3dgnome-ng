"""The deletion of a private job and the export of the jobs of a list."""

from __future__ import annotations

import io
import json
import os
import sys
import time
import zipfile
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
from fixture import make_data

FORM = {"cell_type": "GMX", "region": "chr1:0-3000000", "factors": "CTCF", "n_models": "2"}


@pytest.fixture(scope="module")
def site(tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    root = Path(str(tmp_path_factory.mktemp("work")))
    data = make_data(root / "data")
    os.environ.update(
        DATA_DIR=str(data), RESULTS_DIR=str(root / "results"), QUEUE="inline", FRONTEND_DIST=str(root / "missing"), PUBLIC_URL="https://example.org", BASE_PATH="",
        ENGINE_CMD=f"{sys.executable} {Path(__file__).resolve().parent / 'fake_engine.py'}",
    )  # fmt: skip
    from fastapi.testclient import TestClient

    from gnome3d_web.app import create_app

    c = TestClient(create_app())

    def private() -> tuple[str, str]:
        vcf = c.post("/api/uploads", data={"kind": "vcf"}, files={"file": ("demo.vcf.gz", (data / "svs" / "demo.vcf.gz").read_bytes())}).json()["id"]
        return c.post("/api/jobs", data={**FORM, "sample": "P1", "haplotype": "0", "vcf_upload": vcf}).json()["url"], vcf

    shared = c.post("/api/jobs", data=FORM).json()["url"]
    return SimpleNamespace(c=c, root=root, results=root / "results", private=private, shared=shared)


def entry(url: str, label: str, name: str = "", at: float = 1_795_000_000_000) -> dict[str, object]:
    return {"url": url, "label": label, "name": name, "at": at}


def test_the_export_has_the_list_the_files_of_each_job_and_the_uploads(site: SimpleNamespace) -> None:
    url, _ = site.private()
    listed = [entry(url, "GMX chr1:0-3,000,000", "my / variant: job"), entry(site.shared, "GMX chr1:0-3,000,000"), entry("/jobs/absent00", "gone")]
    r = site.c.post("/api/export", data={"jobs": json.dumps(listed)})
    assert r.status_code == 200 and r.headers["content-type"] == "application/zip" and "3d-gnome-ng-my-jobs-" in r.headers["content-disposition"], "the export is a zip download: " + str(r.headers)
    z = zipfile.ZipFile(io.BytesIO(r.content))
    assert z.testzip() is None, "every member of the zip reads back whole"
    names = set(z.namelist())
    first, second = "01_my_variant_job", "02_GMX_chr1_0-3_000_000"
    assert {"README.txt", "jobs.json", f"{first}/request.json", f"{first}/status.json", f"{first}/engine.log", f"{first}/uploads/upload.vcf.gz", f"{second}/request.json"} <= names, "the zip has the list and the files of both jobs: " + str(sorted(names))
    assert any(n.startswith(f"{first}/models/") and n.endswith(".cif") for n in names) and any(n.startswith(f"{second}/models/") for n in names), "each job has its structures"
    assert not any(n.startswith(f"{second}/uploads/") for n in names) and not any(n.startswith("03") for n in names), "a shared job has no uploads and a job the site lacks has no folder"
    vcf = site.results / "private" / url.split("/")[-1] / "upload.vcf.gz"
    assert z.read(f"{first}/uploads/upload.vcf.gz") == vcf.read_bytes(), "the upload in the zip is the file the job read"
    rows = json.loads(z.read("jobs.json"))
    assert [(row["name"], row["state"], row.get("folder")) for row in rows] == [("my / variant: job", "done", first), ("", "done", second), ("", "removed or not found", None)], "the list states each job: " + str(rows)
    assert rows[0]["link"] == f"https://example.org{url}" and rows[0]["added"] == "2026-11-18T11:06:40Z", "a job has its address and the time it was added: " + str(rows[0])
    assert rows[0]["request"]["sample"] == "P1" and "upload_vcf" not in rows[0]["request"], "the request of a job is the one its page states"
    text = z.read("jobs.json").decode() + z.read(f"{first}/request.json").decode() + z.read(f"{first}/status.json").decode()
    assert str(site.root) not in text, "the export states no path of the server"


def test_an_export_of_no_job_is_a_zip_with_an_empty_list(site: SimpleNamespace) -> None:
    c = site.c
    z = zipfile.ZipFile(io.BytesIO(c.post("/api/export", data={"jobs": json.dumps([{"url": "/api/catalog", "at": 1}, "text"])}).content))
    assert sorted(z.namelist()) == ["README.txt", "jobs.json"] and json.loads(z.read("jobs.json")) == [], "an entry that is no job is left out"
    assert c.post("/api/export", data={"jobs": "{not json"}).status_code == 400, "a list that is not JSON is refused"
    assert sorted(zipfile.ZipFile(io.BytesIO(c.post("/api/export").content)).namelist()) == ["README.txt", "jobs.json"], "an export without a list is an empty one"


def test_a_deleted_private_job_is_gone_with_its_uploads(site: SimpleNamespace) -> None:
    c = site.c
    url, vcf = site.private()
    token = url.split("/")[-1]
    job, upload = site.results / "private" / token, site.results / "uploads" / vcf
    assert job.is_dir() and upload.is_dir() and json.loads((job / "uploads.json").read_text()) == {"uploads": [vcf]}, "the job keeps the names of the uploads it was built from"
    r = c.delete(f"/api{url}")
    assert r.status_code == 204 and r.content == b"", "the deletion answers with no content: " + r.text[:120]
    assert not job.exists() and not upload.exists(), "the job and the upload it was built from are gone"
    assert (site.results / "deleted" / token).is_file(), "the deletion leaves a mark for a worker"
    assert c.get(f"/api{url}").status_code == 404 and c.get(f"/api{url}/files.zip").status_code == 404, "the address of the job answers 404"
    assert c.post("/api/jobs/states", json={"jobs": [url]}).json()["states"][url] is None, "the list of a visitor reads the job as not found"
    assert c.delete(f"/api{url}").status_code == 404, "a second deletion finds no job"


def test_a_shared_job_has_no_deletion(site: SimpleNamespace) -> None:
    c = site.c
    key = site.shared.split("/")[-1]
    assert c.delete(f"/api{site.shared}").status_code == 405, "the address of a shared job takes no DELETE"
    assert c.delete(f"/api/p/{key}").status_code == 404 and (site.results / "jobs" / key).is_dir(), "the key of a shared job is no token of a private one"


def test_a_job_deleted_while_it_waited_does_not_run(site: SimpleNamespace) -> None:
    from gnome3d_web.jobs import store
    from gnome3d_web.jobs.request import JobRequest
    from gnome3d_web.jobs.workers import work

    job = site.results / "private" / "waiting0token"
    job.mkdir(parents=True)
    store.write_json(job / "request.json", {})
    store.queued(job)
    store.delete_private(job)
    req = JobRequest(cell_type="GMX", region=FORM["region"], factors="CTCF", n_models=2)
    assert work(asdict(req), str(job)) == str(job) and not job.exists(), "the worker leaves a deleted job alone and its directory stays gone"


def test_the_engine_of_a_job_deleted_during_its_run_is_stopped(tmp_path: Path) -> None:
    from gnome3d_web.jobs.run import _engine

    asked = []

    def stop() -> bool:
        asked.append(time.time())
        return True

    began = time.time()
    with (tmp_path / "engine.log").open("w") as out, pytest.raises(RuntimeError, match="deleted while it ran"):
        _engine([sys.executable, "-c", "import time; time.sleep(120)"], out, dict(os.environ), stop)
    assert asked and time.time() - began < 30, "the engine ends soon after the deletion and not after its two minutes"
    with (tmp_path / "engine.log").open("w") as out:
        assert _engine([sys.executable, "-c", "raise SystemExit(3)"], out, dict(os.environ), lambda: False) == 3, "an engine that is not stopped returns its exit code"


def test_a_run_that_fails_in_a_deleted_job_removes_what_it_wrote(site: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    from gnome3d_web.jobs import store, workers
    from gnome3d_web.jobs.request import JobRequest

    job = site.results / "private" / "running0token"

    def run(req, catalog, d, **kwargs):  # noqa: ANN001, ANN003, ANN202
        d.mkdir(parents=True)
        (d / "models").mkdir()
        store.delete_private(d)
        (d / "models").mkdir(parents=True)
        raise FileNotFoundError("status.json")

    monkeypatch.setattr(workers, "run_job", run)
    req = JobRequest(cell_type="GMX", region=FORM["region"], factors="CTCF", n_models=2)
    assert workers.work(asdict(req), str(job)) == str(job), "the failure of a run in a deleted job is not raised"
    assert not job.exists(), "the worker removes what the run wrote after the deletion"
    monkeypatch.setattr(workers, "run_job", lambda *a, **k: (_ for _ in ()).throw(ValueError("other")))
    with pytest.raises(ValueError, match="other"):
        workers.work(asdict(req), str(site.results / "private" / "kept0token0"))


def test_the_sweep_removes_the_marks_of_old_deletions(tmp_path: Path) -> None:
    from gnome3d_web.jobs.store import sweep_private

    marks = tmp_path / "deleted"
    marks.mkdir()
    (marks / "old0token").touch()
    (marks / "new0token").touch()
    long_ago = time.time() - 30 * 86400
    os.utime(marks / "old0token", (long_ago, long_ago))
    sweep_private(tmp_path, 14)
    assert sorted(p.name for p in marks.iterdir()) == ["new0token"], "a mark older than the retention period is removed"
