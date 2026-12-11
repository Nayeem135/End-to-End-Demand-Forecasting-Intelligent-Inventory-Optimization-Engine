"""Background retraining jobs against the real API and database.

Most tests swap in a stub command so they run in seconds; one test runs the real
``demand-engine run-all`` in a subprocess on the synthetic data and checks that the new
run is published and served.
"""

import shutil
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, delete, insert, select

from demand_engine.api.db.models import Job, PipelineRun
from demand_engine.api.db.session import session_factory
from demand_engine.api.main import create_app
from demand_engine.api.retrain import INTERRUPTED, RetrainRunner
from demand_engine.config import PathsSettings, Settings
from demand_engine.pipelines.artifacts import RunArtifacts

pytestmark = pytest.mark.integration

JOIN_SECONDS = 60


def _python(code: str) -> list[str]:
    return [sys.executable, "-c", code]


@pytest.fixture
def stub_runner(
    client: TestClient, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> Iterator[RetrainRunner]:
    """Replace the app's runner; the test sets ``runner.command``. Jobs are removed after."""
    runner = RetrainRunner(session_factory(engine), command=_python("pass"))
    monkeypatch.setattr(client.app.state, "retrain", runner)
    yield runner
    runner.stop()
    with engine.begin() as conn:
        conn.execute(delete(Job))


def _start(client: TestClient, headers: dict[str, str], body: object = None) -> dict[str, object]:
    response = client.post("/api/jobs/retrain", json=body, headers=headers)
    assert response.status_code == 202, response.text
    job: dict[str, object] = response.json()
    return job


def _job(client: TestClient, headers: dict[str, str], job_id: object) -> dict[str, object]:
    response = client.get(f"/api/jobs/{job_id}", headers=headers)
    assert response.status_code == 200
    job: dict[str, object] = response.json()
    return job


def test_successful_job_records_the_run_and_passes_settings(
    client: TestClient,
    admin_headers: dict[str, str],
    stub_runner: RetrainRunner,
    published: RunArtifacts,
    integration_settings: Settings,
) -> None:
    stub_runner.command = _python("import os; print(os.environ['DATA'])")
    job = _start(client, admin_headers, {"n_items": 5})
    assert job["status"] == "queued"
    assert job["params"] == {"n_items": 5}
    assert job["requested_by"] == "admin1"
    stub_runner.join(JOIN_SECONDS)

    done = _job(client, admin_headers, job["id"])
    assert done["status"] == "succeeded"
    runs_dir = integration_settings.paths.artifacts_dir / "runs"
    assert (runs_dir / str(done["run_id"])).is_dir()  # newest run in the artifacts directory
    assert done["started_at"] is not None
    assert done["finished_at"] is not None
    log = integration_settings.paths.artifacts_dir / "jobs" / f"job-{job['id']}.log"
    assert '"n_items": 5' in log.read_text(encoding="utf-8")  # the override reached the child


def test_failed_job_keeps_the_end_of_the_log(
    client: TestClient, admin_headers: dict[str, str], stub_runner: RetrainRunner
) -> None:
    stub_runner.command = _python("import sys; print('raw data missing'); sys.exit(3)")
    job = _start(client, admin_headers)
    stub_runner.join(JOIN_SECONDS)
    done = _job(client, admin_headers, job["id"])
    assert done["status"] == "failed"
    assert "exited with code 3" in str(done["message"])
    assert "raw data missing" in str(done["message"])
    assert done["run_id"] is None


def test_only_one_retraining_job_at_a_time(
    client: TestClient, admin_headers: dict[str, str], stub_runner: RetrainRunner
) -> None:
    stub_runner.command = _python("import time; time.sleep(60)")
    first = _start(client, admin_headers)
    second = client.post("/api/jobs/retrain", headers=admin_headers)
    assert second.status_code == 409
    assert f"job {first['id']}" in second.json()["detail"]

    stub_runner.stop()  # what API shutdown does
    stopped = _job(client, admin_headers, first["id"])
    assert stopped["status"] == "failed"
    assert stopped["message"] == INTERRUPTED
    stub_runner.command = _python("pass")
    _start(client, admin_headers)  # free again
    stub_runner.join(JOIN_SECONDS)


def test_jobs_are_listed_newest_first_and_unknown_is_404(
    client: TestClient, admin_headers: dict[str, str], stub_runner: RetrainRunner
) -> None:
    ids = []
    for _ in range(3):
        ids.append(_start(client, admin_headers)["id"])
        stub_runner.join(JOIN_SECONDS)
    listed = client.get("/api/jobs", params={"limit": 2}, headers=admin_headers).json()
    assert [j["id"] for j in listed] == ids[::-1][:2]
    assert client.get("/api/jobs/999999", headers=admin_headers).status_code == 404
    assert client.get("/api/jobs/0", headers=admin_headers).status_code == 422


@pytest.mark.parametrize("n_items", [0, 5000, "many"])
def test_retrain_options_are_validated(
    client: TestClient, admin_headers: dict[str, str], n_items: object
) -> None:
    response = client.post("/api/jobs/retrain", json={"n_items": n_items}, headers=admin_headers)
    assert response.status_code == 422


def test_unfinished_jobs_are_failed_when_the_api_starts(
    integration_settings: Settings, engine: Engine, published: RunArtifacts
) -> None:
    with engine.begin() as conn:
        job_id = conn.execute(
            insert(Job)
            .values(kind="retrain", status="running", params={}, requested_by="admin1")
            .returning(Job.id)
        ).scalar_one()
    try:
        with TestClient(create_app(integration_settings)):
            pass
        with engine.connect() as conn:
            status, message = conn.execute(
                select(Job.status, Job.message).where(Job.id == job_id)
            ).one()
        assert status == "failed"
        assert message == INTERRUPTED
    finally:
        with engine.begin() as conn:
            conn.execute(delete(Job))


def test_real_retraining_publishes_a_new_run(
    integration_settings: Settings,
    engine: Engine,
    published: RunArtifacts,
    users: dict[str, tuple[str, str]],
    tmp_path: Path,
) -> None:
    """The real pipeline in a subprocess, on a copy of the data (fixtures stay untouched)."""
    shutil.copytree(integration_settings.paths.raw_dir, tmp_path / "data" / "raw")
    paths = PathsSettings(data_dir=tmp_path / "data", artifacts_dir=tmp_path / "artifacts")
    settings = integration_settings.model_copy(update={"paths": paths})
    new_run_id = None
    try:
        with TestClient(create_app(settings)) as c:
            username, password = users["admin"]
            token = c.post("/api/auth/token", data={"username": username, "password": password})
            headers = {"Authorization": f"Bearer {token.json()['access_token']}"}
            job = _start(c, headers, {"n_items": 6})
            c.app.state.retrain.join(600)
            done = _job(c, headers, job["id"])
            assert done["status"] == "succeeded", done["message"]
            new_run_id = done["run_id"]
            assert new_run_id != published.run_id
            overview = c.get("/api/overview", headers=headers).json()
            assert overview["run_id"] == new_run_id  # every endpoint now serves the new run
            assert overview["n_items"] == 6
    finally:
        with engine.begin() as conn:
            if new_run_id is not None:
                conn.execute(delete(PipelineRun).where(PipelineRun.run_id == new_run_id))
            conn.execute(delete(Job))
