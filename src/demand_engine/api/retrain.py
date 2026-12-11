"""Background retraining jobs: ``demand-engine run-all`` in a subprocess, recorded in ``jobs``.

The pipeline runs in a separate process, not in the API: it is CPU-heavy (LightGBM,
statsforecast) and takes minutes, and the API must stay responsive and must not import the
forecasting stack. The child process receives the API's own settings through its
environment, so it reads the same data, writes artifacts to the same directory and
publishes into the same database. At most one retraining job is queued or running at a
time; the database enforces this with a partial unique index.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from demand_engine.api.db import models as m
from demand_engine.api.repository import ConflictError, NotFoundError
from demand_engine.config import Settings
from demand_engine.pipelines.artifacts import latest_run

logger = logging.getLogger(__name__)

KIND = "retrain"
LOG_TAIL_LINES = 20
STOP_TIMEOUT_SECONDS = 10.0
INTERRUPTED = "interrupted: the API stopped before the job finished"
CHILD_EXCLUDED = ("auth",)  # the pipeline never needs the API's secrets


def retrain_command() -> list[str]:
    """The retraining command: the full pipeline, published to the database."""
    return [sys.executable, "-m", "demand_engine.pipelines.cli", "run-all"]


def child_environment(settings: Settings, base: Mapping[str, str]) -> dict[str, str]:
    """Environment in which a child process loads exactly ``settings`` (except auth).

    Every top-level setting is passed as one variable (nested sections as JSON), and any
    inherited variable that would set the same field (``DATA__N_ITEMS`` and the like) is
    dropped, so the child cannot silently diverge from the API's configuration.
    """
    dumped: dict[str, Any] = settings.model_dump(mode="json", exclude=set(CHILD_EXCLUDED))
    names = {name.upper() for name in (*dumped, *CHILD_EXCLUDED)}
    env = {
        key: value
        for key, value in base.items()
        if key.upper() not in names and key.upper().split("__", 1)[0] not in names
    }
    for name, value in dumped.items():
        env[name.upper()] = value if isinstance(value, str) else json.dumps(value)
    return env


def log_tail(path: Path, lines: int = LOG_TAIL_LINES) -> str:
    """The last ``lines`` lines of a job log (empty if the log does not exist)."""
    if not path.is_file():
        return ""
    text = path.read_text(encoding="utf-8", errors="replace")
    return "\n".join(text.splitlines()[-lines:])


def create_job(session: Session, params: dict[str, Any], requested_by: str) -> m.Job:
    """Record a queued retraining job.

    Raises:
        ConflictError: If a retraining job is already queued or running.
    """
    job = m.Job(kind=KIND, status="queued", params=params, requested_by=requested_by)
    session.add(job)
    try:
        session.commit()
    except IntegrityError as exc:
        session.rollback()
        active = session.execute(
            select(m.Job.id).where(m.Job.kind == KIND, m.Job.status.in_(m.ACTIVE_JOB_STATUSES))
        ).scalar_one_or_none()
        raise ConflictError(
            f"a retraining job is already queued or running (job {active})"
        ) from exc
    return job


def get_job(session: Session, job_id: int) -> m.Job:
    """Load a job or raise :class:`NotFoundError`."""
    job = session.get(m.Job, job_id)
    if job is None:
        raise NotFoundError(f"job {job_id} not found")
    return job


def list_jobs(session: Session, limit: int) -> Sequence[m.Job]:
    """The ``limit`` most recent jobs, newest first."""
    stmt = select(m.Job).order_by(m.Job.id.desc()).limit(limit)
    return session.execute(stmt).scalars().all()


def fail_interrupted(session: Session) -> int:
    """Mark jobs left queued or running by a previous API process as failed.

    Returns:
        The number of jobs marked.
    """
    result = session.execute(
        update(m.Job)
        .where(m.Job.status.in_(m.ACTIVE_JOB_STATUSES))
        .values(status="failed", finished_at=datetime.now(UTC), message=INTERRUPTED)
    )
    session.commit()
    return int(getattr(result, "rowcount", 0) or 0)


class RetrainRunner:
    """Runs one retraining job at a time in a background thread, as a subprocess."""

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        command: Sequence[str] | None = None,
        base_env: Mapping[str, str] | None = None,
    ) -> None:
        """Create a runner.

        Args:
            session_factory: Sessions for recording job progress.
            command: Command to run (default :func:`retrain_command`); tests pass a stub.
            base_env: Environment to start from (default: this process's environment).
        """
        self._session_factory = session_factory
        self.command = list(command) if command is not None else retrain_command()
        self._base_env = base_env
        self._lock = threading.Lock()  # guards _process and the start of a subprocess
        self._stopping = threading.Event()
        self._process: subprocess.Popen[bytes] | None = None
        self._thread: threading.Thread | None = None

    def start(self, job_id: int, settings: Settings) -> None:
        """Run job ``job_id`` with ``settings`` in a background thread."""
        self._stopping.clear()
        thread = threading.Thread(
            target=self._run, args=(job_id, settings), name=f"retrain-{job_id}", daemon=True
        )
        self._thread = thread
        thread.start()

    def join(self, timeout: float | None = None) -> None:
        """Wait for the current job's thread to finish (tests, shutdown)."""
        if self._thread is not None:
            self._thread.join(timeout)

    def stop(self) -> None:
        """Terminate the current job (API shutdown); it is recorded as interrupted.

        Safe at any moment: a job whose subprocess has not started yet never starts it.
        """
        self._stopping.set()
        with self._lock:
            process = self._process
        if process is not None and process.poll() is None:
            logger.warning("Stopping retraining process %d", process.pid)
            process.terminate()
            try:
                process.wait(STOP_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired:
                process.kill()
        self.join(STOP_TIMEOUT_SECONDS)

    def _run(self, job_id: int, settings: Settings) -> None:
        log_path = settings.paths.artifacts_dir / "jobs" / f"job-{job_id}.log"
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            self._update(job_id, status="running", started_at=datetime.now(UTC))
            logger.info("Retraining job %d started (log: %s)", job_id, log_path)
            base = os.environ if self._base_env is None else self._base_env
            env = child_environment(settings, base)
            with log_path.open("wb") as log:
                with self._lock:
                    if self._stopping.is_set():
                        self._finish(job_id, "failed", INTERRUPTED)
                        return
                    process = subprocess.Popen(
                        self.command, stdout=log, stderr=subprocess.STDOUT, env=env
                    )
                    self._process = process
                code = process.wait()
            with self._lock:
                self._process = None
            if self._stopping.is_set():
                self._finish(job_id, "failed", INTERRUPTED)
            elif code == 0:
                run_id = latest_run(settings.paths.artifacts_dir).run_id
                self._finish(job_id, "succeeded", f"published run {run_id}", run_id)
            else:
                tail = log_tail(log_path)
                self._finish(job_id, "failed", f"run-all exited with code {code}\n{tail}".strip())
        except Exception as exc:  # recorded on the job and logged, never lost
            logger.exception("Retraining job %d failed", job_id)
            self._finish(job_id, "failed", f"{type(exc).__name__}: {exc}")

    def _finish(self, job_id: int, status: str, message: str, run_id: str | None = None) -> None:
        self._update(
            job_id, status=status, finished_at=datetime.now(UTC), message=message, run_id=run_id
        )
        logger.info("Retraining job %d %s: %s", job_id, status, message.splitlines()[0])

    def _update(self, job_id: int, **values: Any) -> None:
        with self._session_factory() as session:
            session.execute(update(m.Job).where(m.Job.id == job_id).values(**values))
            session.commit()
