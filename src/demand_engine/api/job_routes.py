"""Background-job endpoints (admin only): trigger retraining and follow its progress."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Body, Path, Query, Request, status

from demand_engine.api import retrain
from demand_engine.api.deps import AdminUser, RetrainDep, SessionDep
from demand_engine.api.schemas import JobOut, RetrainRequest
from demand_engine.config import Settings

router = APIRouter(prefix="/api/jobs", tags=["jobs"])


@router.post("/retrain", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED)
def start_retraining(
    request: Request,
    session: SessionDep,
    runner: RetrainDep,
    admin: AdminUser,
    body: Annotated[RetrainRequest | None, Body()] = None,
) -> JobOut:
    """Start retraining in the background: ingest, forecast, optimise, simulate, publish.

    Returns at once with the queued job; poll ``GET /api/jobs/{id}``. When the job succeeds
    its run is the latest one, so every endpoint serves the new results. 409 if a retraining
    job is already queued or running. A full run takes about 13 minutes on the default
    500-item subset; ``n_items`` makes it faster.
    """
    options = body or RetrainRequest()
    settings: Settings = request.app.state.settings
    if options.n_items is not None:
        data = settings.data.model_copy(update={"n_items": options.n_items})
        settings = settings.model_copy(update={"data": data})
    job = retrain.create_job(session, options.model_dump(), admin.username)
    out = JobOut.model_validate(job)
    runner.start(job.id, settings)
    return out


@router.get("", response_model=list[JobOut])
def jobs(
    session: SessionDep, _: AdminUser, limit: Annotated[int, Query(ge=1, le=100)] = 20
) -> list[JobOut]:
    """The most recent jobs, newest first."""
    return [JobOut.model_validate(j) for j in retrain.list_jobs(session, limit)]


@router.get("/{job_id}", response_model=JobOut)
def job(session: SessionDep, _: AdminUser, job_id: Annotated[int, Path(ge=1)]) -> JobOut:
    """One job's status and outcome; 404 if it does not exist."""
    return JobOut.model_validate(retrain.get_job(session, job_id))
