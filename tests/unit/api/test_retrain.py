import os
import sys
from pathlib import Path

import pytest

from demand_engine.api.retrain import child_environment, log_tail, retrain_command
from demand_engine.config import AuthSettings, DatabaseSettings, DataSettings, Settings


def test_child_loads_exactly_the_api_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        data=DataSettings(n_items=7, stores=["CA_1"]),
        database=DatabaseSettings(url="postgresql+psycopg://u:p@host:5432/db"),
        seed=3,
    )
    inherited = {"PATH": "/bin", "DATA__N_ITEMS": "999", "data": "{}", "AUTH__SECRET_KEY": "x"}
    env = child_environment(settings, inherited)

    assert env["PATH"] == "/bin"  # unrelated variables are kept
    assert "DATA__N_ITEMS" not in env  # would otherwise compete with DATA
    assert not any(k.upper().startswith("AUTH") for k in env)  # secrets stay in the API
    monkeypatch.chdir(tmp_path)  # no .env here
    for key in list(os.environ):  # the child sees only what child_environment returns
        monkeypatch.delenv(key)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    assert Settings() == settings.model_copy(update={"auth": AuthSettings()})


def test_retrain_command_runs_the_cli_with_this_interpreter() -> None:
    assert retrain_command() == [sys.executable, "-m", "demand_engine.pipelines.cli", "run-all"]


def test_log_tail(tmp_path: Path) -> None:
    log = tmp_path / "job.log"
    assert log_tail(log) == ""
    log.write_text("\n".join(f"line {i}" for i in range(30)), encoding="utf-8")
    assert log_tail(log, lines=2) == "line 28\nline 29"
