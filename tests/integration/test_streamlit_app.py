"""Run the Streamlit app headlessly against a real pipeline run (streamlit.testing)."""

import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest

from demand_engine.config import get_settings
from demand_engine.optimization.montecarlo import paired_saving
from demand_engine.pipelines.artifacts import RunArtifacts

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

pytestmark = pytest.mark.integration

APP = str(Path(__file__).resolve().parents[2] / "app" / "streamlit_app.py")


@pytest.fixture
def artifacts_env(pipeline_run: RunArtifacts, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("PATHS__ARTIFACTS_DIR", str(pipeline_run.root.parent.parent))
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.mark.usefixtures("artifacts_env")
def test_app_renders_every_tab_without_errors(pipeline_run: RunArtifacts) -> None:
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    assert pipeline_run.run_id in at.caption[0].value
    labels = [m.label for m in at.metric]
    assert "Inventory cost saving" in labels
    assert "Saving vs rule of thumb" in labels  # what-if tab rendered
    headline = pipeline_run.load_json("manifest")["headline"]
    saving = next(m for m in at.metric if m.label == "Inventory cost saving")
    assert saving.value == f"{headline['savings_vs_rule_pct']:.1f}%"


@pytest.mark.usefixtures("artifacts_env")
def test_inventory_tab_shows_both_studies(pipeline_run: RunArtifacts) -> None:
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    subheaders = [s.value for s in at.subheader]
    assert "Replenishment rules" in subheaders
    assert "Robustness: random supplier lead times" in subheaders

    comparison = pipeline_run.load_frame("policy_comparison")
    rules = next(d.value for d in at.dataframe if "ml_saving" in d.value.columns)
    assert list(rules["variant"].unique()) == list(comparison["variant"].unique())
    assert set(rules["policy"]) == {"Moving avg + safety stock", "Forecast-driven (ML)"}
    fd = comparison[comparison["policy"] == "forecast_driven"].set_index("variant")
    ma = comparison[comparison["policy"] == "ma_safety_stock"].set_index("variant")
    shown = rules[rules["ml_saving"] != ""].set_index("variant")["ml_saving"]
    expected = 100 * (ma["total_cost"] - fd["total_cost"]) / ma["total_cost"]
    assert shown.to_dict() == {v: f"{s:.2f}%" for v, s in expected.items()}

    saving = paired_saving(pipeline_run.load_frame("monte_carlo"))
    mean = next(m for m in at.metric if m.label == "Mean ML saving vs moving avg")
    assert mean.value == f"{saving['mean']:.2f}%"
    cheaper = next(m for m in at.metric if m.label == "ML cheaper in")
    assert cheaper.value == f"{100 * saving['share_cheaper']:.1f}% of replays"


def test_inventory_tab_explains_missing_studies(
    pipeline_run: RunArtifacts, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "runs" / pipeline_run.run_id
    shutil.copytree(pipeline_run.root, run_dir)
    for name in ("policy_comparison", "monte_carlo"):
        (run_dir / f"{name}.parquet").unlink()
    monkeypatch.setenv("PATHS__ARTIFACTS_DIR", str(tmp_path))
    get_settings.cache_clear()
    try:
        at = AppTest.from_file(APP, default_timeout=120).run()
    finally:
        get_settings.cache_clear()
    assert not at.exception
    notes = [i.value for i in at.info]
    assert any("no replenishment-rule comparison" in n for n in notes)
    assert any("no Monte Carlo results" in n for n in notes)
    assert "Inventory cost saving" in [m.label for m in at.metric]  # the rest still renders


@pytest.mark.usefixtures("artifacts_env")
def test_what_if_slider_resimulates() -> None:
    at = AppTest.from_file(APP, default_timeout=120).run()
    before = next(m for m in at.metric if m.label == "Forecast-driven fill rate").value
    at.slider[1].set_value(14).run()  # lead time
    assert not at.exception
    after = next(m for m in at.metric if m.label == "Forecast-driven fill rate").value
    assert after != before


def test_app_explains_missing_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATHS__ARTIFACTS_DIR", str(tmp_path))
    get_settings.cache_clear()
    try:
        at = AppTest.from_file(APP, default_timeout=60).run()
    finally:
        get_settings.cache_clear()
    assert not at.exception
    assert "make train" in at.warning[0].value
