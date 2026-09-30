from pathlib import Path

from state_est.evaluate import DEFAULT_SCENARIOS, trace_scenario
from state_est.plotting import plot_trace

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def test_plot_writes_a_png_for_a_scenario_with_faults(tmp_path: Path):
    scenario = next(s for s in DEFAULT_SCENARIOS if s.name == "orbit_all_faults")
    target = tmp_path / "nested" / "plot.png"
    plot_trace(scenario.name, trace_scenario(scenario), target)
    data = target.read_bytes()
    assert data.startswith(PNG_SIGNATURE)
    assert len(data) > 10_000


def test_plot_handles_a_trace_without_any_measurement(tmp_path: Path):
    scenario = DEFAULT_SCENARIOS[0]
    records = trace_scenario(scenario)[:0]
    plot_trace("empty", records, tmp_path / "empty.png")
    assert (tmp_path / "empty.png").exists()
