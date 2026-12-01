"""Current runtime KPIs remain collectable through CSV-only orchestrators."""

import pytest

from scripts.collect_remote_results import _matrix_csv, _parse_kpi_matrix, _runtime_kpi_matrix


def test_runtime_kpis_round_trip_without_recomputing_values_or_invalid_cells():
    payload = {
        "schema_version": "algorithms.kpis.v1",
        "eligible_for_scorecard": True,
        "metrics": [
            {
                "name": "district_cost_community_market_settled_total_eur",
                "entity": "District",
                "value": 48.425029061473175,
                "valid": True,
            },
            {"name": "battery_ratio", "entity": "Member_001", "value": 0.3, "valid": False},
            {"name": "battery_ratio", "entity": "Member_002", "value": 0.0, "valid": True},
        ],
    }
    matrix = _runtime_kpi_matrix(payload)
    restored = _parse_kpi_matrix(_matrix_csv(matrix))
    assert (
        restored["district_cost_community_market_settled_total_eur"]["District"]
        == 48.425029061473175
    )
    assert restored["battery_ratio"]["Member_001"] is None
    assert restored["battery_ratio"]["Member_002"] == 0.0


@pytest.mark.parametrize(
    "extra",
    [
        {"schema_version": "unknown"},
        {"eligible_for_scorecard": False},
    ],
)
def test_collection_refuses_unqualified_runtime_kpis(extra):
    with pytest.raises(ValueError):
        _runtime_kpi_matrix(
            {
                "schema_version": "algorithms.kpis.v1",
                "eligible_for_scorecard": True,
                "metrics": [],
                **extra,
            }
        )


@pytest.mark.parametrize(
    "result, has_scorecard, expected_cost, reads_csv",
    [
        ({"status": "completed", "kpis": {"path": "results/kpis.json"}}, True, 25.0, False),
        ({"status": "pending"}, True, 25.0, False),
        ({"status": "pending"}, False, None, False),
        ({"status": "completed", "kpis": {"path": "results/kpis.json"}}, False, None, False),
        ({"status": "completed"}, False, 99999.0, True),
    ],
)
def test_collect_one_respects_scored_window_and_legacy_csv(
    monkeypatch, tmp_path, result, has_scorecard, expected_cost, reads_csv
):
    from urllib.error import HTTPError
    from scripts import collect_remote_results as collector

    read_paths = []
    source = "simulation_data/exported_kpis.csv"

    def request_json(_base_url, path, *, payload=None, **_kwargs):
        if path.startswith("/result/"):
            return {**result, "kpi_source": source}
        if path.startswith("/status/"):
            return {"status": "finished"}
        if path == "/simulation-data/index":
            return {"session": "default", "files": ["exported_kpis.csv"]}
        if path == "/simulation-data/file":
            assert payload["relative_path"] == "results/kpis.json"
            if not has_scorecard:
                raise HTTPError(path, 404, "missing scorecard", {}, None)
            return {
                "schema_version": "algorithms.kpis.v1",
                "eligible_for_scorecard": True,
                "scoring_window": {"start_step": 96, "end_step_exclusive": 768},
                "metrics": [{
                    "name": "district_comparison_week_billed_eur",
                    "entity": "District",
                    "value": 25.0,
                    "valid": True,
                }],
            }
        return {}

    def request_text(_base_url, path, *, payload=None, **_kwargs):
        if path == "/simulation-data/file":
            read_paths.append(payload["relative_path"])
            if payload["relative_path"] == "exported_kpis.csv":
                return "KPI,District\ndistrict_cost_total_control_eur,99999\n"
        return ""

    monkeypatch.setattr(collector, "_request_json", request_json)
    monkeypatch.setattr(collector, "_request_text", request_text)
    row = collector._collect_one("http://mock", "job", tmp_path, 10, 1)
    assert row["community_cost_eur"] == expected_cost
    assert ("exported_kpis.csv" in read_paths) == reads_csv
    if has_scorecard:
        assert row["kpi_source"] == "comparison_week"
        assert row["kpi_file"] == "results/kpis.json"
    if expected_cost is None:
        assert "runtime_kpis" in row["errors"]
