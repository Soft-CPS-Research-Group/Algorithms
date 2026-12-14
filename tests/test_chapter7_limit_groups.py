import json

import pandas as pd
import pytest

from scripts.score_chapter7_limit_profiles import group_scores, restricted_groups


def test_restricted_sites_come_from_registry_and_are_unique(tmp_path):
    schema = tmp_path / "schema.json"
    sites = [f"s{i}" for i in range(30)]
    schema.write_text(json.dumps({"buildings": dict.fromkeys(sites)}))
    registry = tmp_path / "events/restricted_limits.csv"
    registry.parent.mkdir()
    rows = [f"{site},{2 if i < 13 else 1}" for i, site in enumerate(sites[:18])]
    registry.write_text("site_id,action_groups\n" + "\n".join(rows))
    groups = restricted_groups(schema)
    assert set(groups["restricted"]) == set(sites[:18])
    assert set(groups["multiple_action_groups"]) == set(sites[:13])
    registry.write_text(registry.read_text().replace("s17,1", "s16,1"))
    with pytest.raises(ValueError, match="18 restricted"):
        restricted_groups(schema)


def test_group_cost_uses_session_price_and_reconciles_every_site():
    fields = {
        "cost_community_market_settled_total_eur": [12, 8, 3],
        "ev_departure_audit_min_acceptable_feasible_service_met_count": [1, 0, 0],
        "ev_departure_audit_min_acceptable_feasible_service_observed_count": [1, 1, 0],
        "deferrable_appliance_audit_completed_count": [2, 0, 1],
        "deferrable_appliance_audit_offered_count": [2, 1, 1],
        "electrical_service_phase_requested_pressure_energy_total_kwh": [1, 2, 5],
        "electrical_service_phase_violations_energy_total_kwh": [0, 1, 0],
    }
    kpis = pd.DataFrame.from_dict({"building_" + k: v for k, v in fields.items()},
                                  orient="index", columns=["A", "B", "C"])
    kpis["District"] = float("nan")
    sessions = [
        {"site": "A", "stop": 17, "deficit_kwh": 1.0, "deficit_eur": 0.1},
        {"site": "B", "stop": 48, "deficit_kwh": 1.0, "deficit_eur": 0.4},
        {"site": "B", "stop": None, "deficit_kwh": None, "deficit_eur": None},
    ]
    summary = {
        "ev_min": [1, 2], "cycles": [3, 4], "billed_eur": 23, "equal_service_eur": 23.5,
        "requested_phase_kwh": 8, "applied_phase_kwh": 1, "ev_deficit_eur": 0.5, "ev_deficit_kwh": 2,
    }
    groups = {"restricted": ["A", "B"], "multiple_action_groups": ["B"]}
    result = group_scores(kpis, groups, sessions, summary)
    assert result["restricted"]["equal_service_eur"] == 20.5
    assert result["multiple_action_groups"]["equal_service_eur"] == 8.4
    assert result["restricted"]["cycles"] == [2, 3]
    assert result["multiple_action_groups"]["ev_min"] == [0, 1]
    assert result["restricted"]["requested_phase_kwh"] == 3
    with pytest.raises(ValueError, match="reconcile"):
        group_scores(kpis, groups, sessions, {**summary, "billed_eur": 22})
    kpis.loc["building_cost_community_market_settled_total_eur", "C"] = float("nan")
    with pytest.raises(ValueError, match="Incomplete"):
        group_scores(kpis, groups, sessions, summary)
