import json

import pytest

from scripts import score_chapter7_ladder as ladder
from scripts.score_chapter7_annual import validate_episode
from scripts.score_chapter7_ladder import losses_by_request


def test_annual_exports_are_readable_but_versions_are_not_interchangeable():
    current = dict(
        simulator_version="3.2.1", physics_version=2, completed_intervals=35040,
        seconds_per_time_step=900, episode_start_time_step=0, random_seed=1,
        community_market={}, data_files_sha256={}, effective_schema={},
    )
    validate_episode(current, 35040, "annual")
    for version in ("3.0.2", "3.2.0"):
        previous = dict(current, simulator_version=version)
        validate_episode(previous, 35040, "annual")
        assert ladder.physical_scenario(current) != ladder.physical_scenario(previous)
    for change in (
        dict(simulator_version="3.1.0"), dict(physics_version=3),
        dict(completed_intervals=35039), dict(seconds_per_time_step=60),
        dict(episode_start_time_step=1),
    ):
        with pytest.raises(ValueError, match="Unexpected episode"):
            validate_episode(current | change, 35040, "annual")


def test_lower_net_deficit_does_not_hide_a_newly_missed_departure():
    first = ("site", "ev", "charger", "first")
    second = ("site", "ev", "charger", "second")
    opening = ("site", "ev", "charger", "pending")
    request = {"start": 0, "stop": 8, "request": ("car", 0.8, 24.0)}
    reference = {
        first: {**request, "deficit": 0.1, "missed": False},
        second: {**request, "deficit": 5.0, "missed": True},
        opening: {**request, "stop": None, "deficit": None, "missed": None},
    }
    controller = {
        first: {**request, "deficit": 2.0, "missed": True},
        second: {**request, "deficit": 0.0, "missed": False},
        opening: dict(reference[opening]),
    }
    result = losses_by_request(reference, controller)["ev"]
    assert result["added_deficit_kwh"] == pytest.approx(-3.1)
    assert result["sum_of_higher_deficits_kwh"] == pytest.approx(1.9)
    assert result["requests_with_higher_deficit"] == 1
    assert result["newly_missed"] == result["newly_met"] == 1
    assert result["unresolved_requests"] == 1
    assert result["different_observation_coverage"] == 0


def test_service_comparison_rejects_a_changed_request_window():
    key = ("site", "programme", "appliance", "cycle")
    row = {"start": 0, "stop": 12, "request": (1.0,), "deficit": 0.0, "missed": False}
    with pytest.raises(ValueError, match="service window changed"):
        losses_by_request({key: row}, {key: {**row, "stop": 11}})


def test_mpc_uses_each_paired_controllers_own_peak_and_service(tmp_path, monkeypatch):
    schema = tmp_path / "schema.json"
    schema.write_text(json.dumps({"dataset_id": "stage1_normal"}))
    key = ("site", "ev", "charger", "first")
    request = {"start": 0, "stop": 4, "request": ("car", 0.8, 24.0)}
    fixtures = {"BAU": (10.0, 5.0, True), "Community": (7.0, 3.0, False), "MPC": (8.0, 4.0, False)}

    def load(results, _schema, **_options):
        cost, peak, missed = fixtures[results.name]
        return ({"equal_service_eur": cost, "billed_eur": cost, "peak_kw": peak, "applied_phase_kwh": 0.0},
                {key: {**request, "deficit": 2.0 if missed else 0.0, "missed": missed}})

    monkeypatch.setattr(ladder, "load_run", load)
    monkeypatch.setattr(ladder, "run_status", lambda path: "pending" if path.name == "MILP" else "completed")
    monkeypatch.setattr(ladder, "native_manifest", lambda _: None)
    monkeypatch.setattr(ladder, "physical_scenario", lambda _: True)
    alternatives = [(name, tmp_path / name) for name in ("Community", "MPC", "MILP")]

    community, mpc, milp = ladder.compare_ladder(tmp_path / "BAU", alternatives, schema, focus="MPC")["controllers"]
    assert mpc["peak_not_higher"] and mpc["observed_commitments_preserved"]
    assert mpc["equal_service_saving_eur"] == 2.0
    assert mpc["matched"]["ev"]["newly_met"] == 1
    assert community["status"] == "completed" and milp["status"] == "pending"
    assert mpc["relative_to"].keys() == {"Community"}
    peer = mpc["relative_to"]["Community"]
    assert peer["equal_service_saving_eur"] == -1.0
    assert peer["peak_change_kw"] == 1.0 and not peer["peak_not_higher"]
    assert peer["matched"]["ev"]["newly_met"] == 0
