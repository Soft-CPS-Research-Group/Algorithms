import json
from types import SimpleNamespace

from algorithms.comparators.hybrid import fallback_action_bindings
from scripts.score_chapter7_reconfiguration import compare_requests, control_coverage, summarize


def event(site, step, operation, kind=None):
    row = {
        "target_member_id": site,
        "time_step": step,
        "operation": operation,
        "id": f"{site}-{step}-{kind}",
    }
    if kind:
        row.update(target_asset_type=kind, target_asset_id=f"{site}-{kind}")
    return row


def request(key, first, stop, deficit, target=0.8):
    return key, {"start": first, "stop": stop, "request": (target,), "deficit": deficit}


def test_events_keep_requested_windows_but_count_requests_once_in_the_total():
    schema = {
        "buildings": {"A": {}, "B": {}, "C": {}, "D": {"chargers": {"D-CH1": {}}}},
        "topology_events": [
            event("A", 0, "remove_asset", "charger"),
            event("A", 6, "add_asset", "charger"),
            event("A", 8, "remove_asset", "pv"),
            event("A", 8, "add_asset", "pv"),
            event("C", 7, "remove_member"),
            event("D", 10, "add_member"),
        ],
    }
    normal_schema = {"buildings": {"A": {}, "B": {}, "C": {}}}
    keys = [(site, "ev", f"{site}-CH1", f"EV-{site}") for site in "ABCD"]
    normal = dict(request(key, 0, 10, 0.0) for key in keys[:3])
    scenario = dict([
        request(keys[0], 0, 10, 1.0),
        request(keys[1], 0, 10, 2.0),
        request(keys[3], 10, 15, 3.0),
    ])
    out = summarize(normal_schema, schema, normal, scenario, window_steps=6, total_steps=90)
    assert out["added_controllable_equipment"] == 2
    assert out["affected_site_services"]["ev"] == {"requests": 2, "observed": 2, "unserved_kwh": 4.0}
    assert out["unchanged_sites"] == ["B"]
    assert out["unchanged_site_intervals"] == [(6, 16)]
    assert out["unchanged_site_services"]["ev"]["additional_unserved_matched_kwh"] == 2.0
    first, second, exit_, admission = out["windows"]
    assert first["stop_step_exclusive"] == 12
    assert first["next_site_change_in_window"] == 8
    assert second["operations"] == ["remove_asset", "add_asset"]
    assert not exit_["in_site_service_total"]
    assert not admission["normal_site_present"]
    assert admission["services"]["ev"]["scenario_only"] == 1
    assert admission["services"]["ev"]["additional_unserved_matched_kwh"] is None


def test_changed_targets_and_unknown_outcomes_are_not_treated_as_paired_deficits():
    first = ("A", "programme", "DISH", "P1")
    second = ("A", "programme", "DISH", "P2")
    normal = dict([request(first, 9, 14, 0.1), request(second, 9, 14, 0.2)])
    changed = dict([request(first, 9, 14, 3.0, target=0.9), request(second, 9, 14, None)])
    row = compare_requests(normal, changed)["programme"]
    assert row["changed_request"] == 1
    assert row["matched"] == 1
    assert row["matched_with_observed_service"] == 0
    assert row["scenario"]["unserved_kwh"] is None
    assert row["additional_unserved_matched_kwh"] is None


def test_fallback_log_distinguishes_uncovered_equipment_from_native_idle_commands(tmp_path):
    assets = [("A", "charger", label) for label in ("CH1", "CH2", "CH3")]
    groups = [
        SimpleNamespace(
            owner_agent_id="A", group_id=f"charge-{label}", group_type="ev_session",
            adapter_target_entity_id=f"A/{label}", module_id="different-compiled-id",
        )
        for _, _, label in assets
    ]
    fallback = fallback_action_bindings(groups, (), ("charge-CH1",))
    assert fallback == [("A", "A/CH1", "electric_vehicle_storage")]
    assert len(fallback_action_bindings(groups, ("A",), ())) == 3

    commands = [
        {"agent_id": "A", "owner_module_id": f"A/{label}",
         "action_name": "electric_vehicle_storage", "requested_value": 0.0}
        for label in ("CH1", "CH2")
    ]
    logfile = tmp_path / "chapter7-actions.jsonl"
    logfile.write_text("".join(json.dumps({
        "episode": 0, "interval": step, "bau_fallback_bindings": fallback,
        "execution": {"time_step": step, "entries": commands},
    }) + "\n" for step in (17, 18)))
    window = {"added_equipment": assets, "event_ids": ["new"], "start_step": 17,
              "stop_step_exclusive": 19, "next_site_change_in_window": None}
    out = control_coverage([window], logfile)
    assert out["added"] == 3 and out["confirmed_bau_only"] == 1
    assert out["bau_only"] is None and out["unverified"] == 1
    assert [row["status"] for row in out["equipment"]] == ["bau_only", "policy", "unverified"]
