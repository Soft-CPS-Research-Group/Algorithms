import pandas as pd

from scripts.score_chapter7_transfer import measured_charging_requests, member_intervals


def test_member_intervals_change_at_the_declared_interval():
    schema = {
        "dataset_id": "stage6_probe",
        "buildings": {"A": {}, "B": {}, "C": {"include": False}},
        "topology_events": [
            {"id": "join", "time_step": 2, "operation": "add_member", "target_member_id": "C"},
            {"id": "leave", "time_step": 3, "operation": "remove_member", "target_member_id": "B"},
            {"id": "later", "time_step": 5, "operation": "remove_member", "target_member_id": "C"},
        ],
    }
    assert member_intervals(schema, 5) == 11


def test_only_positive_completed_charging_requests_contribute():
    catalogue = pd.DataFrame([
        ("A", "A-CH1", "r1", 10, 0.8, 0.3, False),
        ("A", "A-CH1", "r2", 16, 0.5, 0.6, False),
        ("A", "A-CH1", "open", 23, 0.9, 0.1, True),
    ], columns=[
        "site_id", "charger_id", "session_id", "departure_time_step",
        "target_soc", "arrival_soc_reference", "right_censored",
    ])
    rows = [
        {"site": "A", "charger": "A-CH1", "session": session, "stop": stop,
         "target_soc": target, "deficit_kwh": deficit}
        for session, stop, target, deficit in (
            ("r1", 10, 0.8, 0.4), ("r2", 16, 0.5, 0.2), ("open", None, None, None),
        )
    ]
    assert measured_charging_requests(catalogue, rows) == (1, 0.4)
