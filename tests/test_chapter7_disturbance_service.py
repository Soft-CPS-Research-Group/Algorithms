import numpy as np

from scripts.score_chapter7_disturbance_service import correction_holds, pair, recovery

SITE = "A"
KEY = SITE, "ev", "charger", "session"
EVENT = {
    "cause_id": "fault", "channel": "data", "sites": [SITE], "start_step": 1,
    "clearance_step": 2, "stop_step_exclusive": 8, "service_at_risk_kwh": 3.0,
}


def test_sustained_recovery_waits_for_backlog_after_corrections_match():
    normal = {KEY: {"start": 0, "stop": 6, "request": ("EV", 0.8, 40), "deficit": 0, "missed": False}}
    base = np.array([0, 0, 2, 2, 2, 3])
    fault = np.array([0, 0, 1, 2, 2, 3])
    outcome = pair(normal, normal, EVENT, 8)
    trace = {SITE: np.ones(8, dtype=np.int8)}
    result = recovery(
        normal, normal, EVENT, 8, outcome, correction_holds(trace, trace, EVENT, 8),
        (lambda _: base, lambda _: fault, np.arange(10.0, 18.0)),
    )
    assert result["status"] == "confirmed"
    assert result["hold_start_step"] == 3
    assert result["recovery_minutes"] == 15
    assert result["holding_peak_kw"] == 16


def test_a_missed_commitment_rules_out_a_hold_even_after_the_request_closes():
    row = {"start": 0, "stop": 2, "request": ("EV", 0.8, 40), "deficit": 0, "missed": False}
    normal = {KEY: row}
    disturbed = {KEY: {**row, "deficit": 3.0, "missed": True}}
    outcome = pair(normal, disturbed, EVENT, 8)
    result = recovery(normal, disturbed, EVENT, 8, outcome, ([2, 3, 4], []), None)
    assert outcome["additional_unserved_kwh"] == 3.0
    assert result["status"] == "unresolved"
    assert result["missed_commitments"] == [KEY]


def test_earlier_missing_correction_prevents_an_exact_first_hold_time():
    base = {SITE: np.ones(8, dtype=np.int8)}
    fault = {SITE: np.array([1, 1, -1, 1, 1, 1, 1, 1], dtype=np.int8)}
    outcome = pair({}, {}, EVENT, 8)
    result = recovery(
        {}, {}, EVENT, 8, outcome, correction_holds(base, fault, EVENT, 8),
        (None, None, np.arange(8.0)),
    )
    assert result["status"] == "confirmed"
    assert result["first_verified_hold_step"] == 3
    assert result["recovery_minutes"] is None


def test_correction_rate_requires_decision_opportunities():
    no_equipment = {SITE: np.zeros(8, dtype=np.int8)}
    candidates = correction_holds(no_equipment, no_equipment, EVENT, 8)
    assert candidates == ([], [2, 3, 4])
    outcome = pair({}, {}, EVENT, 8)
    result = recovery({}, {}, EVENT, 8, outcome, candidates, None)
    assert result["status"] == "unverified"


def test_request_missing_from_both_runs_stays_in_the_published_cohort():
    published = {KEY: {"start": 0, "stop": 6, "energy": 3.0}}
    outcome = pair({}, {}, EVENT, 8, published=published)
    assert outcome["unresolved_requests"] == [KEY]
    assert outcome["additional_unserved_kwh"] is None
