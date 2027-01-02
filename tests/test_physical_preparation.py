"""Regression cases for per-frame limits and calibrated forecast inputs."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from algorithms.ti_marl.contracts.models import LocalConstraint
from algorithms.ti_marl.runtime import forecasts
from algorithms.ti_marl.runtime.reservation_inputs import read_site_inputs
from algorithms.ti_marl.runtime.reservation_solver import LinearModel
from tests.test_ti_marl_policy_runtime import compile_snapshot


def test_private_bound_updates_do_not_change_evidence_or_round_new_bounds():
    model = LinearModel(5)
    col = model.var(0.0, 1.0)
    model.row({col: 2.0}, hi=1.5)
    snapshot = model.verification_problem()
    model.bound(col, 0.6, 0.7)
    assert not model.verify(np.array([0.5]))
    assert snapshot.verify(np.array([0.5]))
    assert model.verify(np.array([0.65]))
    model.bound(col, 0.0, 1.0)
    assert not model.verify(np.array([0.9]))
    assert model.verify(np.array([0.5]))
    model.bound(col, np.longdouble("0.20000000000000001"), np.longdouble("0.75"))
    assert model.verification_problem().bounds.dtype == np.longdouble
    model.bound(col, 0, 1)
    assert model.verification_problem().bounds.dtype == np.asarray([(0, 1)]).dtype
    assert model.verify(np.array([0.75]))


def test_index_is_local_ordered_and_rebuilt_on_snapshot_replacement(tmp_path):
    _, snapshot = compile_snapshot(tmp_path)
    one, two = snapshot.agent_ids
    first = LocalConstraint("a", one, "group_import_limit_kw", upper_bound=2.5)
    second = replace(first, constraint_id="b", owner_agent_id=two)
    third = replace(first, constraint_id="c", active=False)
    base = replace(snapshot, constraints=(third, second, first))
    frame = replace(base)
    before = frame.snapshot_hash
    assert frame.constraints_for(one) == (third, first)
    assert frame.constraints_for("absent") == ()
    assert replace(frame).snapshot_hash == before
    following = replace(frame, constraints=(second, replace(third, active=True)))
    assert following.constraints_for(one) == (replace(third, active=True),)
    assert frame.constraints_for(one) == (third, first)
    assert frame.constraints_for(two) == (second,)


def test_live_envelope_has_priority_only_when_not_explicit(tmp_path):
    _, snapshot = compile_snapshot(tmp_path)
    site = snapshot.agent_ids[0]
    limit = LocalConstraint("a", site, "charging_headroom_kw", upper_bound=2.0)
    reading = replace(
        snapshot.parts_for(site)[0],
        semantic_type="reservation_headroom",
        observation_id="a",
        values=(0.5,),
        unit="kW",
        valid=True,
    )
    frame = forecasts.OperatingSnapshot(
        **vars(
            replace(snapshot, constraints=(limit,), action_groups=(), observation_parts=(reading,))
        ),
        reservation_envelopes={"a": (1.0,)},
    )
    assert read_site_inputs(frame, site, 900, 0.05).limits[0].future_kw == (0.5,)
    assert read_site_inputs(frame, site, 900, 0.05, {"a": (2.0,)}).limits[0].future_kw == (2.0,)
    assert frame.reservation_envelopes == {"a": (1.0,)}


def test_frozen_policy_does_not_inherit_measurements_or_sign_from_physics():
    physical = np.array([[0.0, 3.0, 2.0], [1.0, 1.0, 1.0]])
    policy = physical.copy()
    policy[0, 0] = -0.0
    values, visible = forecasts._freeze_views(physical, policy)
    assert not np.signbit(values[0][0]) and np.signbit(visible[0][0])
    assert visible[1] is values[1] and visible[0] is not values[0]
    policy[0, 1] = 0.0
    assert forecasts._freeze_views(physical, policy)[1][0][1] == 0.0
    values, visible = forecasts._freeze_views(physical, physical.copy())
    physical.fill(0.0)
    assert visible == values == ((0.0, 3.0, 2.0), (1.0, 1.0, 1.0))


@pytest.mark.parametrize("share", [0.0, 0.25, 1.0, None])
@pytest.mark.parametrize("flags", [(1, 2, 1, 1), (0, 1, 1, 3)])
def test_net_envelopes_match_general_calculation(monkeypatch, share, flags):
    rows = ((0.1,) * 4, (0.0, -0.0, 2.0, 0.23), (1.0, 0.0, -1.0, 0.78))
    curve = forecasts.SiteOutlook("a", rows, (flags,) * 3, calibration_error_kw=(0.11, 0.34))
    spec = {
        "grid_import": {"max": 7.0},
        "grid_export": {"max": 4.0},
        "phase_import": {"max": {"L1": 1.5}},
        "phase_export": {"max": {"L1": 0.0}},
        "background_phase_weights": {"L1": share},
    }
    registry = SimpleNamespace(for_agent=lambda site: SimpleNamespace(constraints=spec))
    limits = tuple(
        LocalConstraint("a:" + key, "a", key.replace("L1_", ""))
        for key in forecasts.ELECTRICAL_BOUNDARIES[:4]
    )
    snap = SimpleNamespace(
        outlooks=(curve,), observation_parts=(), constraints=limits, parts_for=lambda site: ()
    )
    actual = forecasts.reservation_envelopes(snap, registry, 0.2)
    monkeypatch.setattr(forecasts, "_calibrated_net_curve", lambda *_: None)
    reference = forecasts.reservation_envelopes(snap, registry, 0.2)
    assert list(actual) == list(reference) and len(actual) == 4
    for key in reference:
        assert np.asarray(actual[key]).tobytes() == np.asarray(reference[key]).tobytes()


@pytest.mark.parametrize("lag", [0, 1, None])
@pytest.mark.parametrize("seconds", [60, 900])
def test_history_slots_keep_late_readings_per_site_and_channel(lag, seconds):
    feed = forecasts.ForecastInputs(seconds)
    shared = {}
    block = forecasts.HORIZON + 1
    now = block * forecasts.BLOCK_SECONDS
    load = {1: {"b": (9.0, 3)}, 2: {"c": (-0.0, 1)}}
    solar = {1: {"c": (10.0, 2)}, 2: {"b": (6.0, 2)}}
    # The first site has no reading. The next one can append a missing
    # bucket. A third site then adds a reading to that same live bucket.
    for i, site in enumerate(("a", "b", "c")):
        obs = {"non_shiftable_load": i * 0.25, "pv_power_kw": i * 2.0} if i else {}
        values, quality, _ = feed._causal_points(
            site, obs, {}, load, solar, block, now, True, lag, lag, history_slots=shared
        )
        for channel, history, raw in ((1, load, i * 900 / seconds), (2, solar, i * 2.0)):
            expected = np.full(forecasts.HORIZON, raw, dtype=float)
            flags = np.full(forecasts.HORIZON, forecasts.PERSISTENCE if i else forecasts.MISSING)
            if lag is not None:
                for slot in range(0 if lag else 1, forecasts.HORIZON):
                    item = history.get(block + slot - forecasts.HORIZON, {}).get(site)
                    if item:
                        expected[slot] = item[0] / item[1]
                        flags[slot] = forecasts.ESTIMATED
            assert values[channel].tobytes() == expected.tobytes()
            np.testing.assert_array_equal(quality[channel], flags)


def test_envelopes_read_meters_only_for_unresolved_ratings(monkeypatch):
    from algorithms.ti_marl.runtime import reservation_inputs

    rows = ((0.1,), (2.0,), (0.0,))
    curves = tuple(
        forecasts.SiteOutlook(site, rows, ((1,),) * 3, calibration_error_kw=(0.0, 0.0))
        for site in ("a", "b", "c")
    )
    limits = (
        LocalConstraint("a:grid", "a", "charging_headroom_kw", nameplate_kw=8.0,
                        rating_source="typed_interface"),
        LocalConstraint("a:present", "a", "export_headroom_kw",
                        rating_source="current_available_grid_power"),
        LocalConstraint("b:in", "b", "charging_headroom_kw"),
        LocalConstraint("b:out", "b", "export_headroom_kw"),
    )
    snap = SimpleNamespace(outlooks=curves, observation_parts=(), constraints=limits)
    registry = SimpleNamespace(for_agent=lambda site: SimpleNamespace(constraints={}))
    calls = []

    def readings(snapshot, site):
        calls.append(site)
        return {"self": {"net_power_kw": 1.0, "building_import_headroom_kw": 4.0,
                         "building_export_headroom_kw": 3.0}}

    monkeypatch.setattr(reservation_inputs, "_parts_by_sensor", readings)
    expected = {"a:grid": (6.0,), "b:in": (3.0,), "b:out": (4.0,)}
    for _ in range(2):
        assert forecasts.reservation_envelopes(snap, registry, None) == expected
    assert calls == ["b", "b"]
