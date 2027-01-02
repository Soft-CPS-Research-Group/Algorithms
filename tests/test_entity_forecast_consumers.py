"""Contracts between entity windows, the typed policies and the MPC input boundary."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from algorithms.comparators.rule_inputs import RuleInputs
from algorithms.configuration.forecasts import forecast_requests
from algorithms.configuration.project import validate_config
from algorithms.runtime.entity_forecasts import deliver_forecasts, entity_deliveries
from algorithms.ti_marl.agent import TIMARL
from algorithms.ti_marl.runtime.forecasts import ESTIMATED, PUBLISHED, ForecastInputs
from tests.test_ti_marl_policy_runtime import agent_config, attach_agent, compile_snapshot
from tests.ti_marl_fixtures import SIGNALS, entity_payload, with_series

TEMPLATES = Path(__file__).parents[1] / "configs/templates"
RECIPES = sorted(TEMPLATES.glob("comparators/*.yaml")) + sorted(TEMPLATES.glob("rl/ti_marl*.yaml"))


@pytest.mark.parametrize("seconds", [900, 300])
def test_received_gaps_cannot_be_filled_from_a_clean_scalar(tmp_path, seconds):
    from algorithms.ti_marl.runtime.forecasts import MISSING

    sites = ("Building_1",)
    _, base = compile_snapshot(tmp_path, buildings=sites)
    payload = with_series(entity_payload(sites), sites, hours=2)
    payload["meta"]["seconds_per_time_step"] = seconds
    payload["meta"]["forecast_observations"].update(
        hours=8 * seconds / 3600,
        disturbances_applied=True,
    )
    signal = payload["forecasts"]
    signal["valid"]["price_per_kwh"][0, 900 // seconds : 1800 // seconds] = 0
    rows = entity_deliveries(payload, sites, 0, seconds)
    curve = ForecastInputs(seconds).snapshot(base, {}, 0, entity_windows=rows).outlooks[0]
    assert curve.quality[0][1] == curve.policy_quality[0][1] == MISSING
    assert curve.values[0][1] == curve.policy_values[0][1] == 0
    assert curve.quality[1][1] != MISSING
    assert curve.quality[0][0] != MISSING
    assert (
        curve.values[0][8:]
        == ForecastInputs(seconds).snapshot(base, {}, 0).outlooks[0].values[0][8:]
    )


@pytest.mark.parametrize("recipe", RECIPES, ids=lambda p: p.stem)
def test_nominal_recipes_request_bounded_native_series(recipe):
    config = validate_config(yaml.safe_load(recipe.read_text())).to_dict()
    (stage,) = config["pipeline"]
    request = forecast_requests([stage])[0, 0]
    assert set(request.signals) == set(SIGNALS)
    assert request.hours == 24
    assert (request.method == "actual_future") == (recipe.stem == "local-mpc-perfect-forecast")
    assert not stage["hyperparameters"].get("issued_forecasts_path")
    assert not config["tracking"]["action_audit"].get("issued_forecasts_path")


@pytest.mark.parametrize(
    "recipe", ["comparators/local-rbc", "rl/ti_marl_core30", "comparators/local-mpc"]
)
def test_perfect_information_cannot_enter_nominal_policy(recipe):
    cfg = yaml.safe_load((TEMPLATES / (recipe + ".yaml")).read_text())
    cfg["pipeline"][0]["forecast_observations"]["method"] = "actual_future"
    with pytest.raises(ValueError, match="causal|daily_persistence"):
        validate_config(cfg)


def test_ti_marl_consumes_both_clocks_in_attached_order(tmp_path):
    sites = ("Building_1", "Building_2")
    cfg = agent_config(tmp_path)
    cfg["algorithm"]["hyperparameters"]["method_variant"] = "V5-Choice-Critic"
    agent = TIMARL(cfg)
    attach_agent(agent, sites)
    agent.on_episode_start(episode=0, training=False)
    template = yaml.safe_load((TEMPLATES / "rl/ti_marl_core30.yaml").read_text())
    requests = forecast_requests(template["pipeline"])
    current = with_series(entity_payload(sites), sites)
    following = with_series(entity_payload(sites, time_step=1), sites, step=1)
    info = {"episode_start_time_step": 30}
    deliver_forecasts(agent, requests, current, info)
    assert agent.archive is None
    assert agent._current_snapshot.clock_seconds == 30 * 900
    for i, curve in enumerate(agent._current_snapshot.outlooks):
        assert curve.site == sites[i]
        assert curve.policy_quality[0][:3] == (PUBLISHED, PUBLISHED, ESTIMATED)
        assert curve.delivery_timings == ((27000, 27000, 900),)
        for j, key in enumerate(SIGNALS):
            np.testing.assert_array_equal(curve.values[j], current["forecasts"][key][i])
        # The thesis RBC reads the same per-site policy horizon, starting at t+1.
        np.testing.assert_allclose(
            RuleInputs.curves(curve)[0], current["forecasts"]["price_per_kwh"][i, 1:]
        )
    agent.predict([np.zeros(1)] * len(sites), deterministic=True)
    deliver_forecasts(agent, requests, current, info, successor=following)
    assert agent._next_snapshot.clock_seconds == 31 * 900
    assert agent._current_snapshot.outlooks[0].policy_values[0][0] == 1
    assert agent._next_snapshot.outlooks[0].policy_values[0][0] == 2


def test_window_masks_local_permissions_and_issued_priority(tmp_path):
    sites = ("Building_1",)
    _, base = compile_snapshot(tmp_path, buildings=sites)
    payload = with_series(entity_payload(sites), sites, hours=2)
    s = payload["forecasts"]
    s["valid"]["price_per_kwh"][0, 1] = 0
    s["price_per_kwh"][0, 1] = 9999
    rows = entity_deliveries(payload, sites, 0, 900)
    assert rows[sites[0]]["price_eur_per_kwh"][1] is None
    assert not rows[sites[0]]["published_price"][1]
    normal = ForecastInputs(900).snapshot(base, {}, 0).outlooks[0]
    curve = (
        ForecastInputs(900)
        .snapshot(base, {}, 0, entity_windows=rows, native_policy_price_only=True)
        .outlooks[0]
    )
    assert curve.values[0][1] == normal.values[0][1]
    assert curve.values[0][8:] == normal.values[0][8:]
    assert curve.values[1][1] == pytest.approx(2.01)
    assert curve.policy_values[1] != curve.values[1]
    assert not any(curve.delivery_source_ids[1])
    record = {**rows[sites[0]], "price_eur_per_kwh": [0.01] * 8}
    result = ForecastInputs(900).snapshot(base, {sites[0]: record}, 0, entity_windows=rows)
    assert result.outlooks[0].values[0][0] == 0.01
    with pytest.raises(ValueError, match="active buildings"):
        entity_deliveries(payload, (*sites, "new"), 0, 900)


def test_same_observations_preserve_typed_inputs_and_pre_episode_calibration(tmp_path):
    sites = ("Building_1",)
    _, base = compile_snapshot(tmp_path, buildings=sites)
    source = next(part for part in base.parts_for(sites[0]) if part.sensor_type == "building_meter")
    pv = replace(source, observation_id="pv_power_kw", part_id="pv", policy_input=True, valid=True)
    base = replace(base, observation_parts=(*base.observation_parts, pv))
    payload = with_series(entity_payload(sites), sites)
    rows = entity_deliveries(payload, sites, 0, 900)
    old = ForecastInputs(900).snapshot(base, rows, 0)
    new = ForecastInputs(900).snapshot(base, {}, 0, entity_windows=rows)
    assert new.outlooks == old.outlooks
    warm = ForecastInputs(900, initial_demand_kw={sites[0]: [8] * 96})
    calibrated = warm.snapshot(
        base, {}, 0, load_lag_steps=1, native_margins={sites[0]: (0.25, 0.5)}, entity_windows=rows
    )
    assert calibrated.outlooks[0].values[1][0] == 8
    assert calibrated.outlooks[0].calibration_error_kw == (0.25, 0.5)


@pytest.mark.parametrize(
    "hours,seconds,disturbed", [(24, 900, False), (24, 900, True), (2, 900, False), (2, 300, True)]
)
def test_comparator_forecasts_preserve_all_deliveries(tmp_path, hours, seconds, disturbed):
    from algorithms.comparators.forecast_inputs import ComparatorForecastInputs

    sites = ("Building_1", "Building_2")
    _, base = compile_snapshot(tmp_path, buildings=sites)
    # Retain physical access but withhold one site's policy channel.
    base = replace(
        base,
        observation_parts=tuple(
            replace(p, policy_input=False)
            if p.owner_agent_id == sites[0] and p.observation_id == "non_shiftable_load"
            else p
            for p in base.observation_parts
        ),
    )
    settings = {"initial_demand_kw": {sites[1]: [8.0] * 96}} if seconds == 900 else {}
    reference, direct = [
        cls(seconds, **settings) for cls in (ForecastInputs, ComparatorForecastInputs)
    ]
    for step in (0, 1, 1, 2):
        payload = with_series(entity_payload(sites), sites, hours=hours, seconds=seconds, step=step)
        payload["meta"]["forecast_observations"]["disturbances_applied"] = disturbed
        forecasts = payload["forecasts"]
        forecasts["valid"]["price_per_kwh"][0, 1] = 0
        forecasts["valid"]["solar_kw"][1, 2:4] = 0
        forecasts["price_per_kwh"][1, 0] = -0.0
        rows = entity_deliveries(payload, sites, step * seconds, seconds)
        expected, actual = [
            src.snapshot(base, {}, step * seconds, entity_windows=rows, load_lag_steps=1)
            for src in (reference, direct)
        ]
        assert actual == expected
        for a, b in zip(actual.outlooks, expected.outlooks, strict=True):
            for field in ("values", "policy_values"):
                assert (
                    np.asarray(getattr(a, field)).tobytes()
                    == np.asarray(getattr(b, field)).tobytes()
                )
        assert reference.history == direct.history
        assert reference.policy_history == direct.policy_history


def test_comparator_forecasts_preserve_native_origins_and_restrictions():
    from algorithms.comparators.forecast_inputs import ComparatorForecastInputs

    sites = ("Building_1",)
    payload = with_series(entity_payload(sites), sites)
    payload["forecasts"]["valid"]["solar_kw"][0, 5] = 0
    record = entity_deliveries(payload, sites, 900, 900)[sites[0]]

    def project(cls):
        def view():
            return (
                np.zeros((3, 96)),
                np.zeros((3, 96), dtype=np.int8),
                {(i, j): "native" for i in range(3) for j in range(8)},
            )

        physical, policy = view(), view()
        clock, ids = cls._overlay(
            record, 900, 1, physical, policy, visible={0, 2}, restricted={(0, 1)}, startup=4
        )
        return (
            clock,
            ids.tobytes(),
            [(x.tobytes(), q.tobytes(), n) for x, q, n in (physical, policy)],
        )

    assert project(ForecastInputs) == project(ComparatorForecastInputs)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1.0])
def test_fast_projection_still_rejects_bad_physical_deliveries(tmp_path, bad):
    from algorithms.comparators.forecast_inputs import ComparatorForecastInputs

    sites = ("Building_1",)
    _, base = compile_snapshot(tmp_path, buildings=sites)
    rows = entity_deliveries(with_series(entity_payload(sites), sites), sites, 0, 900)
    rows[sites[0]]["solar_kw"][2] = bad
    with pytest.raises(ValueError, match="Invalid forecast for solar_kw"):
        ComparatorForecastInputs(900).snapshot(base, {}, 0, entity_windows=rows)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_aligned_entity_arrays_preserve_masks_clocks_and_site_order(tmp_path, dtype):
    from algorithms.runtime.entity_forecasts import AlignedDelivery

    sites = ("Building_2", "Building_1")
    _, base = compile_snapshot(tmp_path, buildings=sites)
    base = replace(base, observation_parts=tuple(
        replace(p, policy_input=False)
        if p.owner_agent_id == sites[0] and p.observation_id == "non_shiftable_load" else p
        for p in base.observation_parts
    ))
    settings = {"initial_demand_kw": {sites[1]: [8.0] * 96}}
    streams = [ForecastInputs(900, **settings) for _ in range(2)]
    for step in (0, 1, 1, 2):
        payload = with_series(entity_payload(sites), sites, step=step)
        series = payload["forecasts"]
        payload["meta"]["forecast_observations"]["signals"] = SIGNALS[::-1]
        for k in SIGNALS:
            series[k] = series[k].astype(dtype)
        series["price_per_kwh"][1, 0] = -0.0
        series["valid"]["price_per_kwh"][0, 1] = 0
        series["valid"]["solar_kw"][1, 2] = 0
        series["solar_kw"][1, 2] = np.nan
        now = step * 900
        records = [entity_deliveries(payload, sites, now, 900, aligned=f) for f in (False, True)]
        row = records[1][sites[0]]
        assert isinstance(row, AlignedDelivery)
        assert not row.values.flags.writeable and not row.valid.flags.writeable
        series["price_per_kwh"].fill(10)
        series["published_price"].fill(0)
        series["valid"]["solar_kw"].fill(0)
        results = [s.snapshot(base, {}, now, entity_windows=w, load_lag_steps=1)
                   for s, w in zip(streams, records, strict=True)]
        assert results[0] == results[1]
        for a, b in zip(results[0].outlooks, results[1].outlooks, strict=True):
            for field in ("values", "policy_values"):
                assert np.asarray(getattr(a, field)).tobytes() == np.asarray(getattr(b, field)).tobytes()
    with pytest.raises(ValueError, match="different observation time"):
        ForecastInputs(900).snapshot(base, {}, now + 900, entity_windows=records[1])


def test_array_delivery_keeps_validation_and_falls_back_on_explicit_outages():
    from algorithms.ti_marl.runtime.issued_forecasts import JoinedForecast

    sites = ("A",)
    payload = with_series(entity_payload(sites), sites)
    series = payload["forecasts"]
    series["solar_kw"][0, 4] = -1.0
    with pytest.raises(ValueError, match="Invalid solar_kw"):
        entity_deliveries(payload, sites, 0, 900, aligned=True)
    series["valid"]["solar_kw"][0, 4] = 0
    payload["meta"]["forecast_observations"]["disturbances_applied"] = True
    assert isinstance(entity_deliveries(payload, sites, 0, 900, aligned=True)["A"], JoinedForecast)
