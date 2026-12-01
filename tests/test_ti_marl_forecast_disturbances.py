"""Synthetic SoftCPS disturbances through the issued-forecast runtime boundary."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from citylearn.internal.robustness import CityLearnRobustnessService, RobustnessEvent

from algorithms.runtime.simulator import SimulatorAdapter
from algorithms.ti_marl.compiler import TypedInterfaceCompiler
from algorithms.ti_marl.contracts.enums import HealthState, QualityState
from algorithms.ti_marl.operational import OperatingControl
from algorithms.ti_marl.policy.forecast_encoder import ForecastEncoder
from algorithms.ti_marl.runtime.forecasts import (
    ESTIMATED,
    HORIZON,
    MISSING,
    ForecastInputs,
    IssuedForecastArchive,
)
from tests.ti_marl_fixtures import (
    entity_payload,
    entity_specs,
    typed_interface_payload,
    write_typed_interfaces,
)

SITES = ("Building_1", "Building_2")
PV_POINT = "forecast_pv_next_1h_kw"
PRICE_POINT = "forecast_price_next_1h"
START = 10


def event(mode, *, name=None, end=13, target_type="building", target_id=SITES[0],
          feature=PV_POINT, value=None, std=None, low=None, high=None, order=0):
    return RobustnessEvent(
        event_id=name or mode, module="forecast", target_type=target_type, target_id=target_id,
        target_feature=feature, start_time_step=12, end_time_step=end, mode=mode,
        event_domain="SENSOR_CHANNEL" if mode == "missing" else "VALUE_QUALITY",
        value=value, std=std, min_value=low, max_value=high, replacement_value=None,
        delay_steps=0, order=order,
    )


def record(site, step=START, *, receipt=None, pv=8.0, pv_hole=None):
    solar = [pv] * HORIZON
    if pv_hole is not None:
        solar[pv_hole] = None
    return {
        "site": site,
        "issued_at_seconds": step * 900,
        "received_at_seconds": (step if receipt is None else receipt) * 900,
        "valid_from_seconds": step * 900,
        "interval_seconds": 900,
        "price_eur_per_kwh": [0.2] * HORIZON,
        "non_shiftable_kw": [4.0] * HORIZON,
        "solar_kw": solar,
    }


def scenario(tmp_path, events, records, *, enabled=True, causal=True, causes=None):
    declarations = write_typed_interfaces(tmp_path / "interfaces", SITES)
    specs = entity_specs(SITES)
    specs["tables"]["building"]["features"].extend(("pv_power_kw", PV_POINT))
    specs["tables"]["district"]["features"].extend((
        "electricity_pricing_predicted_1", "electricity_pricing_predicted_2", PRICE_POINT,
    ))
    specs["tables"]["building"]["features"].append("electricity_pricing_predicted_1")
    for site in SITES:
        interface = typed_interface_payload(site)
        energy = interface["sensors"]["self"]["channels"]["energy"]["observations"]
        for field in ("pv_power_kw", PV_POINT):
            energy[field] = {"unit": "kW", "policy_input": True}
        interface["sensors"]["community"]["channels"]["market"]["observations"][PRICE_POINT] = {
            "unit": "EUR/kWh", "policy_input": True,
        }
        (declarations / f"{site}.yaml").write_text(yaml.safe_dump(interface))
    compiler = TypedInterfaceCompiler(contract_version="ti_marl_v1", typed_interfaces_dir=declarations)
    compiler.attach_entity_specs(specs, seconds_per_time_step=900)
    path = tmp_path / "issued.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in records))
    archive = IssuedForecastArchive(path)
    env = SimpleNamespace(schema={}, entity_specs=specs, interface="entity", buildings=(),
                          episode_tracker=SimpleNamespace(episode_start_time_step=START))
    service = CityLearnRobustnessService(env)
    service.enabled = True
    service.modules_enabled["forecasts"] = enabled
    service.random_seed = 715
    service._events = events
    if causes:
        cause_path = tmp_path / "events.parquet"
        pd.DataFrame([{"event_id": name, "cause_id": cause} for name, cause in causes.items()]).to_parquet(cause_path)
        env.root_directory = str(tmp_path)
        service.events_file = cause_path.name
    env._robustness_service = service
    wrapper = SimulatorAdapter(env)
    control = SimpleNamespace(compiler=compiler, forecasts=ForecastInputs(900), archive=archive, reservation_error=None)

    def at(step, native_pv=3.0, native_price=0.2):
        env.time_step = step - START
        payload = entity_payload(SITES, time_step=env.time_step, runtime_status=service.runtime_status())
        payload["meta"]["forecast_config"] = {
            "load_pv_method": "daily_persistence" if causal else "actual_future",
            "price_source": "publication_aware_day_ahead_market_input",
            "price_horizon_steps": (4, 3, 5),
        }
        readings_by_table = {
            "building": (1.5, native_pv, native_price),
            "district": (native_price,) * 3,
        }
        for table, readings in readings_by_table.items():
            array = payload["tables"][table]
            payload["tables"][table] = np.column_stack((array, np.tile(readings, (len(array), 1))))
        # SoftCPS keeps the original buffers and transforms copies returned to
        # the caller. Reproduce that ownership here without creating an env.
        env._entity_service = SimpleNamespace(**{
            f"_{table}_obs": payload["tables"][table].copy() for table in readings_by_table
        })
        # Feed native observations already transformed by the real SoftCPS event
        # service. The environment is only a data stub, with no simulator loop.
        env.reset = lambda: (service._apply_observation_events(payload), {})
        raw, _ = wrapper.reset()
        frame = compiler.compile(raw)
        operating = OperatingControl._prepare_outlook(
            control, frame, raw, {"episode_start_time_step": START},
        )
        return raw, operating

    return at, archive, service


def test_archived_and_native_fallback_bias_reaches_the_policy_once(tmp_path):
    archive_rows = [
        record(SITES[0], pv_hole=8), record(SITES[1]),
        record(SITES[0], step=13, receipt=14, pv=21.0, pv_hole=5),
    ]
    at, archive, _ = scenario(tmp_path, [event("bias", value=2.0, end=14)], archive_rows)
    _, before = at(11)
    raw, frame = at(12)
    a, b = frame.outlooks
    assert raw["tables"]["building"][0, -2] == 5.0
    assert a.values[2][4] == a.policy_values[2][4] == 10.0
    assert a.policy_values[2][3:6] == (8.0, 10.0, 8.0)
    assert a.policy_quality[2][4] == ESTIMATED
    assert b.policy_values[2][4] == 8.0
    assert a.policy_values[1][4] == 4.0 and a.policy_values[0][4] == 0.2
    part = next(p for p in frame.parts_for(SITES[0]) if p.observation_id == PV_POINT)
    assert part.valid and part.values == (5.0,)
    assert (part.health, part.quality, part.age_seconds, part.fault_modes) == (
        HealthState.HEALTHY, QualityState.NOMINAL, 0.0, (),
    )
    assert all(row.fault_mode != "bias" for row in frame.fault_evidence)
    encoder = ForecastEncoder(8)
    assert not torch.equal(encoder(before, SITES[:1]), encoder(frame, SITES[:1]))
    _, waiting = at(13)
    assert waiting.outlooks[0].policy_values[2][4] == 10.0
    _, received = at(14)
    assert received.outlooks[0].policy_values[2][3:6] == (21.0, 5.0, 21.0)
    _, recovered = at(15)
    assert recovered.outlooks[0].policy_values[2][4] == 21.0
    assert archive.at(12 * 900)[SITES[0]]["solar_kw"][6] == 8.0


@pytest.mark.parametrize("causal", [True, False])
def test_missing_forecast_cannot_be_filled_by_clean_archive_or_fallback(tmp_path, causal):
    rows = [record(SITES[0], pv_hole=7), record(SITES[1])]
    at, _, _ = scenario(tmp_path, [event("missing")], rows, causal=causal)
    for step in (12, 13):
        _, frame = at(step)
        a, b = frame.outlooks
        assert a.policy_values[2][4] == a.values[2][4] == 0.0
        assert a.policy_quality[2][4] == a.quality[2][4] == MISSING
        assert b.policy_values[2][4] == 8.0
        assert a.policy_values[2][0] == 8.0  # The affected horizon is one hour ahead.
        part = next(p for p in frame.parts_for(SITES[0]) if p.observation_id == PV_POINT)
        assert not part.valid and part.fault_modes == ("missing",)
    _, recovered = at(14)
    assert recovered.outlooks[0].policy_values[2][4] == 8.0


def test_archive_noise_then_clip_and_stuck_follow_native_time_and_scope(tmp_path):
    noise = event("noise", std=0.25, target_type="district", target_id="district",
                  feature="electricity_pricing_predicted_2")
    clip = event("clip", low=0.3, high=0.6, order=1, target_type="district", target_id="district",
                 feature="electricity_pricing_predicted_2")
    events = [noise, clip, event("stuck", order=2)]
    rows = [record(SITES[0]), record(SITES[1]), record(SITES[0], step=13, pv=22.0)]
    at, _, service = scenario(tmp_path, events, rows)
    for step in (12, 13):
        _, frame = at(step, native_pv=float(step))
        target = "district:district_0:electricity_pricing_predicted_2"
        expected = float(np.clip(0.2 + service._noise(noise, target, step, 0.25), 0.3, 0.6))
        for curve in frame.outlooks:
            assert curve.policy_values[0][3] == pytest.approx(expected)
            assert curve.policy_values[0][4] == 0.2
        assert frame.outlooks[0].policy_values[2][4] == 8.0
        assert all(not part.fault_modes for part in frame.observation_parts)
    _, recovered = at(14)
    assert recovered.outlooks[0].policy_values[2][4] == 22.0


def test_forecast_module_disable_keeps_archive_values(tmp_path):
    at, _, _ = scenario(tmp_path, [event("bias", value=2.0, feature="*")],
                         [record(site) for site in SITES], enabled=False)
    raw, frame = at(12)
    assert "algorithms_forecast_disturbances" not in raw["meta"]
    assert frame.outlooks[0].policy_values[2][4] == 8.0


def test_native_stuck_and_noise_already_composed_by_softcps(tmp_path):
    rows = [record(SITES[0], pv_hole=6), record(SITES[0], step=13, pv_hole=4), record(SITES[1])]
    at, _, _ = scenario(tmp_path, [event("stuck"), event("noise", std=0.25, order=1)], rows)
    measurements = []
    for step in (12, 13):
        raw, frame = at(step, native_pv=float(step))
        value = raw["tables"]["building"][0, -2]
        assert frame.outlooks[0].policy_values[2][4] == value
        measurements.append(value)
    assert measurements[0] != measurements[1]


def test_building_wildcard_disturbs_archived_forecasts_only_at_its_site(tmp_path):
    at, _, _ = scenario(tmp_path, [event("bias", value=2.0, feature="*")],
                         [record(site) for site in SITES])
    _, frame = at(12)
    a, b = frame.outlooks
    assert a.policy_values[1][10] == 6.0 and a.policy_values[2][10] == 10.0
    assert b.policy_values[1][10] == 4.0 and b.policy_values[2][10] == 8.0
    assert a.policy_values[0][10] == 2.2 and b.policy_values[0][10] == 0.2


@pytest.mark.parametrize("archive_hole", [False, True])
def test_same_price_fault_cause_is_projected_once_across_three_native_columns(tmp_path, archive_hole):
    events = [
        event("bias", name="a", value=0.025, target_id="*", feature="electricity_pricing_predicted_1"),
        event("bias", name="b", value=0.025, target_type="district", target_id="*",
              feature="electricity_pricing_predicted_1", order=1),
        event("bias", name="c", value=0.025, target_type="district", target_id="*", feature=PRICE_POINT, order=2),
        event("bias", name="independent", value=0.025, target_type="district", target_id="*",
              feature=PRICE_POINT, order=3),
    ]
    rows = [record(site) for site in SITES]
    if archive_hole:
        for row in rows:
            row["price_eur_per_kwh"][6] = None
    at, _, _ = scenario(tmp_path, events, rows, causes={"a": "campaign-price-bias", "b": "campaign-price-bias",
                                                        "c": "campaign-price-bias"})
    _, frame = at(12)
    for curve in frame.outlooks:
        assert curve.policy_values[0][4] == pytest.approx(0.25)
        assert curve.policy_values[0][3] == pytest.approx(0.2)


@pytest.mark.parametrize("first_archive", [False, True])
def test_stuck_forecast_remains_fixed_across_an_archive_native_switch(tmp_path, first_archive):
    rows = [
        record(SITES[0], pv_hole=None if first_archive else 6),
        record(SITES[0], step=13, pv=22.0, pv_hole=4 if first_archive else None),
        record(SITES[1]),
    ]
    at, _, _ = scenario(tmp_path, [event("stuck")], rows)
    first = 8.0 if first_archive else 3.0
    for step in (12, 13):
        _, frame = at(step, native_pv=3.0 if step == 12 else 18.0)
        assert frame.outlooks[0].policy_values[2][4] == first
    _, recovered = at(14)
    assert recovered.outlooks[0].policy_values[2][4] == 22.0


def test_independent_alias_bias_and_clip_compose_in_order_on_native_fallback(tmp_path):
    events = [
        event("bias", value=0.3, target_type="district", target_id="*",
              feature="electricity_pricing_predicted_1"),
        event("clip", high=0.5, target_type="district", target_id="*", feature=PRICE_POINT, order=1),
    ]
    rows = [record(site) for site in SITES]
    rows[0]["price_eur_per_kwh"][6] = None
    rows[1]["price_eur_per_kwh"][6] = 0.4
    at, _, _ = scenario(tmp_path, events, rows)
    _, frame = at(12, native_price=0.4)
    assert [curve.policy_values[0][4] for curve in frame.outlooks] == pytest.approx([0.5, 0.5])


def test_building_price_event_applies_to_its_archived_tariff_only(tmp_path):
    at, _, _ = scenario(
        tmp_path, [event("bias", value=0.025, feature="electricity_pricing_predicted_1")],
        [record(site) for site in SITES],
    )
    _, frame = at(12)
    assert [curve.policy_values[0][4] for curve in frame.outlooks] == pytest.approx([0.225, 0.2])


def test_future_issue_preserves_current_published_tariff_and_disturbs_it_once(tmp_path):
    base = [{**record(site), "published_price": [True] * HORIZON} for site in SITES]
    future = {
        **record(SITES[0], step=12), "valid_from_seconds": (12 + 48) * 900,
        "price_eur_per_kwh": [0.35] * HORIZON, "interval_seconds": 3600, "published_price": [True] * HORIZON,
        "non_shiftable_kw": [None] * HORIZON,
    }
    at, _, _ = scenario(
        tmp_path, [event("bias", target_type="district", target_id="*", feature=PRICE_POINT, value=0.025)],
        [*base, future],
    )
    _, frame = at(12, native_price=0.6)
    from algorithms.ti_marl.runtime.forecasts import PUBLISHED

    for row in frame.outlooks:
        assert row.policy_values[0][4] == row.values[0][4] == pytest.approx(0.225)
        assert row.policy_quality[0][4] == PUBLISHED
    first, second = frame.outlooks
    assert (first.policy_values[0][48], second.policy_values[0][48]) == (0.35, 0.2)
    assert first.policy_values[1][48] == 4.0
    def timing(channel, slot):
        return first.delivery_timings[first.delivery_source_ids[channel][slot] - 1]
    assert timing(0, 4) == timing(1, 48) == (START * 900, START * 900, 900)
    assert timing(0, 48) == (12 * 900, 12 * 900, 3600)


def test_missing_only_issued_slot_withholds_its_source_clocks(tmp_path):
    single = {**record(SITES[0]), "valid_from_seconds": 16 * 900,
              "price_eur_per_kwh": [], "non_shiftable_kw": [], "solar_kw": [10.0]}
    at, _, _ = scenario(tmp_path, [event("missing")], [single])
    _, frame = at(12)
    row = frame.outlooks[0]
    assert row.policy_quality[2][4] == MISSING
    assert row.received_at_seconds is None and row.issued_at_seconds is None
    assert row.delivery_timings == ()
    assert not np.any(row.delivery_source_ids)
