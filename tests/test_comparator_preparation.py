"""Verify the common daily delivery against the original per-site projection."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from algorithms.comparators.forecast_inputs import ComparatorForecastInputs
from algorithms.comparators.operating_compiler import ComparatorCompiler
from algorithms.comparators.rule_compiler import DirectComparatorCompiler
from algorithms.runtime.entity_forecasts import entity_deliveries
from algorithms.ti_marl.contracts.enums import HealthState
from algorithms.ti_marl.contracts.models import LocalConstraint
from algorithms.ti_marl.experiments.forecast_grid import AlignedForecastInputs
from algorithms.ti_marl.runtime.forecasts import (
    MISSING,
    AlignedBounds,
    ForecastInputs,
    reservation_envelopes,
)
from tests.test_ti_marl_community_episodes import SyntheticCommunity, _recipe
from tests.ti_marl_fixtures import entity_payload, entity_specs, with_series, write_typed_interfaces


def _compiler(cls, directory, sites):
    reader = cls(contract_version="ti_marl_v1", typed_interfaces_dir=directory)
    reader.attach_entity_specs(entity_specs(sites), seconds_per_time_step=900)
    return reader


@pytest.mark.parametrize("share", [None, -0.0, 0.25, 1.0])
@pytest.mark.parametrize("gap", [False, True])
def test_aligned_bounds_match_scalar_with_phases_and_gaps(tmp_path, share, gap):
    sites = ("Building_1", "Building_2")
    directory = write_typed_interfaces(tmp_path / "interfaces", sites)
    base = _compiler(ComparatorCompiler, directory, sites).compile(entity_payload(sites))
    payload = with_series(entity_payload(sites), sites)
    data = payload["forecasts"]
    data["valid"]["non_shiftable_kw"][0, 5] = not gap
    data["solar_kw"][0, :4] = [-0.0, 0.0, 0.3, 0.1]
    data["non_shiftable_kw"][1, :4] = [0.1, 0.3, -0.0, 0.0]
    aligned = entity_deliveries(payload, sites, 0, 900, aligned=True)
    limits = tuple(
        LocalConstraint(
            site + ":" + key,
            site,
            key.replace("L1_", ""),
            nameplate_kw=rating,
            rating_source="typed_interface",
        )
        for key, rating in (
            ("charging_headroom_kw", 7.0),
            ("export_headroom_kw", 3.75),
            ("charging_phase_L1_headroom_kw", 0.0),
            ("export_phase_L1_headroom_kw", 1.5),
        )
        for site in sites
    )
    registry = SimpleNamespace(
        for_agent=lambda site: SimpleNamespace(
            constraints={"background_phase_weights": {"L1": share}}
        )
    )
    workspace = AlignedBounds()
    view = ComparatorForecastInputs(900).snapshot(
        replace(base, constraints=limits),
        {},
        0,
        error_kw=0.1,
        entity_windows=aligned,
        aligned_bounds=workspace,
    )
    assert set(workspace._windows) == (set(sites[1:]) if gap else set(sites))
    assert all(not any(curve.policy_quality[2]) for curve in view.outlooks)
    expected = reservation_envelopes(view, registry, None)
    actual = reservation_envelopes(view, registry, None, aligned_bounds=workspace)
    assert list(actual) == list(expected) and len(actual) == len(limits)
    assert not workspace._windows and not workspace._rows
    for key in expected:
        assert np.asarray(actual[key]).tobytes() == np.asarray(expected[key]).tobytes()


@pytest.mark.parametrize("compiler", [ComparatorCompiler, DirectComparatorCompiler])
def test_bulk_entity_values_preserve_source_and_column_alignment(tmp_path, compiler):
    sites = ("Building_1", "Building_2")
    directory = write_typed_interfaces(tmp_path / "interfaces", sites)
    adapter = _compiler(compiler, directory, sites).adapter
    data = entity_payload(sites)
    # Fewer columns than the catalogue, more rows than commissioned entities.
    table = np.array([[-0.0, 9.0, np.inf], [np.nan, 3.0, -2.0], [1.0, 1.0, 1.0]])
    data["tables"]["building"] = table
    original = table.tobytes()
    entities, _ = adapter._entities(data, {}, {"solar_generation"})
    first, second = [e.values for e in entities if e.entity_type == "building"]
    assert first == {"non_shiftable_load": -0.0, "net_power_kw": 0.0}
    assert np.signbit(first["non_shiftable_load"])
    assert second == {"non_shiftable_load": 0.0, "net_power_kw": -2.0}
    assert table.tobytes() == original


@pytest.mark.parametrize("reader", [ComparatorForecastInputs, AlignedForecastInputs])
@pytest.mark.parametrize("startup", [False, True])
def test_shared_forecast_grid_keeps_each_sites_visibility_and_clock(tmp_path, reader, startup):
    sites = ("Building_1", "Building_2")
    directory = write_typed_interfaces(tmp_path / "interfaces", sites)
    base = _compiler(ComparatorCompiler, directory, sites).compile(entity_payload(sites))
    template = next(p for p in base.parts_for(sites[1]) if p.observation_id == "non_shiftable_load")
    solar = replace(template, part_id="pv", observation_id="pv_power_kw", values=(0.8,))
    base = replace(base, observation_parts=(*base.observation_parts, solar))
    initial = {sites[0]: [2.0] * 96} if startup else None
    expected = ForecastInputs(900, initial_demand_kw=initial)
    fast = reader(900, initial_demand_kw=initial)
    first = None
    for step in (0, 0, 1, 95, 96, 97):
        now = step * 900
        payload = with_series(entity_payload(sites), sites, step=step)
        grid = payload["forecasts"]
        grid["published_price"][1, step % 96] = 1
        grid["price_per_kwh"][:, 2] = -0.0
        if step in (1, 97):
            grid["valid"]["non_shiftable_kw"][0, -1] = 0
            grid["valid"]["solar_kw"][1, 0] = 0
        raw = entity_deliveries(payload, sites, now, 900)
        aligned = entity_deliveries(payload, sites, now, 900, aligned=fast.aligned_entity_arrays)
        reference = expected.snapshot(base, {}, now, entity_windows=raw)
        actual = fast.snapshot(base, {}, now, entity_windows=aligned)
        assert actual == reference
        assert repr(actual.outlooks) == repr(reference.outlooks)
        for attr in ("history", "pv_history", "policy_history", "policy_pv_history"):
            assert getattr(expected, attr) == getattr(fast, attr)
        hidden, visible = actual.outlooks
        assert set(hidden.policy_quality[2]) == {MISSING}
        assert not any(hidden.delivery_source_ids[2])
        assert visible.delivery_source_ids[2][1] == 1
        assert np.signbit(visible.policy_values[0][2])
        if first is None:
            first = actual, repr(actual.outlooks)
        assert not aligned[sites[1]].values.flags.writeable
        grid["price_per_kwh"].fill(9)
        assert repr(actual.outlooks) == repr(reference.outlooks)
        assert repr(first[0].outlooks) == first[1]


def test_meter_projection_preserves_current_ratings_masks_and_rebinding(tmp_path):
    sites = ("Site_B", "Site_D")
    _recipe(tmp_path)
    env = SyntheticCommunity(
        dict(buildings=sites, mixed_equipment=False),
        interface="entity",
        topology_mode="dynamic",
        central_agent=False,
        simulation_start_time_step=0,
        simulation_end_time_step=20,
    )
    env.entity_specs["published_service_contracts"] = {
        sites[0]: {"grid_import": {"max": 8.0, "unit": "kW"}}
    }
    readers = []
    for cls in (ComparatorCompiler, DirectComparatorCompiler):
        reader = cls(contract_version="ti_marl_v1", typed_interfaces_dir=tmp_path / "interfaces")
        reader.attach_entity_specs(env.entity_specs, seconds_per_time_step=900)
        readers.append(reader)
    ref, fast = readers
    for step, soc in enumerate((0.3, 0.6, -0.0, 1.1, 0.9, 0.2, 0.5, 0.1, 0.3, 0.4)):
        env.time_step = step
        payload = env._frame()
        payload["meta"]["topology_version"] = int(step >= 6)
        tables = payload["tables"]
        tables["storage"][0, 0] = soc
        tables["storage"][:, -1] = (step - 3.2, -0.0)
        tables["building"][:, :2] = ((-0.0, -0.0), (0.25 * step, -0.5 * step))
        if step == 5:
            tables["building"][1, 1] = np.nan
        for reader in readers:
            reader.entity_specs["published_service_contracts"][sites[0]]["grid_import"]["max"] = (
                8.0 + step
            )
        actual = fast.compile(payload)
        expected = ref.compile(payload)
        assert actual == expected
        assert repr(actual.constraints) == repr(expected.constraints)
        assert repr(actual.observation_parts) == repr(expected.observation_parts)
        if step in (2, 4, 9):
            assert fast.adapter.plan.projection is not None
        if step == 2:
            old = actual, repr(actual.observation_parts)
    assert repr(old[0].observation_parts) == old[1]


def test_storage_defaults_recheck_all_paths_and_community_inputs(tmp_path):
    sites = ("Building_1",)
    directory = write_typed_interfaces(tmp_path / "interfaces", sites)
    ref = _compiler(ComparatorCompiler, directory, sites)
    fast = _compiler(DirectComparatorCompiler, directory, sites)
    snapshot = fast.compile(entity_payload(sites))
    assert snapshot == ref.compile(entity_payload(sites))
    site = sites[0]
    interface = fast.interface_registry.for_agent(site)
    group = snapshot.groups_for(site)[0]
    actuator = interface.actuators[0]
    parts = {
        (site, f"{p.sensor_id}.{p.channel_id}.{p.observation_id}"): p
        for p in snapshot.parts_for(site)
    }
    health = dict.fromkeys(parts, HealthState.HEALTHY)

    def check(readings, states):
        args = group, actuator, interface, readings, states
        assert fast._default_fail_safe(*args) == ref._default_fail_safe(*args)

    check(parts, health)
    for key, part in parts.items():
        if part.scope == "community":
            check({**parts, key: replace(part, valid=False)}, health)
        if part.observation_id == "soc" or part.channel_id == "grid":
            for state in HealthState:
                check(parts, {**health, key: state})
            check({k: p for k, p in parts.items() if k != key}, health)
            check(parts, {k: state for k, state in health.items() if k != key})
    check(parts, health)


def test_unchanged_ports_still_detect_mismatch_and_unconfirmed_output(tmp_path):
    sites = ("Site_B",)
    _recipe(tmp_path)
    env = SyntheticCommunity(
        dict(buildings=sites, mixed_equipment=False),
        interface="entity",
        topology_mode="dynamic",
        central_agent=False,
        simulation_start_time_step=0,
        simulation_end_time_step=20,
    )
    readers = [
        cls(contract_version="ti_marl_v1", typed_interfaces_dir=tmp_path / "interfaces")
        for cls in (ComparatorCompiler, DirectComparatorCompiler)
    ]
    for reader in readers:
        reader.attach_entity_specs(env.entity_specs, seconds_per_time_step=900)
    ref, fast = readers
    for step in range(12):
        env.time_step = step
        payload = env._frame()
        if step >= 4:
            payload["meta"]["entity_action_execution"] = {
                "version": "entity_action_execution_v1",
                "entries": [
                    dict(
                        agent_id=sites[0],
                        target_entity_id=sites[0] + "/electrical_storage",
                        action_name="electrical_storage",
                        requested_value=0.5 if step < 7 else 0.0,
                        applied_value=0.0,
                    )
                ],
            }
        payload["tables"]["storage"][0, -1] = 0.5 if step == 7 else 0.0
        if step == 9:
            payload["tables"]["storage"][0, 0] = 1.1
        snapshot = fast.compile(payload)
        assert snapshot == ref.compile(payload)
        assert fast.checkpoint_state() == ref.checkpoint_state()
        if step == 3:
            assert fast.adapter.plan.storage_check is not None
        group = snapshot.groups_for(sites[0])[0]
        assert group.output_unconfirmed == (step in (6, 7))
        if step == 9:
            assert snapshot.closure_log
