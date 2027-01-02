"""The fast input path must deliver the same readings, masks and live commands."""

from dataclasses import replace

import numpy as np
import pytest

from algorithms.agents.baseline_policies import RBCCommunityPolicy, RBCSmartLocalPolicy
from algorithms.agents.rbc_agent import _soc_fraction
from algorithms.comparators.forecast_inputs import ComparatorForecastInputs, policy_arrays
from algorithms.comparators.hybrid_layout import outlook_vector
from algorithms.comparators.operating_compiler import ComparatorCompiler
from algorithms.comparators.rule_compiler import DirectComparatorCompiler
from algorithms.comparators.rule_inputs import RuleInputs
from algorithms.runtime.entity_forecasts import entity_deliveries
from algorithms.ti_marl.runtime.forecasts import MISSING, ForecastInputs, policy_forecast_series
from tests.ti_marl_fixtures import entity_payload, entity_specs, with_series, write_typed_interfaces


def _compiler(cls, directory, sites):
    compiler = cls(contract_version="ti_marl_v1", typed_interfaces_dir=directory)
    compiler.attach_entity_specs(entity_specs(sites), seconds_per_time_step=900)
    return compiler


def test_changes_in_live_ratings_rebuild_only_affected_ports(tmp_path):
    sites = ("Building_1", "Building_2")
    directory = write_typed_interfaces(tmp_path / "interfaces", sites)
    ref = _compiler(ComparatorCompiler, directory, sites)
    fast = _compiler(DirectComparatorCompiler, directory, sites)
    previous = {}
    for step, rating in enumerate((5.0, 5.0, 1.5, 0.0, 5.0)):
        payload = entity_payload(sites, time_step=step)
        payload["tables"]["storage"][:, 0] = 0.1 * step
        payload["tables"]["storage"][1, 1] = rating
        actual = fast.compile(payload)
        assert actual == ref.compile(payload)
        ports = {g.adapter_target_entity_id: g for g in fast._port_groups}
        if step:
            for name in sites:
                target = name + "/electrical_storage"
                assert (ports[target] is previous[target]) == (name == sites[0] or step == 1)
        previous = ports


@pytest.mark.parametrize("release_pv", [False, True])
def test_direct_window_then_gap_preserves_history_and_visibility(tmp_path, release_pv):
    sites = ("Building_1",)
    directory = write_typed_interfaces(tmp_path / "interfaces", sites)
    base = _compiler(ComparatorCompiler, directory, sites).compile(entity_payload(sites))
    template = next(p for p in base.observation_parts if p.observation_id == "non_shiftable_load")
    fields = {"electricity_pricing": 0.2, "non_shiftable_load": 0.5}
    if release_pv:
        fields["pv_power_kw"] = 0.8
    base = replace(
        base,
        observation_parts=tuple(
            replace(template, observation_id=k, part_id=k, values=(v,), policy_input=True)
            for k, v in fields.items()
        ),
    )
    ref, fast = ForecastInputs(900), ComparatorForecastInputs(900)
    for step in (0, 0, 1, 95, 96):
        payload = with_series(entity_payload(sites), sites, step=step)
        payload["forecasts"]["price_per_kwh"][0, 3] = -0.0
        if step >= 95:
            for valid in payload["forecasts"]["valid"].values():
                valid[0, 1] = False
        now = step * 900
        windows = entity_deliveries(payload, sites, now, 900, aligned=True)
        window = windows[sites[0]]
        assert (fast._complete_window(window, now, fields, fields) is not None) == (step < 95)
        expected = ref.snapshot(base, {}, now, entity_windows=windows)
        actual = fast.snapshot(base, {}, now, entity_windows=windows)
        assert actual == expected
        assert repr(actual.outlooks) == repr(expected.outlooks)
        for attr in ("history", "pv_history", "policy_history", "policy_pv_history"):
            assert getattr(ref, attr) == getattr(fast, attr)
        curve = actual.outlooks[0]
        assert np.signbit(curve.values[0][3])
        points, quality = policy_arrays(curve)
        assert not quality.flags.writeable
        assert points.tobytes() == np.asarray(curve.policy_values).tobytes()
        assert quality.tobytes() == np.asarray(curve.policy_quality).tobytes()
        if not release_pv:
            assert set(curve.policy_quality[2]) == {MISSING}
            assert not any(curve.delivery_source_ids[2])
        # Compare the fixed-width encoder to the generic array input path.
        values, flags = policy_forecast_series(curve)
        arrays = replace(curve, policy_values=np.asarray(values), policy_quality=np.asarray(flags))
        assert outlook_vector(curve, now).tobytes() == outlook_vector(arrays, now).tobytes()
        assert RuleInputs.curves(curve).tobytes() == RuleInputs.curves(arrays).tobytes()


@pytest.mark.parametrize("value", [-np.inf, -1.0, -0.0, 0.0, 0.6, 1.0, 5.0, np.inf, np.nan])
def test_scalar_soc_clip_keeps_the_same_bits(value):
    assert np.float64(_soc_fraction(value)).tobytes() == np.clip(value, 0.0, 1.0).tobytes()


@pytest.mark.parametrize("policy", [RBCSmartLocalPolicy, RBCCommunityPolicy])
def test_contiguous_quotes_match_interleaved_columns(policy):
    rule = policy({})
    columns = ["electricity_pricing", "electricity_pricing_predicted_2"]
    columns.extend(f"forecast_price_next_{q * 15}m" for q in range(1, 96))
    direct = {name: i for i, name in enumerate(columns)}
    spaced = {name: 2 * i for i, name in enumerate(columns)}
    for quote in (0.25, 0.25 + 1e-9, -0.1, np.nan):
        row = np.full(len(columns), 0.25)
        row[1::7] = np.nan
        row[2:4] = [-0.0, quote]
        other = np.repeat(row, 2)
        assert rule._get_price_context(row, direct) == rule._get_price_context(other, spaced)
        assert (
            np.asarray(rule._forecast_values(row, direct, ["price"])).tobytes()
            == np.asarray(rule._forecast_values(other, spaced, ["price"])).tobytes()
        )
