"""The lookup plan must never freeze values, aliases or live dispatch budgets."""

from types import SimpleNamespace

import numpy as np
import pytest

from algorithms.agents.baseline_policies import RBCCommunityPolicy, RBCSmartLocalPolicy


def test_storage_limits_follow_reordered_aliases_and_live_indices():
    rule = RBCSmartLocalPolicy({})
    a, b = "storage::a::soc_max_ratio", "storage::b::soc_max_ratio"
    index = {"charger::ev::soc_max_ratio": 0, a: 1, b: 2}
    obs = np.array([0.3, np.nan, 0.9])
    assert rule._observed_storage_soc_limits(obs, index) == (0.0, 0.9)
    obs[1] = 75.0
    assert rule._observed_storage_soc_limits(obs, index) == (0.0, 0.75)
    index[a], index[b] = index[b], index[a]
    assert rule._observed_storage_soc_limits(obs, index) == (0.0, 0.9)
    index[a] = index.pop(a)
    assert rule._observed_storage_soc_limits(obs, index) == (0.0, 0.75)
    index["electrical_storage_soc_max_ratio"] = 0
    assert rule._observed_storage_soc_limits(obs, index) == (0.0, 0.3)


@pytest.mark.parametrize("asset", ["electrical_storage", "charger_1"])
def test_power_uses_first_matching_column_at_highest_priority(asset):
    rule = RBCCommunityPolicy({})
    charger = SimpleNamespace(charger_id=asset)
    old = f"{asset}_last_applied_power_kw"
    first = f"Site_A/{asset}::applied_power_kw"
    second = f"{asset}_applied_power_kw"
    obs = np.array([2.0, np.nan, 1.0])
    index = {old: 0, first: 1, second: 2}

    def read():
        if asset == "electrical_storage":
            return rule._current_storage_power_kw(obs, index)
        return rule._current_charger_power_kw(obs, index, charger)

    assert read() == 0.0
    obs[1] = -0.0
    assert np.signbit(read())
    index[first] = index.pop(first)
    assert read() == 1.0
    index[second] = 0
    assert read() == 2.0
    del index[first], index[second]
    obs[0] = -1.5
    assert read() == -1.5
    index.clear()
    assert read() == 0.0


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_meter_sentinels_preserve_independent_rows_and_signed_zero(dtype):
    rule = RBCSmartLocalPolicy({})
    rule._missing_observation_value = -7777.0
    obs = np.array([0.0, -0.0, -9999.0, -7777.0, np.nan, 1.5], dtype=dtype)
    original = obs.tobytes()
    expected = np.where(np.isin(obs, (-7777.0, -9999.0)), np.nan, obs)
    row = rule._meter_row(obs, 0)
    assert row.dtype == expected.dtype and row.tobytes() == expected.tobytes()
    assert obs.tobytes() == original and not np.shares_memory(obs, row)


def test_storage_demand_uses_current_shared_budget_and_existing_tariff(monkeypatch):
    rule = RBCCommunityPolicy({})
    rule.community_market_enabled = True
    rule.community_import_threshold_kw = 15.0
    rule.import_peak_threshold_kw = 3.0
    rule._shared_community_budget = {"community_import_kw": 21.0}
    rule._dispatch_budgets[0] = {"local_import_kw": 1.0}
    obs = np.array([2.0])
    index = {"net_power_kw": 0}
    monkeypatch.setattr(rule, "_has_low_headroom", lambda *args: False)
    monkeypatch.setattr(rule, "_get_price_context", lambda *args: pytest.fail("duplicate tariff"))
    assert rule._storage_demand(0, obs, index, expensive=True) == (6.0, True)
    assert rule._storage_demand(0, obs, index, expensive=False) == (1.0, False)
    rule._consume_budget_kw(0, "community_import_kw", 10.0)
    assert rule._storage_demand(0, obs, index, expensive=True) == (1.0, False)
    rule._dispatch_budgets.clear()
    assert rule._storage_demand(0, obs, index, expensive=True) == (2.0, False)
