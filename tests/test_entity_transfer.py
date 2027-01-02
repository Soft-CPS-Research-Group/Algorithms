"""Exact adapter checks and an optional paired, synthetic steady-state benchmark."""

from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np
import pytest
from gymnasium import spaces

from utils.entity_adapter import EntityContractAdapter


def _fixture(sites):
    buildings = [f"B{i}" for i in range(sites)]
    features = {
        "district": ["hour", "minutes"],
        "building": ["load_power_kw", "pv_power_kw", "minutes"],
        "charger": [
            "connected_state",
            "connected_ev_soc",
            "connected_ev_required_soc_departure",
            "connected_ev_departure_time_step",
        ],
        "ev": ["soc", "capacity", "departure"],
        "pv": ["generation_power_kw"],
        "storage": ["soc"],
        "deferrable_appliance": ["pending", "running", "can_start"],
    }
    ids = {
        "district": ["district"],
        "building": buildings,
        "ev": [f"EV{i}" for i in range(sites)],
    }
    index = np.arange(sites)
    edges = {}
    for key in ("charger", "pv", "storage", "deferrable_appliance"):
        ids[key] = [f"{b}/{key}" for b in buildings]
        edges[f"building_to_{key}"] = np.column_stack((index, index))
    for label, rows in (("connected", index), ("incoming", index[::-1])):
        edges[f"charger_to_ev_{label}"] = np.column_stack((index, rows))
        edges[f"charger_to_ev_{label}_mask"] = np.ones(sites)
    tables, specs, bounds = {}, {}, {}
    for key, names in features.items():
        specs[key] = {"ids": ids[key], "features": names}
        shape = (len(ids[key]), len(names))
        tables[key] = (1.0 + np.arange(np.prod(shape)).reshape(shape)) / 100
        bounds[key] = spaces.Box(-100.0, 100.0, shape=shape, dtype=np.float32)
    actions = {
        "building": "electrical_storage",
        "charger": "electric_vehicle_storage",
        "deferrable_appliance": "start",
    }
    env = SimpleNamespace(
        entity_specs={
            "tables": specs,
            "actions": {k: {"ids": ids[k], "features": [v]} for k, v in actions.items()},
        },
        observation_space=spaces.Dict({"tables": spaces.Dict(bounds)}),
        seconds_per_time_step=900,
    )
    payload = {"tables": tables, "edges": edges, "meta": {"topology_version": 0}}
    commands = [[-0.0, (i + 1) / (sites + 1), float(i % 2)] for i in range(sites)]
    return env, payload, commands, [list(actions.values()) for _ in buildings]


def _adapters(env):
    control, batch = (
        EntityContractAdapter(env, normalization_enabled=True, clip=True) for _ in range(2)
    )
    assert control.batch_entity_transfer is False
    batch.batch_entity_transfer = True
    return control, batch


def _exact(left, right):
    assert left.dtype == right.dtype and left.shape == right.shape
    assert left.tobytes() == right.tobytes()


def _observations(left, right):
    assert left[1] == right[1]
    for x, y in zip(left[0], right[0], strict=True):
        _exact(x, y)
        assert y.flags.owndata
    for x, y in zip(left[2], right[2], strict=True):
        _exact(x.low, y.low)
        _exact(x.high, y.high)


def _actions(left, right):
    assert list(left) == list(right) == ["tables"]
    assert list(left["tables"]) == list(right["tables"])
    for key, table in left["tables"].items():
        _exact(table, right["tables"][key])


def _read(adapters, payload):
    results = [a.to_agent_observations(payload) for a in adapters]
    _observations(*results)
    assert adapters[0]._latest_observation_origins == adapters[1]._latest_observation_origins
    return results[1][:2]


def test_batch_reads_live_masks_aliases_and_independent_arrays():
    env, payload, _, _ = _fixture(3)
    adapters = _adapters(env)
    _read(adapters, payload)
    tables, edges = payload["tables"], payload["edges"]
    tables["building"][0] = [np.inf, -0.0, 13.0]
    tables["ev"][2] = [-0.0, np.nan, -np.inf]
    edges["charger_to_ev_connected"] = [[0, 1], [1, 0], [2, 1], [0, 2]]
    edges["charger_to_ev_connected_mask"] = [1.0, 0.5, 0.0, 1.0]
    edges["charger_to_ev_incoming_mask"] = [0.0, 1.0]
    rows, names = _read(adapters, payload)
    assert names[0][-2:] == ["minute", "solar_generation"]
    assert rows[0][-2] == 13.0 and np.signbit(rows[0][-1])
    assert np.signbit(rows[0][names[0].index("charger::B0/charger::connected_ev::soc")])
    assert rows[1][names[1].index("charger::B1/charger::connected_ev::soc")] == 0
    assert np.isfinite(rows).all()
    rows[0].fill(42.0)
    assert not np.any(rows[1] == 42.0)
    edges["charger_to_ev_connected"] = [[0, -1], [1, 8], [2, 0]]
    edges["charger_to_ev_connected_mask"] = [1, 1, 1]
    tables["ev"] = tables["ev"][:1, :1]
    tables["charger"] = tables["charger"][:2, :1]
    del tables["storage"]
    new_rows, _ = _read(adapters, payload)
    assert new_rows[2][names[2].index("charger::B2/charger::connected_ev::soc")] == 0.01
    assert np.all(rows[0] == 42.0)
    _observations(*(a.to_agent_encoded_observations(payload) for a in adapters))
    del tables["ev"]
    _read(adapters, payload)


def test_batch_rebuild_heterogeneous_sites_and_switch_back():
    env, payload, _, _ = _fixture(3)
    adapters = _adapters(env)
    _read(adapters, payload)
    _read(adapters, payload)
    batch = adapters[1]
    assert batch._transfer_plan is not None and not batch._cached_observation_source_groups
    payload["meta"]["topology_version"] += 1
    payload["edges"]["building_to_charger"] = [[0, 0], [0, 1], [2, 2]]
    payload["edges"]["building_to_storage"] = []
    _read(adapters, payload)
    assert batch._transfer_plan is None
    for enabled in (True, False, True):
        batch.batch_entity_transfer = enabled
        rows, names = _read(adapters, payload)
        assert len(rows[0]) > len(rows[2]) > len(rows[1])
        assert rows[1][names[1].index("active_chargers_count")] == 0.0
        assert not any(n.startswith("charger::") for n in names[1])


def test_batch_routes_owned_actions_and_falls_back_on_nonfinite_or_nonlist():
    env, payload, commands, names = _fixture(3)
    adapters = _adapters(env)
    _read(adapters, payload)
    results = [a.to_entity_actions(commands, names) for a in adapters]
    _actions(*results)
    for i, key in enumerate(("building", "charger", "deferrable_appliance")):
        _exact(results[1]["tables"][key][:, 0], np.asarray(commands)[:, i])
    names[0].reverse()
    names[1][1] = "unknown"
    for rows in (
        commands,
        [[1.0], [], [np.float32(0.5), 1, False]],
        [[np.inf, -np.inf, np.nan], np.array([[0, -1, 1]]), (-0.0, 0.0)],
    ):
        _actions(*(a.to_entity_actions(rows, names) for a in adapters))
    for adapter in adapters:
        with pytest.raises(ValueError):
            adapter.to_entity_actions([["invalid"]], names)


def profile_transfer(sites=40, pairs=12):
    """Median paired milliseconds after layout and route warm-up, without simulation."""
    if sites < 1 or pairs < 1:
        raise ValueError("sites and pairs must be positive")
    env, payload, commands, names = _fixture(sites)
    adapters = _adapters(env)
    _read(adapters, payload)
    _read(adapters, payload)
    _actions(*(a.to_entity_actions(commands, names) for a in adapters))
    summary = {}
    for stage, method, args, check in (
        ("observations", "to_agent_observations", (payload,), _observations),
        ("actions", "to_entity_actions", (commands, names), _actions),
    ):
        calls = [getattr(a, method) for a in adapters]
        samples = [[], []]
        for i in range(pairs):
            payload["tables"]["building"][i % sites, 0] = i / pairs
            payload["edges"]["charger_to_ev_connected_mask"][i % sites] = i % 2
            commands[i % sites][0] = -i / pairs
            results = [None, None]
            for arm in (0, 1) if i % 2 == 0 else (1, 0):
                start = perf_counter_ns()
                results[arm] = calls[arm](*args)
                samples[arm].append((perf_counter_ns() - start) / 1e6)
            check(*results)
        summary[stage] = {"control_ms": median(samples[0]), "batch_ms": median(samples[1])}
    return summary
