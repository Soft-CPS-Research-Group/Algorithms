"""Signal snapshot identity, cached hashes and actual V5 dispatch. No training."""

from copy import deepcopy
from dataclasses import replace

import pytest
import torch

from algorithms.ti_marl.agent import TIMARL
from algorithms.ti_marl.runtime.forecasts import HORIZON, ForecastInputs
from tests.test_ti_marl_policy_runtime import agent_config, compile_snapshot
from tests.test_ti_marl_prefix import storage_site

NAME = "tm312-lab-gpu-reuse-72203"


def controller(path, name):
    config = agent_config(path)
    config["algorithm"]["hyperparameters"].update(
        method_variant="V5-Choice-Critic",
        hierarchy={"signal": "learned_per_site"},
    )
    if name is not None:
        config["metadata"] = {"run_name": name}
    return TIMARL(config)


@pytest.mark.parametrize(
    "name,enabled",
    [
        (NAME, True),
        (NAME + "-e3", True),
        ("tm312-lab-gpu-reuse-72204-e5", True),
        (None, False),
        (NAME + "-e6", False),
        (NAME + "\n", False),
        ("x" + NAME, False),
        ("tm312-lab-gpu-reuse-72202", False),
        ("tm312-lab-cpu-reuse-72203", False),
    ],
)
def test_explicit_run_name_only(tmp_path, name, enabled):
    assert controller(tmp_path, name)._reuse_signal_snapshot is enabled


@pytest.mark.parametrize("sample_curves", [False, True])
def test_exact_hash_rng_and_native_decisions(tmp_path, sample_curves):
    agent, base = storage_site(tmp_path / "storage")
    _, full = compile_snapshot(tmp_path / "meters", buildings=base.agent_ids)
    community = tuple(p for p in full.observation_parts if p.scope == "community")
    frame = ForecastInputs(900).snapshot(
        replace(base, observation_parts=base.observation_parts + community), {}, 0
    )
    ref = controller(tmp_path / "ref", None)
    fast = controller(tmp_path / "fast", NAME)
    original = ref._signal_snapshot(frame, training=sample_curves)
    successor = fast._signal_snapshot(frame, training=sample_curves)
    assert (
        successor.incentives_by_site
        and successor.incentives_by_site is not fast.manager.site_curves
    )
    digest = successor.snapshot_hash
    rng = deepcopy(fast.manager.rng.bit_generator.state)
    baseline = ref._signal_snapshot(original, training=sample_curves)
    actual = fast._signal_snapshot(successor, training=sample_curves)
    assert baseline is not original and actual is successor
    assert actual.snapshot_hash is digest
    assert actual == baseline and baseline.snapshot_hash == digest
    assert fast.manager.rng.bit_generator.state == ref.manager.rng.bit_generator.state == rng
    with torch.no_grad():
        a = agent.actor.eval()(baseline, deterministic=True)
        b = agent.actor.eval()(actual, deterministic=True)
    assert a.executed == b.executed and a.traces == b.traces
    assert a.diagnostics[base.agent_ids[0]]["verified"]
    commands = agent.command_builder.build(baseline, a.executed)
    assert commands and commands == agent.command_builder.build(actual, b.executed)


def test_refresh_for_link_loss_new_block_and_day(tmp_path):
    fast = controller(tmp_path / "fast", NAME)
    _, full = compile_snapshot(tmp_path / "meters", buildings=("Building_1", "Building_2"))
    frame = ForecastInputs(900).snapshot(full, {}, 0)
    first, second = frame.agent_ids
    fast.manager.peak.observe(0, 900, 2.0)
    previous = fast._signal_snapshot(frame, training=True)
    assert previous.measured_peak_kw == 8
    disconnected = replace(
        previous,
        observation_parts=tuple(
            replace(p, valid=False) if p.owner_agent_id == second and p.scope == "community" else p
            for p in previous.observation_parts
        ),
    )
    response = fast._signal_snapshot(disconnected, training=True)
    assert response is not disconnected
    assert tuple(response.incentives_by_site) == (first,)
    following = replace(previous, clock_seconds=86400)
    updated = fast._signal_snapshot(following, training=True)
    assert updated is not following and updated.measured_peak_kw == 0.0
    assert updated.incentives_by_site[first] != previous.incentives_by_site[first]
    assert set(updated.incentives_by_site) == {first, second}
    assert fast._signal_snapshot(updated, training=True) is updated


def test_reject_signed_zero_stale_common_curve_and_reordered_sites(tmp_path):
    fast = controller(tmp_path / "fast", NAME)
    _, base = compile_snapshot(tmp_path / "meters", buildings=("Building_1", "Building_2"))
    current = fast._signal_snapshot(ForecastInputs(900).snapshot(base, {}, 0), training=False)
    signed = dict.fromkeys(current.agent_ids, (-0.0,) * HORIZON)
    assert signed == current.incentives_by_site
    for stale in (
        replace(current, incentive=(0.1,) * HORIZON),
        replace(current, measured_peak_kw=-0.0),
        replace(current, incentives_by_site=signed),
        replace(
            current, incentives_by_site=dict(reversed(list(current.incentives_by_site.items())))
        ),
    ):
        result = fast._signal_snapshot(stale, training=False)
        assert result is not stale
        assert result.snapshot_hash == current.snapshot_hash
