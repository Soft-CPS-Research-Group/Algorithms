"""Causal forecasts, two physical clocks and the two economic accounts."""

import json
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
import torch

from algorithms.configuration.agents import TIMARLHierarchyConfig, TIMARLHyperparameters
from algorithms.ti_marl.agent import TIMARL
from algorithms.ti_marl.learning.community_signal import (
    CommunitySignal,
    ImportPeak,
    community_input,
    site_forecast_inputs,
)
from algorithms.ti_marl.policy.forecast_encoder import ForecastEncoder
from algorithms.ti_marl.runtime.forecasts import (
    ESTIMATED,
    HORIZON,
    PUBLISHED,
    ForecastInputs,
    IssuedForecastArchive,
)
from tests.test_ti_marl_policy_runtime import agent_config, compile_snapshot


def issued(site, **changes):
    return dict(
        {
            "site": site,
            "issued_at_seconds": 0,
            "received_at_seconds": 10,
            "valid_from_seconds": 0,
            "interval_seconds": 900,
            "price_eur_per_kwh": [0.30, 0.10] * 48,
            "published_price": [True] * 48 + [False] * 48,
            "solar_kw": [0.0] * HORIZON,
            "non_shiftable_kw": [2.0] * HORIZON,
        },
        **changes,
    )


def test_delivery_clock_revision_and_unknown_are_preserved(tmp_path):
    _, snapshot = compile_snapshot(tmp_path, buildings=("Building_1",))
    site = snapshot.agent_ids[0]
    feed = tmp_path / "predictor.jsonl"
    records = [
        issued(site),
        issued(site, issued_at_seconds=12, received_at_seconds=15),
        issued(site, issued_at_seconds=4, received_at_seconds=17),
    ]
    feed.write_text("\n".join(json.dumps(record) for record in reversed(records)))
    archive = IssuedForecastArchive(feed)
    assert not archive.at(9)
    assert archive.at(10)[site] == records[0]
    assert archive.at(18)[site] == records[1]
    frame = ForecastInputs(15).snapshot(snapshot, archive.at(18), 18)
    curve = frame.outlooks[0]
    assert curve.values[0][:2] == (0.30, 0.10)
    assert curve.quality[0][0] == PUBLISHED and curve.quality[0][95] == ESTIMATED
    shifted = replace(curve, policy_values=(curve.policy_values[0][::-1], *curve.policy_values[1:]))
    encoder = ForecastEncoder(16)
    before = encoder(frame, [site])
    after = encoder(replace(frame, outlooks=(shifted,)), [site])
    assert not torch.allclose(before, after)
    missing = ForecastInputs(15).snapshot(replace(snapshot, observation_parts=()), {}, 18)
    assert sum(sum(row) for row in missing.outlooks[0].quality) == 0


def test_safety_only_forecast_does_not_change_actor_or_coordinator_inputs(tmp_path):
    _, base = compile_snapshot(tmp_path, buildings=("Building_1",))
    site = base.agent_ids[0]
    template = next(part for part in base.parts_for(site) if part.sensor_type == "building_meter")
    forecast = replace(
        template, part_id="native-pv", observation_id="forecast_pv_next_1h",
        source_entity_id=site, values=(3.0,), valid=True, policy_input=False, use="safety_dependency",
    )

    def snapshot(value, allowed=False):
        source = replace(forecast, values=(value,), policy_input=allowed)
        return ForecastInputs(900).snapshot(
            replace(base, observation_parts=(*base.observation_parts, source)), {}, 0
        )

    low, high, admitted = snapshot(3.0), snapshot(99.0), snapshot(99.0, allowed=True)
    assert low.outlooks[0].values[2][4] == 3.0
    assert high.outlooks[0].values[2][4] == 99.0
    encoder = ForecastEncoder(8)
    assert torch.equal(encoder(low, (site,)), encoder(high, (site,)))
    assert not torch.equal(encoder(low, (site,)), encoder(admitted, (site,)))
    for features in (lambda frame: site_forecast_inputs(frame, (site,)), community_input):
        np.testing.assert_array_equal(features(low), features(high))
        assert not np.array_equal(features(low), features(admitted))


@pytest.mark.parametrize("dt", [15, 60, 900])
def test_meter_uses_interval_energy_and_manager_holds_curve_for_quarter_hour(tmp_path, dt):
    _, base = compile_snapshot(tmp_path, buildings=("Building_1",))
    one = ForecastInputs(dt).snapshot(base, {}, 0)
    options = TIMARLHierarchyConfig(signal="learned", training_phase="coordinator").model_dump()
    manager = CommunitySignal(options, 16, "cpu", 21, 0.99)
    first = manager.curve_for(one, True)
    for second in range(0, 900, dt):
        snapshot = replace(one, clock_seconds=second)
        assert manager.curve_for(snapshot, True) == first
        increment = manager.peak.observe(second, dt, dt / 3600 * 4)
        manager.observe_reward(-dt / 3600, dt)
    assert increment == pytest.approx(4)
    assert len(manager.decisions) == 1 and manager.decisions[0].duration == 900
    next_curve = manager.curve_for(replace(one, clock_seconds=900), True)
    assert next_curve != first
    manager.observe_reward(-1.0, dt)
    before = manager.network.location.weight.detach().clone()
    assert manager.finish()["TI_MARL/manager_blocks"] == 2
    assert not torch.equal(manager.network.location.weight, before)


def test_partial_quarter_is_not_a_peak_and_new_day_resets():
    peak = ImportPeak()
    assert peak.observe(86340, 60, 1.0) == 0.0
    assert peak.observe(86400, 900, 1.5) == pytest.approx(6.0)
    assert peak.observe(87300, 900, 1.0) == 0.0
    assert peak.observe(172800, 900, 0.5) == pytest.approx(2.0)


def test_per_site_coordinator_keeps_site_identity_and_replays_its_distribution(tmp_path):
    _, base = compile_snapshot(tmp_path, buildings=("Building_1", "Building_2"))
    frame = ForecastInputs(900).snapshot(base, {}, 0)
    first, second = frame.outlooks
    second = replace(
        second, policy_values=(second.policy_values[0], (7.0,) * 96, second.policy_values[2]),
        policy_quality=(second.policy_quality[0], (2,) * 96, second.policy_quality[2]),
    )
    frame = replace(frame, outlooks=(first, second))
    options = TIMARLHierarchyConfig(signal="learned_per_site").model_dump()
    manager = CommunitySignal(options, 16, "cpu", 21, 0.99)
    curves = manager.curves_for(frame, training=True)
    assert set(curves) == set(frame.agent_ids)
    assert all(len(curve) == 96 for curve in curves.values())
    assert curves[first.site] != curves[second.site]
    swapped = replace(frame, agent_ids=frame.agent_ids[::-1], outlooks=(second, first))
    assert manager.curves_for(swapped, training=True) == curves
    assert not manager.decisions

    options["training_phase"] = "coordinator"
    manager = CommunitySignal(options, 16, "cpu", 21, 0.99)
    curves = manager.curves_for(frame, training=False)
    manager.reset()
    assert manager.curves_for(swapped, training=False) == curves
    assert curves[first.site] != curves[second.site]
    manager.reset()
    manager.curves_for(frame, training=True)
    decision = manager.decisions[0]
    with torch.no_grad():
        distribution, _ = manager.network(torch.as_tensor(decision.inputs))
        scores = distribution.log_prob(torch.as_tensor(decision.raw)).sum(-1)
    assert scores.tolist() == pytest.approx(decision.old_log_prob.tolist())
    manager.observe_reward(-0.2, 900)
    following = replace(frame, clock_seconds=900, agent_ids=(first.site,), outlooks=(first,))
    assert set(manager.curves_for(following, training=True)) == {first.site}
    manager.observe_reward(0.7, 900)
    assert manager.finish()["TI_MARL/manager_blocks"] == 2


def test_coordinator_receives_only_forecasts_from_permitted_live_links(tmp_path):
    _, base = compile_snapshot(tmp_path, buildings=("Building_1", "Building_2"))
    forecast = {site: issued(site, received_at_seconds=0, solar_kw=[7.0] * HORIZON) for site in base.agent_ids}
    frame = ForecastInputs(900).snapshot(base, forecast, 0)
    first, second = frame.agent_ids
    community_parts = tuple(
        replace(part, valid=part.owner_agent_id == first) if part.scope == "community" else part
        for part in frame.observation_parts
    )
    frame = replace(frame, observation_parts=community_parts)
    controller = object.__new__(TIMARL)
    controller.forecast_sharing_sites = None
    visible = controller._coordinator_snapshot(frame)
    assert visible.agent_ids == (first,)
    assert tuple(row.site for row in visible.outlooks) == (first,)
    assert visible.outlooks[0].values[2][4] == 7.0
    controller.forecast_sharing_sites = [second]
    withheld = controller._coordinator_snapshot(frame)
    assert withheld.agent_ids == (first,)
    assert tuple(row.site for row in withheld.outlooks) == (first,)
    assert not hasattr(withheld, "observation_parts")
    one = site_forecast_inputs(withheld, (first,)).reshape(1, 6, HORIZON)
    assert np.count_nonzero(one[:, (1, 2, 4, 5)]) == 0
    assert np.count_nonzero(one[:, 3]) > 0  # The common tariff remains available.
    assert frame.outlooks[0].policy_values[2][4] == 7.0  # The local actor keeps its own outlook.
    assert len(frame.outlooks) == 2
    diagnostics_only = replace(frame, observation_parts=tuple(
        replace(part, valid=True, use="trace_only") if part.scope == "community" else part
        for part in frame.observation_parts
    ))
    assert controller._coordinator_snapshot(diagnostics_only).agent_ids == ()


@pytest.mark.parametrize("kind", ["learned_per_site", "learned_common"])
def test_coordinator_withdraws_held_curves_after_link_loss(tmp_path, kind):
    _, base = compile_snapshot(tmp_path, buildings=("Building_1", "Building_2"))
    frame = ForecastInputs(900).snapshot(base, {}, 0)
    first, second = frame.agent_ids
    config = agent_config(tmp_path / "controller")
    config["algorithm"]["hyperparameters"].update(
        method_variant="V5-Choice-Critic",
        hierarchy={"signal": kind, "forecast_sharing_sites": []},
    )
    controller = TIMARL(config)
    linked = replace(frame, incentive=(0.1,) * HORIZON)
    first_signal = controller._signal_snapshot(linked, training=True)
    assert set(first_signal.incentives_by_site) == {first, second}
    assert len(controller.manager.decisions) == 0
    disconnected = replace(linked, clock_seconds=60, observation_parts=tuple(
        replace(part, valid=False) if part.owner_agent_id == second and part.scope == "community" else part
        for part in linked.observation_parts
    ))
    next_signal = controller._signal_snapshot(disconnected, training=True)
    assert next_signal.incentives_by_site == {first: first_signal.incentives_by_site[first]}
    assert next_signal.incentive == ()  # No common signal to fall back to for the disconnected site.
    assert not controller.manager.decisions
    returned = controller._signal_snapshot(replace(linked, clock_seconds=900), training=True)
    assert set(returned.incentives_by_site) == {first, second}


def test_coordinator_checkpoint_switch_preserves_the_prepared_site_policy(tmp_path):
    config = agent_config(tmp_path / "agent")
    config["algorithm"]["hyperparameters"].update(
        method_variant="V5-Choice-Critic", hierarchy={"signal": "learned_per_site"}
    )
    prepared = TIMARL(config)
    path = prepared.save_checkpoint(str(tmp_path / "prepared"), 0)
    coordinator_config = deepcopy(config)
    coordinator_config["algorithm"]["hyperparameters"]["hierarchy"]["training_phase"] = "coordinator"
    coordinator = TIMARL(coordinator_config)
    with pytest.raises(RuntimeError, match="prepared site-policy"):
        coordinator.on_episode_start(episode=0, training=True)
    coordinator.load_checkpoint(path)
    with pytest.raises(RuntimeError, match="prepared site-policy"):
        coordinator.on_episode_start(episode=0, training=True)
    prepared._latest_training_metrics["TI_MARL/train_incentivised_updates"] = 1.0
    prepared._record_site_preparation()
    coordinator.load_checkpoint(prepared.save_checkpoint(str(tmp_path / "prepared"), 1))
    with pytest.raises(RuntimeError, match="trained coordinator"):
        coordinator.on_episode_start(episode=0, training=False)
    coordinator.on_episode_start(episode=0, training=True)
    _, base = compile_snapshot(tmp_path / "frame", buildings=("Building_1",))
    frame = ForecastInputs(900).snapshot(base, {}, 0)
    coordinator.manager.curves_for(frame, training=True)
    coordinator.manager.observe_reward(1.0, 900)
    coordinator.on_episode_end(episode=0, training=True)
    restored = TIMARL(coordinator_config)
    restored.load_checkpoint(coordinator.save_checkpoint(str(tmp_path / "manager"), 1))
    restored.on_episode_start(episode=1, training=False)
    for key, weight in prepared.actor.state_dict().items():
        assert torch.equal(restored.actor.state_dict()[key], weight)
    assert restored.manager.curves_for(frame, training=False) == coordinator.manager.curves_for(
        replace(frame, clock_seconds=900), training=False
    )


def test_local_virtual_cost_is_incremental_and_manager_settles_real_tariff():
    from types import SimpleNamespace

    controller = object.__new__(TIMARL)
    controller.reward_profile = "settlement_smoke"
    controller.reward_penalties = None
    controller.reference_sites = 2
    controller.manager = SimpleNamespace(phase="local")
    controller._transition_info = {
        "reward_components": {
            "community": {"community_settlement_cost_total": 0.4},
            "per_agent": [
                {"community_grid_import_energy": 2.0, "battery_throughput": 0},
                {"community_grid_import_energy": 1.0, "battery_throughput": 0},
            ],
        }
    }
    controller._latest_diagnostics = {}
    controller._pending = None
    controller.realised_reward = None
    current = SimpleNamespace(incentives_by_site={"A": (0.05,), "B": (-0.02,)}, agent_ids=("A", "B"))
    real, shaping = controller._thesis_rewards(current, [-0.4, 0])
    assert real == -0.2 and shaping == {"A": -0.05, "B": 0.01}
    controller.manager.phase = "coordinator"
    assert controller._thesis_rewards(current, [-0.4, 0]) == (real, {})


def test_native_settlement_has_priority_and_incentives_bind_by_site():
    from types import SimpleNamespace

    from algorithms.ti_marl.runtime.reward_feedback import SoftCPSRewardFeedback

    controller = object.__new__(TIMARL)
    controller.reward_profile = "settlement_smoke"
    controller.reward_penalties = None
    controller.reference_sites = 3
    controller.manager = SimpleNamespace(phase="local")
    controller._transition_info = {
        "reward_components": {
            "community": {"community_settlement_cost_total": 0.0},
            "per_agent": [
                {"community_grid_import_energy": 0.5, "battery_throughput": 0},
                {"community_grid_import_energy": 0.5, "battery_throughput": 0},
            ],
        },
    }
    native = SimpleNamespace(
        time_step=1, topology_mode="static", buildings=[],
        _community_market_settlement_history=[[
            {"building": "B", "grid_import_kwh": 1.0, "grid_export_kwh": 0.0, "settled_cost_eur": 0.0},
            {"building": "A", "grid_import_kwh": 0.0, "grid_export_kwh": 2.0, "settled_cost_eur": -0.2},
        ]],
    )
    controller._transition_info.update(SoftCPSRewardFeedback().transition_info(native, 0, {}))
    controller._latest_diagnostics = {}
    controller._pending = controller.realised_reward = None
    current = SimpleNamespace(
        incentives_by_site={"A": (0.06,), "B": (0.06,)}, agent_ids=("A", "B"),
    )
    real, shaping = controller._thesis_rewards(current, [])
    assert real == pytest.approx(0.2 / 3)
    assert shaping == pytest.approx({"A": 0.0, "B": -0.02})


def test_common_coordinator_matches_per_site_inputs_and_resolution(tmp_path):
    _, base = compile_snapshot(tmp_path)
    snapshot = ForecastInputs(900).snapshot(base, {}, 0)
    common, per_site = (
        CommunitySignal(
            TIMARLHierarchyConfig(signal=kind, training_phase="coordinator").model_dump(),
            16, "cpu", 22, 0.99,
        )
        for kind in ("learned_common", "learned_per_site")
    )
    common.network.load_state_dict(per_site.network.state_dict())
    shared = common.curves_for(snapshot, training=True)
    per_site.curves_for(snapshot, training=True)
    assert set(shared) == set(snapshot.agent_ids)
    assert len(set(shared.values())) == 1
    assert len(next(iter(shared.values()))) == 96
    assert common.decisions[0].raw.shape == (96,)
    assert per_site.decisions[0].raw.shape == (len(snapshot.agent_ids), 96)
    assert (common.decisions[0].inputs == per_site.decisions[0].inputs).all()


def test_export_fallback_uses_rated_solar_at_missing_lead(tmp_path):
    from types import SimpleNamespace

    from algorithms.ti_marl.contracts.models import LocalConstraint
    from algorithms.ti_marl.runtime.forecasts import SiteOutlook, reservation_envelopes
    from algorithms.ti_marl.runtime.reservation import SiteReservation
    from algorithms.ti_marl.runtime.reservation_inputs import PowerLimit, SiteInputs
    from algorithms.ti_marl.runtime.reservation_solver import ReservationInfeasible
    from tests.test_ti_marl_reservation import example

    _, base = compile_snapshot(tmp_path, buildings=("Building_1",))
    site = base.agent_ids[0]
    export = LocalConstraint("export", site, "export_headroom_kw", upper_bound=3.0)
    missing = SiteOutlook(site, ((0.0, 0.0),) * 3, ((0, 0),) * 3)
    frame = replace(ForecastInputs(900).snapshot(base, {}, 0), constraints=(export,), outlooks=(missing,))
    registry = SimpleNamespace(for_agent=lambda _: SimpleNamespace(
        constraints={"grid_export": {"max": 3.0}, "pv_generation": {"max": 8.0}},
    ))
    bounds = reservation_envelopes(frame, registry, None)["export"]
    # The meter pair in this fixture implies a tighter 1 kW export connection.
    assert bounds == (-7.0, -7.0)
    assert reservation_envelopes(replace(frame, observation_parts=()), registry, None)["export"] == (-5.0, -5.0)
    car = replace(example().equipment[0], deadline_seconds=1800)
    limits = (
        PowerLimit("import", {"A": 1.0}, "import", 7.0, (7.0, 0.0)),
        PowerLimit("export", {"A": 1.0}, "export", 3.0, bounds, scope="site"),
    )
    with pytest.raises(ReservationInfeasible):
        SiteReservation.plan(SiteInputs((car,), limits), allow_partial_forecast_horizon=False)


def test_missing_passive_import_is_uncertified_without_a_declared_bound(tmp_path):
    from types import SimpleNamespace

    from algorithms.ti_marl.contracts.models import LocalConstraint
    from algorithms.ti_marl.runtime.forecasts import SiteOutlook, reservation_envelopes
    from algorithms.ti_marl.runtime.reservation_inputs import read_site_inputs
    from algorithms.ti_marl.runtime.reservation_solver import ReservationUnavailable

    _, base = compile_snapshot(tmp_path, buildings=("Building_1",))
    site = base.agent_ids[0]
    limits = (LocalConstraint("import", site, "charging_headroom_kw", upper_bound=7.0),)
    missing = SiteOutlook(site, ((0.0, 0.0),) * 3, ((0, 0),) * 3)
    frame = replace(
        ForecastInputs(900).snapshot(base, {}, 0),
        action_groups=(), constraints=limits, outlooks=(missing,),
    )
    declarations = {"grid_import": {"max": 7.0}}
    registry = SimpleNamespace(for_agent=lambda _: SimpleNamespace(constraints=declarations))
    frame = replace(frame, reservation_envelopes=reservation_envelopes(frame, registry, None))
    limit = read_site_inputs(frame, site, 900, 0.05).limits[0]
    with pytest.raises(ReservationUnavailable, match="passive import"):
        limit.at(900)
    declarations["non_controllable_demand"] = {"max": 8.0}
    assert reservation_envelopes(frame, registry, None)["import"] == (-2.0, -2.0)
    assert reservation_envelopes(replace(frame, observation_parts=()), registry, None)["import"] == (-1.0, -1.0)


def test_net_quarter_hour_counts_export_before_setting_peak():
    meter = ImportPeak()
    assert meter.observe(0, 450, 0.75, 0) == 0
    assert meter.observe(450, 450, 0, 0.75) == 0
    assert meter.peak == 0


def test_relative_day_keeps_both_partial_quarters(tmp_path):
    _, snapshot = compile_snapshot(tmp_path, buildings=("Building_1",))
    site = snapshot.agent_ids[0]
    record = issued(site, valid_from_seconds=840, solar_kw=[6.0] * 96)
    frame = ForecastInputs(60).snapshot(snapshot, {site: record}, 840)
    assert len(frame.outlooks[0].values[2]) == 97
    assert frame.outlooks[0].values[2][-1] == 6.0
    assert ForecastEncoder(8)(frame, [site]).shape == (1, 8)


def test_negative_physical_margin_on_wired_phase_and_zero_on_unconnected_phase(tmp_path):
    from types import SimpleNamespace

    from algorithms.ti_marl.contracts.models import LocalConstraint
    from algorithms.ti_marl.runtime.forecasts import reservation_envelopes

    _, base = compile_snapshot(tmp_path, buildings=("Building_1",))
    site = base.agent_ids[0]
    record = issued(site, non_shiftable_kw=[3.0] * 96)
    curve = ForecastInputs(900).snapshot(base, {site: record}, 900)
    ids = ["Building_1:charging_phase_L1_headroom_kw", "Building_1:charging_phase_L2_headroom_kw"]
    limits = tuple(LocalConstraint(i, site, "charging_phase_headroom_kw") for i in ids)
    registry = SimpleNamespace(
        for_agent=lambda _: SimpleNamespace(
            constraints={
                "phase_import": {"max": {"L1": 2.0, "L2": 0.0}},
                "background_phase_weights": {"L1": 1.0, "L2": 0.0},
            }
        )
    )
    result = reservation_envelopes(replace(curve, constraints=limits), registry, 0.1)
    assert result[ids[0]][0] == pytest.approx(-1.1)
    assert result[ids[1]][0] == 0.0


def test_thesis_reward_default_and_explicit_environment_control():
    base = {"typed_interfaces_dir": "interfaces"}
    assert TIMARLHyperparameters(**base).operating_reward == "environment"
    assert (
        TIMARLHyperparameters(**base, method_variant="v2").operating_reward
        == "thesis_common_reward_v1"
    )
    hierarchical = TIMARLHyperparameters(**base, method_variant="v2", hierarchy={})
    assert hierarchical.operating_reward == "thesis_common_reward_v1"
    assert (
        TIMARLHyperparameters(
            **base, method_variant="v2", operating_reward="environment"
        ).operating_reward
        == "environment"
    )


def test_archive_replays_previous_episode_after_recent_reads(tmp_path):
    path = tmp_path / "deliveries.jsonl"
    rows = [issued("A"), issued("B"), issued("A", issued_at_seconds=400, received_at_seconds=410)]
    path.write_text("\n\n".join(json.dumps(row) for row in rows))
    archive = IssuedForecastArchive(path)
    assert archive.at(411) == {"A": rows[2], "B": rows[1]}
    assert archive.at(410) == archive.at(411)
    assert archive.at(100) == {"A": rows[0], "B": rows[1]}
    assert archive.at(0) == {}


def test_archive_is_published_only_after_complete_generation(tmp_path):
    from scripts.prepare_ti_marl_forecasts import new_archive

    path = tmp_path / "deliveries.jsonl"
    with pytest.raises(ValueError):
        with new_archive(path) as stream:
            stream.write("partial")
            raise ValueError("invalid physical record")
    assert not list(tmp_path.iterdir())
    with new_archive(path) as stream:
        stream.write("complete")
    with pytest.raises(FileExistsError):
        with new_archive(path):
            pass
    assert path.read_text() == "complete"


@pytest.mark.parametrize("dt", [15, 60, 900])
@pytest.mark.parametrize("adaptive", [False, True])
def test_measured_forecast_error_is_logged_with_frozen_or_adaptive_reservations(tmp_path, dt, adaptive):
    from types import SimpleNamespace

    from algorithms.ti_marl.contracts.models import LocalConstraint
    from algorithms.ti_marl.runtime.forecasts import reservation_envelopes

    _, base = compile_snapshot(tmp_path, buildings=("Building_1",))
    site = base.agent_ids[0]
    template = base.observation_parts[0]
    start = 900
    limit = LocalConstraint("site_import", site, "charging_headroom_kw")
    base = replace(base, constraints=(limit,))
    registry = SimpleNamespace(
        for_agent=lambda _: SimpleNamespace(constraints={"grid_import": {"max": 12}})
    )
    # Only estimates seen before delivery are eligible. The new issue at
    # 00:15 revises its own current quarter downward, after the cutoff.
    first = issued(
        site,
        issued_at_seconds=0,
        received_at_seconds=0,
        non_shiftable_kw=[1.0] * 96,
        solar_kw=[3.0] * 96,
        calibration_error_kw=[0.5, 0.5],
        calibration_end_seconds=0,
    )
    revised = issued(
        site,
        issued_at_seconds=start,
        received_at_seconds=start,
        non_shiftable_kw=[4.0] * 96,
        solar_kw=[1.0] * 96,
        calibration_error_kw=[0.1, 0.2],
        calibration_end_seconds=0,
    )
    feed = ForecastInputs(dt, adaptive_reservation_error=adaptive)
    expected_margin = (3.0, 2.0) if adaptive else (0.5, 0.5)
    for now in range(0, 3 * 900 + 1, dt):
        demand = 4.0
        # Metered values vary within the quarter. Their time average is 4 kW.
        if dt < 900 and start <= now < 2 * start:
            demand += (now - start + dt / 2 - 450) / 450
        values = {"non_shiftable_load": demand * dt / 3600, "pv_power_kw": 1.0}
        parts = tuple(
            replace(
                template,
                owner_agent_id=site,
                sensor_id="self",
                observation_id=key,
                values=(val,),
                valid=True,
                age_seconds=0,
                estimated=False,
            )
            for key, val in values.items()
        )
        base = replace(base, observation_parts=parts)
        issue = first if now < start else revised
        snapshot = feed.snapshot(base, {site: issue}, now)
        # The transition and next decision can carry exactly the same reading.
        assert feed.snapshot(base, {site: issue}, now).outlooks == snapshot.outlooks
        row = snapshot.outlooks[0]
        if now < 2 * start:
            assert row.calibration_error_kw == (0.5, 0.5)
        elif now == 2 * start:
            assert row.residual_block_start_seconds == start
            assert row.prediction_as_of_seconds == start - dt
            assert row.residual_kw == pytest.approx((3.0, -2.0))
            assert row.calibration_error_kw == pytest.approx(expected_margin)
            assert reservation_envelopes(snapshot, registry, None)["site_import"][0] == pytest.approx(
                5.0 if adaptive else 8.0
            )
        elif now == 3 * start:
            assert row.residual_kw == pytest.approx((0.0, 0.0))
            assert row.calibration_error_kw == pytest.approx(expected_margin)


def test_no_physical_feedback_from_missing_measurements_or_predictions(tmp_path):
    from algorithms.ti_marl.runtime.forecasts import MISSING

    _, base = compile_snapshot(tmp_path, buildings=("Building_1",))
    site = base.agent_ids[0]
    template = base.observation_parts[0]
    first = issued(site, received_at_seconds=0, non_shiftable_kw=[1.0] * 96, solar_kw=[None] * 96)
    feed = ForecastInputs(60)
    for now in range(0, 1801, 60):
        # Lose one load reading midway through the target quarter. Estimated
        # and stale readings do not complete the observed energy.
        observed = replace(
            template,
            owner_agent_id=site,
            sensor_id="self",
            observation_id="non_shiftable_load",
            values=(0.1,),
            valid=True,
            estimated=now == 1140,
            age_seconds=60 if now == 1200 else 0,
        )
        base = replace(base, observation_parts=(observed,))
        row = feed.snapshot(base, {site: first}, now).outlooks[0]
    assert row.residual_kw == (None, None)
    assert row.quality[2][0] == MISSING
    assert row.calibration_error_kw is None
    assert row.max_abs_residual_kw == (0.0, 0.0)
    # Measuring a real error still cannot establish a calibrated bound.
    for now in range(1860, 2701, 60):
        row = feed.snapshot(base, {site: first}, now).outlooks[0]
    assert row.residual_kw[0] == pytest.approx(5.0)
    assert row.calibration_error_kw is None
    assert ForecastInputs(60).snapshot(base, {site: first}, 0).outlooks[0].max_abs_residual_kw == (
        0.0,
        0.0,
    )


@pytest.mark.parametrize("dt", [15, 60, 900])
def test_lagged_softcps_pv_belongs_to_the_completed_interval(tmp_path, dt):
    _, base = compile_snapshot(tmp_path, buildings=("Building_1",))
    site = base.agent_ids[0]
    meter = replace(
        base.observation_parts[0],
        owner_agent_id=site,
        sensor_id="self",
        observation_id="pv_power_kw",
        valid=True,
        age_seconds=0,
        estimated=False,
    )
    record = issued(site, received_at_seconds=0, solar_kw=[2.0] * 96)
    feed = ForecastInputs(dt)
    for now in range(0, 1801, dt):
        # The burst in the last interval of the quarter appears at 00:30.
        value = 900.0 / dt if now == 1800 else 0.0
        snapshot = replace(base, observation_parts=(replace(meter, values=(value,)),))
        curve = feed.snapshot(
            snapshot, {site: record}, now, pv_lag_steps=1 if now else None
        ).outlooks[0]
    assert curve.residual_block_start_seconds == 900
    assert curve.residual_kw == (None, -1.0)


def test_manager_discounts_on_the_same_configured_physical_clock_as_the_local_policy():
    from types import SimpleNamespace

    options = TIMARLHierarchyConfig(signal="learned", training_phase="coordinator").model_dump()
    manager = CommunitySignal(options, 16, "cpu", 42, 0.81, timebase_seconds=60)
    decision = SimpleNamespace(duration=0.0, reward=0.0)
    manager.decisions = [decision]
    manager.observe_reward(1.0, 30)
    manager.observe_reward(1.0, 30)
    assert decision.reward == pytest.approx(1.9)


def test_prepared_meter_forecast_is_causal_and_keeps_the_price_feed(tmp_path):
    import numpy as np
    import pandas as pd

    from scripts.prepare_ti_marl_forecasts import MeterForecaster, prepare

    issue, fit_end, calibration_end = 864, 800, 830
    steps = np.arange(issue + 98)
    daylight = np.maximum(0, np.sin((steps % 96 - 22) * np.pi / 48))
    physical = pd.DataFrame(
        {
            "non_shiftable_load": 0.1 + (steps % 21) / 80,
            "solar_generation": daylight * (1 + (steps // 96) / 4),
        }
    ).astype("float32")
    meter_file = tmp_path / "meters.parquet"
    physical.to_parquet(meter_file)
    tariff = {"electricity_pricing": steps / 900}
    tariff.update({f"electricity_pricing_predicted_{i}": steps / 1100 + i for i in (1, 2, 3)})
    pd.DataFrame(tariff).to_parquet(tmp_path / "price.parquet")
    schema = tmp_path / "schema.json"
    schema.write_text(
        json.dumps(
            {
                "seconds_per_time_step": 900,
                "simulation_end_time_step": int(steps[-1]),
                "buildings": {
                    "site": {
                        "energy_simulation": meter_file.name,
                        "pricing": "price.parquet",
                        "pv": {"attributes": {"generation_mode": "absolute"}},
                    }
                },
            }
        )
    )

    def issue_record(filename, **kwargs):
        path = tmp_path / filename
        prepare(schema, path, issue, issue, **kwargs)
        return json.loads(path.read_text())

    prior = issue_record("prior.jsonl")
    fitted = issue_record("fitted.jsonl", meter_fit_end=fit_end, calibration_end=calibration_end)
    assert IssuedForecastArchive(tmp_path / "fitted.jsonl").at(issue * 900)["site"] == fitted
    assert fitted["price_eur_per_kwh"] == prior["price_eur_per_kwh"]
    np.testing.assert_allclose(
        prior["solar_kw"], 4 * physical.solar_generation.iloc[issue - 96 : issue]
    )
    assert len(fitted["solar_kw"]) == len(fitted["non_shiftable_kw"]) == 96
    assert min(fitted["solar_kw"] + fitted["non_shiftable_kw"]) >= 0
    assert fitted["solar_kw"] != prior["solar_kw"]
    meters = physical.to_numpy() * 4
    model = MeterForecaster.fit(meters[:fit_end], fit_end)
    origins = np.arange(fit_end, calibration_end - 1)
    errors = meters[origins + 1] - model.predict(meters, origins, 1)
    np.testing.assert_allclose(fitted["calibration_error_kw"], 1.1 * np.abs(errors).max(axis=0))
    physical.loc[issue:, :] = 75.0
    physical.to_parquet(meter_file)
    assert (
        issue_record("changed.jsonl", meter_fit_end=fit_end, calibration_end=calibration_end)
        == fitted
    )
    with pytest.raises(ValueError, match="before the first issue"):
        issue_record("future.jsonl", meter_fit_end=issue + 1)
    with pytest.raises(ValueError, match="after fitting"):
        issue_record("overlap.jsonl", meter_fit_end=fit_end, calibration_end=fit_end + 1)


def test_weather_nowcast_obeys_issue_and_fit_cutoffs(tmp_path):
    import json

    import numpy as np
    import pandas as pd

    from scripts.prepare_ti_marl_forecasts import prepare
    from scripts.ti_marl_weather_pv import WEATHER_COLUMNS, WeatherPV

    fit_end, issue = 2304, 2330
    t = np.arange(issue + 100)
    daylight = np.maximum(0, np.sin(2 * np.pi * (t % 96 - 24) / 96))
    pv = daylight * (3 + t % 5 / 10)
    w = pd.DataFrame({col: daylight * (100 + i) for i, col in enumerate(WEATHER_COLUMNS)})
    model = WeatherPV.fit(pv[:fit_end], w.iloc[:fit_end], fit_end)
    reference = model.predict(pv, w, [issue])
    pv_moved = pv.copy()
    pv_moved[issue:] += 100
    later_weather = w.copy()
    later_weather.iloc[issue + 1 :] += 100
    extended = WeatherPV.fit(pv_moved, later_weather, fit_end)
    np.testing.assert_equal(model.weights, extended.weights)
    np.testing.assert_equal(extended.predict(pv_moved, later_weather, [issue]), reference)

    series = pd.DataFrame({"non_shiftable_load": 0.2 + t % 4, "solar_generation": pv / 4})
    series.to_parquet(tmp_path / "meter.parquet")
    w.to_parquet(tmp_path / "weather.parquet")
    tariff = pd.DataFrame({"electricity_pricing": t * 0.001})
    for j in (1, 2, 3):
        tariff[f"electricity_pricing_predicted_{j}"] = t * 0.002
    tariff.to_parquet(tmp_path / "tariff.parquet")
    schema = tmp_path / "schema.json"
    schema.write_text(
        json.dumps(
            {
                "seconds_per_time_step": 900,
                "simulation_end_time_step": int(t[-1]),
                "buildings": {
                    "home": {
                        "energy_simulation": "meter.parquet",
                        "weather": "weather.parquet",
                        "pricing": "tariff.parquet",
                        "pv": {"attributes": {"generation_mode": "absolute"}},
                    }
                },
            }
        )
    )
    previous = tmp_path / "previous.jsonl"
    updated = tmp_path / "updated.jsonl"
    prepare(schema, previous, issue, issue, meter_fit_end=900)
    prepare(
        schema,
        updated,
        issue,
        issue,
        meter_fit_end=900,
        weather_fit_end=fit_end,
        calibration_end=issue,
    )
    before, after = (json.loads(p.read_text()) for p in (previous, updated))
    assert before["price_eur_per_kwh"] == after["price_eur_per_kwh"]
    for channel in ("non_shiftable_kw", "solar_kw"):
        assert before[channel][0] == after[channel][0]
        assert before[channel][13:] == after[channel][13:]
    assert before["non_shiftable_kw"][2:] == after["non_shiftable_kw"][2:]
    medium = WeatherPV.fit(pv, w, fit_end, 8)
    expectation = medium.predict(pv, w, [issue])[0]
    assert after["solar_kw"][8] == pytest.approx(
        (before["solar_kw"][8] + expectation) / 2, abs=1e-5
    )
    assert medium.predict(pv_moved, later_weather, [issue])[0] == pytest.approx(expectation)
    assert after["non_shiftable_kw"][1] == pytest.approx(series.non_shiftable_load.iat[issue - 1] * 4)
    assert after["solar_kw"][1] == pytest.approx(reference[0], abs=1e-5)
    origins = np.arange(fit_end, issue - 1)
    err_load = 4 * (
        series.non_shiftable_load.to_numpy()[origins + 1]
        - series.non_shiftable_load.to_numpy()[origins - 1]
    )
    err_pv = pv[origins + 1] - model.predict(pv, w, origins)
    np.testing.assert_allclose(
        after["calibration_error_kw"], 1.1 * np.abs([err_load, err_pv]).max(axis=1), atol=1e-5
    )
    with pytest.raises(ValueError, match="after fitting"):
        prepare(
            schema,
            tmp_path / "invalid",
            issue,
            issue,
            weather_fit_end=fit_end,
            calibration_end=fit_end,
        )


def test_paired_export_requires_contiguous_same_lead_evidence_and_preserves_floors(tmp_path):
    from types import SimpleNamespace

    from algorithms.ti_marl.contracts.models import LocalConstraint
    from algorithms.ti_marl.runtime.forecasts import reservation_envelopes

    _, base = compile_snapshot(tmp_path, buildings=("Building_1",))
    site = base.agent_ids[0]
    template = base.observation_parts[0]
    feed = ForecastInputs(900, metered_export_reserve=True)
    limits = tuple(
        LocalConstraint(key, site, kind)
        for key, kind in (
            ("export", "export_headroom_kw"),
            ("site_import", "charging_headroom_kw"),
            ("s:export_phase_L1_kw", "export_phase_headroom_kw"),
            ("s:export_phase_L2_kw", "export_phase_headroom_kw"),
        )
    )
    spec = {
        "grid_export": {"max": 8},
        "grid_import": {"max": 10},
        "phase_export": {"max": {"L1": 3, "L2": 5}},
        "background_phase_weights": {"L1": 1 / 3},
    }
    registry = SimpleNamespace(for_agent=lambda _: SimpleNamespace(constraints=spec))
    # Both meters jump together. Underprediction of net export is zero at lead
    # one, and 2 kW at lead two. The individual absolute errors reach 6 kW.
    for block in range(103):
        now = 900 * block
        demand = 4 if block % 2 == 0 else 10
        lagged_solar = 5 if (block - 1) % 2 == 0 else 11
        obs = tuple(
            replace(
                template,
                sensor_id="self",
                observation_id=key,
                owner_agent_id=site,
                values=(value,),
                valid=not (block == 101 and key == "pv_power_kw"),
                estimated=False,
                age_seconds=0,
            )
            for key, value in (("non_shiftable_load", demand / 4), ("pv_power_kw", lagged_solar))
        )
        site_data = replace(base, constraints=limits, observation_parts=obs)
        solar = [5.0] * 96
        solar[2] = 3.0
        record = issued(
            site,
            issued_at_seconds=now,
            received_at_seconds=now,
            valid_from_seconds=now,
            non_shiftable_kw=[4.0] * 96,
            solar_kw=solar,
            calibration_error_kw=[0.2, 0.3],
            calibration_end_seconds=0,
        )
        snap = feed.snapshot(site_data, {site: record}, now, error_kw=0.1, pv_lag_steps=1)
        curve = snap.outlooks[0]
        if block == 96:
            assert curve.passive_export_error_kw[0] is None
        elif block == 99:
            assert curve.passive_export_error_kw[:2] == pytest.approx((0.5, 2.0))
            again = feed.snapshot(site_data, {site: record}, now, error_kw=0.1, pv_lag_steps=1)
            assert again.outlooks == snap.outlooks
            bounds = reservation_envelopes(snap, registry, 0.1)
            assert bounds["export"][1:3] == pytest.approx((0.0, 0.0))
            assert bounds["s:export_phase_L1_kw"][1] == pytest.approx(0.0)
            # Even higher certified capacity never increases ordinary export headroom.
            spec["grid_export"]["max"] = 15
            assert reservation_envelopes(snap, registry, 0.1)["export"][1] == pytest.approx(4.0)
            assert bounds["s:export_phase_L2_kw"][1] == pytest.approx(-6)
            assert bounds["site_import"][1] == pytest.approx(0)
        elif block == 100:
            missing = dict(record, solar_kw=[5.0, None] + solar[2:])
            assert (
                feed.snapshot(site_data, {site: missing}, now, error_kw=0.1, pv_lag_steps=1)
                .outlooks[0]
                .passive_export_error_kw[0]
                is None
            )
        elif block > 100:
            assert all(v is None for v in curve.passive_export_error_kw)
    assert ForecastInputs(60, metered_export_reserve=True).export_feedback is None


def test_same_quarter_export_history_uses_only_previously_completed_days():
    import numpy as np

    from scripts.prepare_ti_marl_forecasts import historical_passive_export

    meters = np.zeros((96 * 62, 2))
    meters[:, 0] = 2
    meters[:, 1] = 5
    slot = 9
    meters[96 * 45 + slot, 1] = 9
    issue = 96 * 57 - 1
    upper = historical_passive_export(meters)
    assert np.isnan(upper[96 * 55 + slot])
    # Rolling peak 9 - 2 and the four-kW innovation observed on day 45.
    assert upper[96 * 57 + slot] == 11
    assert upper[96 * 57 + slot - 1] == 3
    changed = meters.copy()
    changed[issue:, 1] = 1000
    expected = upper[issue + 1 : issue + 13]
    np.testing.assert_array_equal(
        historical_passive_export(changed)[issue + 1 : issue + 13], expected
    )
    np.testing.assert_array_equal(
        historical_passive_export(meters[:issue])[issue + 1 : issue + 12], expected[:-1]
    )


def test_history_calibration_is_separate_from_actor_and_live_physical_bounds(tmp_path):
    from types import SimpleNamespace

    from algorithms.ti_marl.contracts.models import LocalConstraint
    from algorithms.ti_marl.runtime.forecasts import reservation_envelopes

    _, base = compile_snapshot(tmp_path, buildings=("Building_1",))
    site = base.agent_ids[0]
    feed = ForecastInputs(900, metered_export_reserve=True)
    ordinary = ForecastInputs(900, metered_export_reserve=True)
    spec = {"grid_export": {"max": 5}, "phase_export": {"max": {"L1": 2}}}
    registry = SimpleNamespace(for_agent=lambda _: SimpleNamespace(constraints=spec))
    limits = (
        LocalConstraint("export", site, "export_headroom_kw"),
        LocalConstraint("x_phase_L1_export", site, "export_phase_headroom_kw"),
    )
    template = base.observation_parts[0]
    for block in range(105):
        now = block * 900
        obs = tuple(
            replace(
                template,
                sensor_id="self",
                observation_id=key,
                owner_agent_id=site,
                valid=block != 103,
                estimated=False,
                age_seconds=0,
                values=(value,),
            )
            for key, value in (("non_shiftable_load", 0.5), ("pv_power_kw", 5))
        )
        state = replace(base, observation_parts=obs, constraints=limits)
        r = issued(
            site,
            issued_at_seconds=now,
            received_at_seconds=now,
            valid_from_seconds=now,
            non_shiftable_kw=[2.0] * 96,
            solar_kw=[12.0] * 96,
        )
        # The point forecast's separate demand and PV errors do not measure
        # the error of the independent historical net-export estimate.
        r.update(calibration_error_kw=[4.0, 5.0], calibration_end_seconds=0)
        # The alternative 1 kW estimate underestimates actual passive export (3 kW).
        historical = dict(
            r, passive_export_upper_kw=[1.0] * 12, passive_export_history_end_seconds=0
        )
        if block == 101:
            historical["passive_export_history_end_seconds"] = now + 900
        snap = feed.snapshot(state, {site: historical}, now, error_kw=0.1, pv_lag_steps=1)
        old = ordinary.snapshot(state, {site: r}, now, error_kw=0.1, pv_lag_steps=1)
        assert snap.outlooks[0].values == old.outlooks[0].values
        limits_new = reservation_envelopes(snap, registry, 0.1)
        limits_old = reservation_envelopes(old, registry, 0.1)
        if block == 100:
            assert snap.outlooks[0].historical_export_upper_kw[0] == pytest.approx(3)
            assert limits_old["export"][1] < 0
            assert limits_new["export"][1] == 0
            assert limits_new["x_phase_L1_export"] == limits_old["x_phase_L1_export"]
            assert limits_new["export"][0] == limits_old["export"][0]
        elif block in (1, 101, 104):
            assert limits_new == limits_old


def test_programme_envelope_uses_pre_issue_labels_and_widens_after_meter_miss():
    import numpy as np

    from algorithms.ti_marl.runtime.programme_envelope import ProgrammeMeterEnvelope
    from scripts.prepare_ti_marl_forecasts import programme_meter_limits, programme_meter_record

    end = 96 * 60
    meters = np.ones((end + 100, 2))
    meters[:, 0] = 3
    meters[end - 96, 0] = 4
    limits = programme_meter_limits(meters, end)
    assert limits[0, 0] == pytest.approx(3.1)
    meters[end:] = [1000, 0]
    np.testing.assert_array_equal(limits, programme_meter_limits(meters, end))
    model = ProgrammeMeterEnvelope()

    def record(block):
        now = block * 900
        return dict(
            issued_at_seconds=now,
            received_at_seconds=now,
            valid_from_seconds=now,
            programme_meter_envelope=programme_meter_record(limits, end, block),
        )

    first = record(end)
    assert model.forecast(first, end - 1, None, 0) == ()
    assert model.forecast(first, end, None, 0.1)[0][0] == pytest.approx(2.2)
    # Actual import in the previous slot was 4.1 kW against its issued 3.1.
    after = model.forecast(record(end + 1), end + 1, -4.1, 0.1)
    assert after[0][0] == pytest.approx(3)
    assert after[1][0] == pytest.approx(-1.8)
    assert model.forecast(record(end + 1), end + 1, -99, 0.1) == after
    first["programme_meter_envelope"]["fit_end"] = end * 900
    assert model.forecast(first, end, None, 0) == ()


def test_live_issues_survive_subsequent_observations_and_compose_with_archive(tmp_path):
    from algorithms.ti_marl.runtime.issued_forecasts import LiveForecasts

    site = "Building_1"
    path = tmp_path / "issued.jsonl"
    original = issued(site, received_at_seconds=0)
    # This tariff-only issue was delayed and arrives after a newer PV update.
    tariff = issued(site, issued_at_seconds=200, received_at_seconds=600,
                    non_shiftable_kw=[], solar_kw=[], price_eur_per_kwh=[0.99] * HORIZON)
    path.write_text("\n".join(map(json.dumps, (tariff, original))))
    archive = IssuedForecastArchive(path)
    live = LiveForecasts()
    solar = issued(site, issued_at_seconds=400, received_at_seconds=500,
                   price_eur_per_kwh=[], non_shiftable_kw=[], solar_kw=[8.0, None])
    assert live.at(499, archive, {site: solar})[site]["solar_kw"][0] == 0.0
    for now in (500, 600, 900):
        selected = live.at(now, archive, {site: solar} if now == 500 else {})[site]
        slot = 0
        assert selected["price_eur_per_kwh"][slot] == (0.99 if now >= 600 else 0.30)
        assert selected["non_shiftable_kw"][slot] == 2.0
        assert selected["solar_kw"][slot] == (8.0 if now < 900 else 0.0)
    # Each newly reset episode owns a fresh live inbox.
    assert LiveForecasts().at(500, archive, {})[site] == original


def test_forecast_encoder_exposes_effective_receipt_age_and_resolution_and_migrates_weights(tmp_path):
    _, base = compile_snapshot(tmp_path, buildings=("Building_1",))
    site = base.agent_ids[0]
    def make_frame(receipt, period):
        feed = issued(site, issued_at_seconds=0, received_at_seconds=receipt, valid_from_seconds=7200,
                      interval_seconds=period, price_eur_per_kwh=[0.25] * HORIZON,
                      published_price=[True] * HORIZON)
        return ForecastInputs(900).snapshot(base, {site: feed}, 7200)

    frames = [make_frame(receipt, period) for receipt, period in ((0, 900), (7200, 900), (0, 3600))]
    assert all(f.outlooks[0].policy_values == frames[0].outlooks[0].policy_values for f in frames)
    encoder = ForecastEncoder(8)
    with torch.no_grad():
        encoded = [encoder(f, [site]) for f in frames]
        assert all(not torch.equal(encoded[0], other) for other in encoded[1:])
        original = torch.nn.Linear(encoder.legacy_width, 8)
        encoder.load_state_dict({f"projection.0.{k}": v for k, v in original.state_dict().items()})
        assert torch.equal(encoder.projection[0].weight[:, :encoder.legacy_width], original.weight)
        assert not encoder.projection[0].weight[:, encoder.legacy_width:].any()
        assert all(torch.equal(encoder(f, [site]), encoder(frames[0], [site])) for f in frames[1:])
    optimizer = torch.optim.Adam(encoder.parameters())
    moment = torch.ones_like(original.weight)
    optimizer.state[encoder.projection[0].weight] = {"exp_avg": moment, "exp_avg_sq": moment}
    encoder.restore_optimizer_columns(optimizer)
    restored = optimizer.state[encoder.projection[0].weight]["exp_avg"]
    assert torch.equal(restored[:, :encoder.legacy_width], moment)
    assert restored.shape == encoder.projection[0].weight.shape
    assert not restored[:, encoder.legacy_width:].any()


@pytest.mark.parametrize("kind", ["live", "archive"])
def test_published_tariff_survives_new_estimate_until_a_new_publication(tmp_path, kind):
    from algorithms.ti_marl.runtime.issued_forecasts import LiveForecasts

    site = "Building_1"
    original = issued(site, received_at_seconds=0, published_price=[True, False],
                      price_eur_per_kwh=[0.1, 0.16])
    estimate = issued(site, issued_at_seconds=120, received_at_seconds=130,
                      price_eur_per_kwh=[0.8] * HORIZON, published_price=[False] * HORIZON,
                      non_shiftable_kw=[5.0] * HORIZON)
    corrected = issued(site, issued_at_seconds=200, received_at_seconds=240,
                       price_eur_per_kwh=[0.12], published_price=[True], solar_kw=[],
                       non_shiftable_kw=[])
    rows = (original, estimate, corrected)
    archive = None
    if kind == "archive":
        path = tmp_path / "issued.jsonl"
        path.write_text("\n".join(map(json.dumps, reversed(rows))))
        archive = IssuedForecastArchive(path)
    inbox = LiveForecasts()
    _, base = compile_snapshot(tmp_path, buildings=(site,))
    feed = ForecastInputs(900)
    for now, expected, receipt in ((0, 0.1, 0), (130, 0.1, 0), (240, 0.12, 240)):
        incoming = {site: next(r for r in rows if r["received_at_seconds"] == now)} if kind == "live" else {}
        frame = feed.snapshot(base, inbox.at(now, archive, incoming), now)
        curve = frame.outlooks[0]
        assert curve.policy_values[0][0] == expected
        assert curve.policy_quality[0][0] == PUBLISHED
        assert curve.delivery_timings[curve.delivery_source_ids[0][0] - 1][1] == receipt
        if now >= 130:
            assert curve.policy_values[0][1] == 0.8
            assert curve.policy_quality[0][1] == ESTIMATED
            assert curve.policy_values[1][0] == 5.0


def test_five_minute_deliveries_preserve_energy_and_bound_intraperiod_power(tmp_path):
    from types import SimpleNamespace

    from algorithms.ti_marl.contracts.models import LocalConstraint
    from algorithms.ti_marl.runtime.forecasts import reservation_envelopes

    site = "Building_1"
    _, base = compile_snapshot(tmp_path, buildings=(site,))
    base = replace(base, constraints=tuple(
        LocalConstraint(side, site, kind) for side, kind in
        (("import", "charging_headroom_kw"), ("export", "export_headroom_kw"))
    ))
    registry = SimpleNamespace(for_agent=lambda _: SimpleNamespace(
        constraints={"grid_import": {"max": 10.0}, "grid_export": {"max": 10.0}}
    ))
    record = issued(site, received_at_seconds=0, interval_seconds=300,
                    price_eur_per_kwh=[0.1, 0.4, 0.1] * 96, published_price=[True] * 288,
                    non_shiftable_kw=[0.0, 12.0, 0.0] * 96, solar_kw=[6.0, 0.0, 9.0] * 96)
    frame = ForecastInputs(100).snapshot(base, {site: record}, 100, error_kw=0.0)
    row = frame.outlooks[0]
    assert row.policy_values[1][:2] == pytest.approx((4.5, 4.0))
    assert row.policy_values[2][:2] == pytest.approx((4.875, 5.0))
    assert row.policy_values[0][1] == pytest.approx(0.2)
    assert row.policy_quality[0][1] == PUBLISHED
    assert row.delivery_timings[row.delivery_source_ids[1][1] - 1][-1] == 300
    # Isolate the independently declared 10 kW limits from the fixture's live meters.
    bounds = reservation_envelopes(replace(frame, observation_parts=()), registry, None)
    assert bounds["import"][:2] == (-2.0, -2.0)
    assert bounds["export"][:2] == (1.0, 1.0)


def test_partial_quarter_requires_coverage_across_received_revisions(tmp_path):
    site = "Building_1"
    _, base = compile_snapshot(tmp_path, buildings=(site,))
    old = issued(site, issued_at_seconds=0, received_at_seconds=0, interval_seconds=900,
                 non_shiftable_kw=[6.0]*HORIZON, published_price=[True]*HORIZON)
    new = issued(site, issued_at_seconds=60, received_at_seconds=75, interval_seconds=300,
                 price_eur_per_kwh=[0.9, 0.6, 0.9] * 96, published_price=[False, True, False] * 96,
                 non_shiftable_kw=[0.0, None, 12.0]*96, solar_kw=[])
    partial = ForecastInputs(75).snapshot(base, {site: new}, 75).outlooks[0]
    assert partial.policy_quality[1][1] == 0
    assert partial.delivery_source_ids[1][1] == 0
    path = tmp_path / "issued.jsonl"
    path.write_text("\n".join(map(json.dumps, [old, new])))
    archive = IssuedForecastArchive(path)
    for now in (74, 75):
        row = ForecastInputs(75).snapshot(base, archive.at(now), now).outlooks[0]
        if now == 74:
            assert row.policy_values[1][1] == 6 and row.policy_values[0][1] == 0.1
        else:
            assert row.policy_values[1][1] == pytest.approx((0+6+12)/3)
            assert row.physical_max_kw[0][1] == 12
            assert row.policy_values[0][1] == pytest.approx((0.1+0.6+0.1)/3)
            assert row.policy_quality[0][1] == PUBLISHED


def test_calendar_reuses_unchanged_archive_index_and_resets_live_receipts(tmp_path):
    import os
    from types import SimpleNamespace

    from tests.test_ti_marl_policy_runtime import attach_agent

    site = "Building_1"
    first, other = tmp_path / "first.jsonl", tmp_path / "other.jsonl"
    row = issued(site, received_at_seconds=0)
    first.write_text(json.dumps(row) + "\n")
    other.write_text(json.dumps(row) + "\n")
    cfg = agent_config(tmp_path / "agent")
    cfg["algorithm"]["hyperparameters"].update(method_variant="V5-Choice-Critic", issued_forecasts_path=str(first))
    agent = TIMARL(cfg)

    def episode(index, path):
        def attach(**bindings):
            bindings["metadata"]["community_episode"] = {
                "calendar_episode": index, "issued_forecasts_path": str(path), "dataset_path": "",
            }
            agent.attach_environment(**bindings)
        attach_agent(SimpleNamespace(attach_environment=attach), (site,))
        agent.on_episode_start(episode=index, training=False)
        return agent.archive.timelines

    initial = agent.archive.timelines
    assert episode(0, first) is initial
    live = issued(site, issued_at_seconds=1, received_at_seconds=1, solar_kw=[8.0] * HORIZON)
    assert agent.forecasts.live.at(1, agent.archive, {site: live})[site]["solar_kw"][0] == 8
    episode(1, other)
    assert episode(2, first) is initial
    assert agent.forecasts.live.at(1, agent.archive, {})[site]["solar_kw"][0] == 0

    # Atomic replacement can preserve both the file size and modification time.
    revised = issued(site, received_at_seconds=0, solar_kw=[5.0] * HORIZON)
    replacement = tmp_path / "replacement.jsonl"
    replacement.write_text(json.dumps(revised) + "\n")
    assert replacement.stat().st_size == first.stat().st_size
    stamp = first.stat()
    os.utime(replacement, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    replacement.replace(first)
    replaced = episode(3, first)
    assert replaced is not initial and agent.archive.at(1)[site]["solar_kw"][0] == 5

    with first.open("a") as out:
        out.write(json.dumps(live) + "\n")
    assert episode(4, first) is not replaced
    assert agent.archive.at(1)[site]["solar_kw"][0] == 8


@pytest.mark.parametrize("rewrites", [1, 2])
def test_archive_reorders_lines_in_place_during_selection(tmp_path, monkeypatch, rewrites):
    path = tmp_path / "changing.jsonl"
    rows = [issued("A"), issued("B")]

    def write_rows():
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    write_rows()
    archive = IssuedForecastArchive(path)
    index = archive._ensure_index
    remaining = rewrites

    def rewrite_after_index(source):
        nonlocal remaining
        index(source)
        if remaining:
            remaining -= 1
            rows.reverse()
            write_rows()

    monkeypatch.setattr(archive, "_ensure_index", rewrite_after_index)
    if rewrites == 2:
        with pytest.raises(ValueError, match="changed repeatedly"):
            archive.at(10)
    selected = archive.at(10)
    assert {site: row["site"] for site, row in selected.items()} == {"A": "A", "B": "B"}


def test_cached_record_detects_value_change_with_identical_filesystem_timestamps(tmp_path, monkeypatch):
    path = tmp_path / "issued.jsonl"
    row = issued("A", solar_kw=[2.0] * HORIZON)
    path.write_text(json.dumps(row))
    archive = IssuedForecastArchive(path)
    assert archive.at(10)["A"]["solar_kw"][0] == 2.0
    version = archive.file_version
    monkeypatch.setattr(archive, "_version", lambda source: version)
    row["solar_kw"][0] = 3.0
    path.write_text(json.dumps(row))
    assert archive.at(10)["A"]["solar_kw"][0] == 3.0


def test_day_ahead_prices_require_a_fresh_permitted_tariff_feed(tmp_path):
    _, base = compile_snapshot(tmp_path, buildings=("Building_1",))
    site = base.agent_ids[0]
    meter = next(p for p in base.parts_for(site) if p.sensor_type == "community_aggregate_service")
    sample = replace(meter, observation_id="forecast_price_next_1h", source_feature="forecast_price_next_1h",
                     values=(0.2,), valid=True, use="policy_input", policy_input=True, age_seconds=0)
    board = {site: ([0.01 * i for i in range(96)], [True] * 40 + [False] * 56)}

    def outlook(parts):
        frame = replace(base, observation_parts=tuple(parts))
        return ForecastInputs(900).snapshot(frame, {}, 0, day_ahead_tariff=board).outlooks[0]

    available = outlook([sample])
    assert available.policy_values[0] == tuple(board[site][0])
    assert available.policy_quality[0] == (PUBLISHED,) * 40 + (ESTIMATED,) * 56
    assert outlook([replace(sample, policy_input=False)]).values == available.values
    for parts in ([], [replace(sample, age_seconds=900)], [replace(sample, valid=False)],
                  [replace(sample, policy_input=False)]):
        assert outlook(parts).policy_quality[0][17] == 0


def test_one_published_hour_covers_four_quarters(tmp_path):
    from algorithms.ti_marl.runtime.issued_forecasts import LiveForecasts

    _, base = compile_snapshot(tmp_path, buildings=("Building_1",))
    site = base.agent_ids[0]
    record = issued(site, issued_at_seconds=0, received_at_seconds=0, valid_from_seconds=0,
                    interval_seconds=3600, price_eur_per_kwh=list(range(24)), published_price=[True] * 24)
    received = LiveForecasts().at(0, None, {site: record})
    curve = ForecastInputs(900).snapshot(base, received, 0).outlooks[0]
    assert curve.policy_values[0] == tuple(np.repeat(np.arange(24), 4))
    assert curve.policy_quality[0] == (PUBLISHED,) * 96


def test_settled_load_has_a_calibrated_current_quarter_after_one_day(tmp_path):
    _, base = compile_snapshot(tmp_path, buildings=("Building_1",))
    site = base.agent_ids[0]
    source = next(p for p in base.parts_for(site) if p.observation_id == "non_shiftable_load")
    def metered(value):
        return replace(base, observation_parts=(replace(source, values=(value,), valid=True),))
    feed = ForecastInputs(900)
    feed.snapshot(metered(1.25), {}, 900, load_lag_steps=1)  # First settled delivery at t=0.
    tomorrow = feed.snapshot(metered(2.0), {}, 96 * 900, load_lag_steps=1).outlooks[0]
    assert tomorrow.policy_values[1][0] == 5.0
    assert tomorrow.policy_quality[1][0] == ESTIMATED


def test_deployed_tariff_only_actor_keeps_its_original_forecast_contract(tmp_path):
    _, base = compile_snapshot(tmp_path, buildings=("Building_1",))
    site = base.agent_ids[0]
    source = next(p for p in base.parts_for(site) if p.observation_id == "non_shiftable_load")
    readings = tuple(
        replace(source, observation_id=name, values=(value,), valid=True, source_entity_id=site)
        for name, value in (("non_shiftable_load", 2), ("pv_power_kw", 3), ("electricity_pricing", 0.1))
    )
    base = replace(base, observation_parts=readings)
    snapshot = ForecastInputs(900).snapshot(base, {}, 0, native_policy_price_only=True)
    assert snapshot.parts_for(site) == readings
    curve = snapshot.outlooks[0]
    assert curve.policy_values[0][0] == 0.1
    assert not np.any(curve.policy_quality[1:]) and not np.any(curve.policy_values[1:])
    assert (curve.values[1][1], curve.values[2][1]) == (8, 3)


def test_native_household_forecasts_keep_site_and_delivery_time(tmp_path):
    from algorithms.comparators.hybrid_layout import outlook_vector
    from algorithms.comparators.observation_features import FORECAST_WIDTH
    from algorithms.ti_marl.runtime.forecasts import policy_forecast_series

    _, base = compile_snapshot(tmp_path, buildings=("Building_1", "Building_2"))
    sites = base.agent_ids
    def metered(loads, solar):
        rows = []
        for site, load, pv in zip(sites, loads, solar, strict=True):
            source = next(p for p in base.parts_for(site) if p.observation_id == "non_shiftable_load")
            for name, value in (("non_shiftable_load", load), ("pv_power_kw", pv), ("electricity_pricing", 0.1)):
                rows.append(replace(source, observation_id=name, values=(value,), valid=True,
                                    policy_input=True, source_entity_id=site))
        return replace(base, observation_parts=tuple(rows))
    feed = ForecastInputs(900)
    feed.snapshot(metered((1, 2), (0, 6)), {}, 900, load_lag_steps=1, pv_lag_steps=1)
    feed.snapshot(metered((3, 4), (7, 9)), {}, 1800, load_lag_steps=1, pv_lag_steps=1)
    snap = feed.snapshot(metered((10, 20), (1, 2)), {}, 96*900, load_lag_steps=1, pv_lag_steps=1)
    forecast_encoder = ForecastEncoder(8)
    inputs = []
    hook = forecast_encoder.projection[0].register_forward_pre_hook(
        lambda _, args: inputs.append(args[0].detach().numpy())
    )
    try:
        forecast_encoder(snap, sites)
    finally:
        hook.remove()
    for i, curve in enumerate(snap.outlooks):
        values, quality = policy_forecast_series(curve)
        assert curve.site == sites[i] and np.asarray(values).shape == (3, 96)
        assert values[1][:2] == ((4, 12), (8, 16))[i]
        assert values[2][:2] == ((0, 7), (6, 9))[i]
        assert np.all(np.asarray(quality)[1:, :2] == ESTIMATED)
        encoded = outlook_vector(curve, 96*900)[:-8].reshape(3, 96, FORECAST_WIDTH)
        np.testing.assert_allclose(encoded[:, :, 0], np.arcsinh(values), atol=1e-6)
        np.testing.assert_array_equal(encoded[:, :, 1], quality)
        channels = inputs[0][i, :6 * 96].reshape(6, 96)
        np.testing.assert_allclose(channels[0], values[0])
        np.testing.assert_allclose(channels[1:3], np.log1p(values[1:3]), atol=1e-6)
        np.testing.assert_array_equal(channels[3:6], quality)


def test_startup_meter_only_warms_the_site_supervisor(tmp_path):
    from algorithms.ti_marl.runtime.forecasts import load_native_calibration

    _, base = compile_snapshot(tmp_path, buildings=("Building_1", "Building_2"))
    resident, new_site = base.agent_ids
    source = tmp_path / "native-calibration.json"
    margins = {s: [0.2, 0] for s in base.agent_ids}
    record = {"start_step": 400, "margins_kw": margins}
    source.write_text(json.dumps(record))
    assert load_native_calibration(source)[1] == {}
    record["startup_demand"] = dict(unit="kW", sites={resident: list(range(1, 97))},
                                    seconds_per_step=900, step_window=[304, 400])
    source.write_text(json.dumps(record))
    _, readings = load_native_calibration(source)
    warm = ForecastInputs(900, initial_demand_kw=readings)
    cold = ForecastInputs(900)
    a = warm.snapshot(base, {}, 0, load_lag_steps=1)
    b = cold.snapshot(base, {}, 0, load_lag_steps=1)
    for x, y in zip(a.outlooks, b.outlooks, strict=True):
        assert x.policy_values == y.policy_values and x.policy_quality == y.policy_quality
        if x.site == resident:
            assert x.values[1] == tuple(range(1, 97))
            assert set(x.quality[1]) == {ESTIMATED}
        elif x.site == new_site:
            assert x.values == y.values and x.quality == y.quality
    warm.snapshot(base, {}, 96 * 900, load_lag_steps=1)
    assert all(block >= 0 for block in warm.history)
    record["startup_demand"]["step_window"] = [305, 401]
    source.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="meter window"):
        load_native_calibration(source)
    record["startup_demand"]["step_window"] = [304, 400]
    record["startup_demand"]["sites"][resident][24] = None
    source.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="site or readings"):
        load_native_calibration(source)


def test_paired_grid_bounds_require_prior_confirmation_and_audit_the_issued_bound():
    from algorithms.ti_marl.runtime.net_meter import NetMeterBounds

    meter = NetMeterBounds()
    series = np.full(12, 3.0)
    for block in range(220):
        bounds = meter.update(block, -3.0, series, 0.1)
        if block < 192:
            assert bounds[0][0] is None
    assert bounds[0][0] == pytest.approx(3.1)
    assert bounds[1][0] == 0
    before = meter.checked.copy()
    bounds = meter.update(220, -4.0, series, 0.1)
    assert np.all(meter.checked == before + 12)
    assert meter.misses.tolist() == [12, 0]
    assert bounds[0][0] is None
    assert bounds[1][0] == 0
    assert meter.update(222, None, series, 0.1)[1][0] is None


def test_native_net_bounds_use_wired_share_and_do_not_create_export_capacity(tmp_path):
    from types import SimpleNamespace

    from algorithms.ti_marl.contracts.models import LocalConstraint
    from algorithms.ti_marl.runtime.forecasts import reservation_envelopes

    _, base = compile_snapshot(tmp_path, buildings=("Building_1",))
    site = base.agent_ids[0]
    snap = ForecastInputs(900).snapshot(base, {site: issued(site)}, 900)
    row = snap.outlooks[0]
    quality = tuple(tuple(ESTIMATED for _ in channel) for channel in row.quality)
    outlook = replace(row, quality=quality, calibration_error_kw=(10.0, 10.0))
    limits = tuple(
        LocalConstraint(key, site, kind, nameplate_kw=rating, rating_source="fixed_contract")
        for key, kind, rating in (
            ("site_import", "charging_headroom_kw", 8), ("site_export", "export_headroom_kw", 5),
            ("test_phase_L1_import", "charging_phase_headroom_kw", 4),
            ("test_phase_L2_import", "charging_phase_headroom_kw", 4),
        )
    )
    registry = SimpleNamespace(for_agent=lambda _: SimpleNamespace(constraints={
        "grid_import": {"max": 8}, "grid_export": {"max": 5},
        "phase_import": {"max": {"L1": 4, "L2": 4}},
        "background_phase_weights": {"L1": 0.25},
    }))
    snap = replace(snap, constraints=limits, outlooks=(outlook,))
    before = reservation_envelopes(snap, registry, None)
    bounded = replace(outlook, native_net_upper_kw=((3.0,), (2.0,)))
    after = reservation_envelopes(replace(snap, outlooks=(bounded,)), registry, None)
    assert after["site_import"][1] == pytest.approx(5.0)
    assert after["test_phase_L1_import"][1] == pytest.approx(3.25)
    assert after["test_phase_L2_import"] == before["test_phase_L2_import"]
    assert before["site_export"][1] < 0 and after["site_export"][1] == 0
    assert all(after[k][0] == before[k][0] and after[k][2:] == before[k][2:] for k in before)


def test_signed_programme_calibration_checks_origin_and_settled_slot(tmp_path):
    import json

    from algorithms.ti_marl.runtime.forecasts import load_native_calibration
    from algorithms.ti_marl.runtime.net_meter import NetMeterBounds

    record = dict(start_step=15 * 96 + 1, margins_kw={"site": [2, 1]})
    curves = np.ones((2, 96))
    curves[0, 2] = 3.0
    record["programme_meter"] = dict(unit="kW", seconds_per_step=900,
                                     cutoff_step=record["start_step"], sites={"site": curves.tolist()})
    file = tmp_path / "calibration.json"
    file.write_text(json.dumps(record))
    _, _, initial = load_native_calibration(file, include_programme_bounds=True)
    meter = NetMeterBounds()
    meter.programme_curves = initial["site"]
    initial_bound = meter.programme_bounds(0, None, 0.1)
    assert initial_bound[0][0] == pytest.approx(3.1)
    # At block 2 the settled meter belongs to block 1. Its miss is
    # available for the same delivery slot the following day.
    bound = meter.programme_bounds(2, -4.0, 0.1)
    assert bound[0][-1] == pytest.approx(4.2)
    assert bound[1][-1] == pytest.approx(1.1)
    record["programme_meter"]["sites"]["site"][0][0] = "1.5"
    file.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="signed programme meter"):
        load_native_calibration(file)
    record["programme_meter"]["cutoff_step"] += 1
    file.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="calibration"):
        load_native_calibration(file)


def test_commissioned_meter_covers_missing_cold_start_quarters(tmp_path):
    from types import SimpleNamespace

    from algorithms.ti_marl.contracts.models import LocalConstraint
    from algorithms.ti_marl.runtime.forecasts import SiteOutlook, reservation_envelopes

    _, base = compile_snapshot(tmp_path, buildings=("Building_1",))
    site = base.agent_ids[0]
    limits = tuple(
        LocalConstraint(key, site, kind, nameplate_kw=4.0, rating_source="fixed_contract")
        for key, kind in (
            ("main", "charging_headroom_kw"),
            ("export", "export_headroom_kw"),
            ("wired_phase_L1_in", "charging_phase_headroom_kw"),
            ("unknown_phase_L2_in", "charging_phase_headroom_kw"),
        )
    )
    cold = SiteOutlook(site, ((0.0,) * 4,) * 3, ((0,) * 4,) * 3,
                       programme_meter_bounds=((1.5, 2.0), (3.0, 5.0)))
    frame = replace(ForecastInputs(900).snapshot(base, {}, 0), constraints=limits,
                    outlooks=(cold,), observation_parts=())
    registry = SimpleNamespace(for_agent=lambda _: SimpleNamespace(
        constraints={"background_phase_weights": {"L1": 0.5}}))
    bounds = reservation_envelopes(frame, registry, None)
    assert bounds["main"] == (0.0, 2.5, 2.0)
    assert bounds["export"] == (0.0, 0.0, -1.0)
    assert bounds["wired_phase_L1_in"] == (0.0, 3.25, 3.0)
    assert bounds["unknown_phase_L2_in"] == ()
