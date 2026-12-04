"""Regression tests at the boundary between the action constructor and prefix PPO."""

from dataclasses import replace

import pytest
import torch

from algorithms.ti_marl.agent import TIMARL
from algorithms.ti_marl.contracts.models import LocalConstraint
from algorithms.ti_marl.learning.prefix_ppo import PrefixStep, credit_for_stages, return_targets
from tests.test_ti_marl_policy_runtime import agent_config, compile_snapshot


def storage_site(tmp_path, variant="V5-Choice-Critic"):
    _, snap = compile_snapshot(tmp_path, buildings=("Building_1",))
    group = next(g for g in snap.action_groups if g.group_type == "stationary_storage")
    group = replace(group, reservation_profile=(("hourly_loss", 0.0), ("battery_efficiency", 0.94)))
    copy = replace(group, group_id="Building_1:battery_2", module_id="battery_2")
    local = [p for p in snap.observation_parts if p.sensor_id == group.module_id]
    soc = next(p for p in local if p.observation_id == "soc")
    local.append(
        replace(
            soc,
            part_id="capacity",
            observation_id="capacity_kwh",
            feature_names=("capacity_kwh",),
            values=(20.0,),
        )
    )
    other = [replace(p, part_id=p.part_id + "-2", sensor_id=copy.module_id) for p in local]
    limit = LocalConstraint("connection", "Building_1", "group_import_limit_kw", upper_bound=3.0)
    snapshot = replace(
        snap,
        action_groups=(group, copy),
        observation_parts=tuple(local + other),
        constraints=(limit,),
    )
    cfg = agent_config(tmp_path / "agent")
    cfg["algorithm"]["hyperparameters"].update(method_variant=variant, ppo_epochs=1)
    agent = TIMARL(cfg)
    return agent, snapshot


@pytest.mark.parametrize("variant", [
    "V1-Independent", "V2-Site-Return", "V3-Site-Critic", "V4-Choice-Return", "V5-Choice-Critic",
])
def test_joint_replay_uses_recorded_order_and_physical_density(tmp_path, variant):
    agent, snapshot = storage_site(tmp_path, variant)
    with torch.no_grad():
        # Both advance a charge request: the two 5 kW devices share 3 kW.
        head = agent.actor.mode_heads["stationary_storage"]
        head.weight.zero_()
        head.bias.copy_(head.bias.new_tensor((-30.0, 30.0, -30.0)))
        evaluation = agent.actor(snapshot, deterministic=True)
    trace = evaluation.traces["Building_1"]
    bundle = evaluation.executed[0]
    total_kw = sum(5 * d.fraction for d in bundle.decisions if d.mode == "CHARGE_STATIONARY")
    assert total_kw <= 3.000001
    if variant != "V1-Independent":
        assert evaluation.bundles == evaluation.executed
        assert [s.stage for s in trace.choices] == ["mode", "mode", "power", "power"]
        assert sum(d.fraction * 5 for d in bundle.decisions) > 0.0
    scores = agent.actor.replay(snapshot, evaluation.traces)["Building_1"]
    assert len(scores) == sum(s.sampled for s in trace.choices)
    for k, score, _ in scores:
        assert score.item() == pytest.approx(trace.choices[k].old_log_prob, abs=1.0e-5)
    for _, _, _, kl in agent.actor.replay(snapshot, evaluation.traces, include_kl=True)["Building_1"]:
        assert kl.item() == pytest.approx(0.0, abs=1.0e-6)
    values = agent.critic.prefix_values(snapshot, evaluation.traces)["Building_1"]
    assert len(values) == 1 + len(trace.choices)
    assert torch.allclose(values[0], agent.critic(snapshot)["Building_1"])


@pytest.mark.parametrize("credit", [1.0, -1.0], ids=["positive", "negative"])
def test_v5_prefix_credit_moves_probability_of_recorded_choice(tmp_path, monkeypatch, credit):
    agent, snapshot = storage_site(tmp_path, variant="V5-Choice-Critic")
    (site,) = snapshot.agent_ids
    with torch.no_grad():
        decision = agent.actor(snapshot)
        assert decision.diagnostics[site]["verified"]
        trace = decision.traces[site]
        choice = trace.choices[0]
        assert choice.stage == "mode" and choice.sampled and choice.mode in choice.allowed
        index, before, _ = agent.actor.replay(snapshot, decision.traces)[site][0]
        assert index == 0
        assert before.item() == pytest.approx(choice.old_log_prob, abs=1e-6)

    def prefix_values(frame, traces):
        # A trainable common baseline leaves exactly one nonzero prefix difference.
        baseline = agent.critic.value_head[-1].bias
        after_choice = (baseline + credit).expand(len(traces[site].choices))
        return {site: torch.cat((baseline, after_choice))}

    monkeypatch.setattr(agent.critic, "prefix_values", prefix_values)
    agent.learner.entropy_coeff = 0.0
    agent.learner.rollout.add(PrefixStep(snapshot, decision.traces, 0.0, {}, {}, True, False, 900.0))
    metrics = agent.learner.update()
    assert metrics["sampled_choices"] == sum(c.sampled for c in trace.choices)
    with torch.no_grad():
        index, after, _ = agent.actor.replay(snapshot, decision.traces)[site][0]
    assert index == 0
    assert credit * (after.item() - before.item()) > 1e-6


def test_prefix_train_checkpoint_and_inapplicable_stage(tmp_path):
    agent, snapshot = storage_site(tmp_path)
    with torch.no_grad():
        head = agent.actor.mode_heads["stationary_storage"]
        head.weight.zero_()
        head.bias.copy_(head.bias.new_tensor((2.0, 0.0, 0.0)))
        evaluation = agent.actor(snapshot, deterministic=True)
        values = agent.critic.prefix_values(snapshot, evaluation.traces)["Building_1"]
    assert evaluation.traces["Building_1"].choices[-1].stage == "inapplicable"
    assert torch.equal(values[-3], values[-2]) and torch.equal(values[-2], values[-1])
    for reward in (1.0, -2.0):
        agent.learner.rollout.add(
            PrefixStep(snapshot, evaluation.traces, reward, {}, {}, True, False, 900.0)
        )
    before_actor = [p.detach().clone() for p in agent.actor.parameters()]
    before_critic = [p.detach().clone() for p in agent.critic.parameters()]
    metrics = agent.learner.update()
    assert metrics["sampled_choices"] == 4
    assert any(not torch.equal(x, y) for x, y in zip(before_actor, agent.actor.parameters()))
    assert any(not torch.equal(x, y) for x, y in zip(before_critic, agent.critic.parameters()))
    saved = agent.save_checkpoint(str(tmp_path / "check"), 2)
    fresh = TIMARL(agent.config)
    fresh.load_checkpoint(saved)
    with torch.no_grad():
        assert (
            agent.actor(snapshot, deterministic=True).bundles
            == fresh.actor(snapshot, deterministic=True).bundles
        )
    legacy = agent_config(tmp_path / "legacy")
    with pytest.raises(ValueError, match="architecture"):
        TIMARL(legacy).load_checkpoint(saved)


def test_weights_resume_starts_without_saved_on_policy_transitions(tmp_path):
    agent, snapshot = storage_site(tmp_path)
    agent.learner.rollout.add(PrefixStep(snapshot, {}, 1.0, {}, {"Building_1": 10.0}, False, False, 1800.0))
    checkpoint = agent.save_checkpoint(str(tmp_path / "partial"), 1)
    resume = {**agent.config, "checkpointing": {"resume_training": True, "resume_mode": "weights"}}
    fresh = TIMARL(resume)
    fresh.learner.rollout.add(PrefixStep(snapshot, {}, 2.0, {}, {}, False, False, 1800.0))
    fresh.load_checkpoint(checkpoint)
    fresh.on_episode_start(episode=0, training=True)
    fresh.learner.rollout.add(PrefixStep(snapshot, {}, 100.0, {}, {}, True, False, 900.0))
    assert len(fresh.learner.rollout) == 1
    with pytest.raises(ValueError, match="empty trajectory buffer"):
        TIMARL({**resume, "checkpointing": {**resume["checkpointing"], "restore_replay_buffer": True}})


def test_physical_discount_truncation_and_credit():
    from types import SimpleNamespace

    sites = SimpleNamespace(agent_ids=("A", "B"))
    first = PrefixStep(sites, {}, 1.0, {"A": -1.0}, {}, False, False, 1800.0)
    boundary = PrefixStep(sites, {}, 2.0, {}, {"A": 3.0, "B": 5.0}, False, True, 3600.0)
    separate = PrefixStep(sites, {}, 120.0, {}, {}, True, False, 900.0)
    targets = return_targets([first, boundary, separate], 0.81, 3600.0)
    assert targets[1] == pytest.approx({"A": 2 + 0.81 * 3, "B": 2 + 0.81 * 5})
    assert targets[0]["A"] == pytest.approx(0.9 * targets[1]["A"])
    values = torch.tensor([1.0, 3.0, 2.0], requires_grad=True)
    assert credit_for_stages("v2", values, 7.0).tolist() == [2.0, -1.0]
    assert credit_for_stages("v1c", values, 7.0).tolist() == [1.0, 1.0]
    assert credit_for_stages("v1", values, 7.0).tolist() == [6.0, 6.0]
    choice_return = credit_for_stages("V4-Choice-Return", values, 7.0)
    assert choice_return.tolist() == [6.0, 4.0]
    assert not choice_return.requires_grad
    assert not credit_for_stages("v2", values, 7.0).requires_grad


def test_evaluation_order_seed_does_not_change_actor_weights(tmp_path):
    config = agent_config(tmp_path)
    config["algorithm"]["hyperparameters"].update(
        method_variant="V5-Choice-Critic", evaluation_order_seed=2,
    )
    model = TIMARL(config)
    weights = {name: value.detach().clone() for name, value in model.actor.state_dict().items()}
    model.on_episode_start(episode=8, training=False)
    assert model.actor.order_seed == model.critic.order_seed == 2
    assert all(torch.equal(value, weights[name]) for name, value in model.actor.state_dict().items())


def test_previous_v2_checkpoint_initialises_v5_weights(tmp_path):
    agent, snapshot = storage_site(tmp_path)
    path = agent.save_checkpoint(str(tmp_path / "old"), 0)
    payload = torch.load(path, weights_only=False)
    payload["learning_architecture"]["method_variant"] = "v2"
    for model in ("actor", "critic"):
        del payload[model]["site_inventory.weight"]
    del payload["critic"]["community_reward_value.weight"]
    del payload["critic"]["community_reward_value.bias"]
    torch.save(payload, path)
    restored = TIMARL(agent.config)
    restored.load_checkpoint(path)
    assert restored.method_variant == "V5-Choice-Critic"
    with torch.no_grad():
        assert restored.actor(snapshot, deterministic=True).bundles == agent.actor(
            snapshot, deterministic=True
        ).bundles


def test_leaving_site_bootstraps_real_reward_without_other_sites_incentives():
    from types import SimpleNamespace

    sites = SimpleNamespace(agent_ids=("A", "B"))
    boundary = PrefixStep(sites, {}, 2.0, {}, {"B": 3.0}, False, True, 900.0, 5.0)
    assert return_targets([boundary], 1.0, 3600.0) == [{"A": 7.0, "B": 5.0}]


def test_critic_minibatches_precede_actor_and_kl_rejects_a_step(tmp_path, monkeypatch):
    agent, snapshot = storage_site(tmp_path)
    with torch.no_grad():
        traces = agent.actor(snapshot, deterministic=True).traces
    learner = agent.learner
    learner.minibatch_steps = 1
    for reward in (1.0, 2.0):
        learner.rollout.add(PrefixStep(snapshot, traces, reward, {}, {}, True, False, 900.0))
    order = []
    replay = agent.actor.replay

    def replay_with_shift(*args, **kwargs):
        scores = replay(*args, **kwargs)
        if "actor" in order:
            return {
                site: [(k, score, entropy, kl + 1.0) for k, score, entropy, kl in choices]
                for site, choices in scores.items()
            }
        return scores

    def record_step(optimizer, label):
        step = optimizer.step

        def recorded():
            order.append(label)
            return step()

        monkeypatch.setattr(optimizer, "step", recorded)

    record_step(learner.critic_optimizer, "critic")
    record_step(learner.actor_optimizer, "actor")
    monkeypatch.setattr(agent.actor, "replay", replay_with_shift)
    metrics = learner.update()
    assert order == ["critic", "critic", "actor"]
    assert metrics["kl_stopped"] == 1 and metrics["conditional_kl"] >= 1.0


def test_local_critic_only_observes_its_site(tmp_path):
    _, snapshot = compile_snapshot(tmp_path)
    config = agent_config(tmp_path / "local")
    hyper = config["algorithm"]["hyperparameters"]
    hyper.update(method_variant="v2", backbone={"name": "ppo"}, critic={"kind": "local"})
    local = TIMARL(config).critic
    changed = replace(
        snapshot,
        observation_parts=tuple(
            replace(p, values=tuple(17 * x + 13 for x in p.values))
            if p.owner_agent_id == "Building_2"
            else p
            for p in snapshot.observation_parts
        ),
    )
    with torch.no_grad():
        before, after = local(snapshot), local(changed)
    assert torch.allclose(before["Building_1"], after["Building_1"], atol=1e-6)
    assert not torch.allclose(before["Building_2"], after["Building_2"])


def test_verified_fallback_does_not_train_on_a_solver_decision(tmp_path, monkeypatch):
    from algorithms.ti_marl.runtime.reservation import SiteReservation
    from algorithms.ti_marl.runtime.reservation_solver import ReservationUnavailable

    agent, snapshot = storage_site(tmp_path)
    agent.actor.reservation_failure = "verified_fallback"

    def timeout(self, key):
        raise ReservationUnavailable("simulated timeout after initial witness")

    monkeypatch.setattr(SiteReservation, "admissible_modes", timeout)
    with torch.no_grad():
        evaluation = agent.actor(snapshot)
    trace = evaluation.traces["Building_1"]
    assert trace.supervised and not trace.choices
    assert not evaluation.bundles[0].decisions
    assert evaluation.executed[0].interventions[0]["reason"] == "reservation_supervised_fallback"
    agent.learner.rollout.add(
        PrefixStep(snapshot, evaluation.traces, 1.0, {}, {}, True, False, 900.0)
    )
    before = [p.detach().clone() for p in agent.actor.parameters()]
    assert agent.learner.update()["sampled_choices"] == 0.0
    assert all(torch.equal(x, y) for x, y in zip(before, agent.actor.parameters()))


@pytest.mark.parametrize("failure_mode", ["no_action", "verified_fallback"])
def test_unresolved_initial_reservation_records_no_policy_action(tmp_path, monkeypatch, failure_mode):
    from algorithms.ti_marl.runtime.reservation import SiteReservation
    from algorithms.ti_marl.runtime.reservation_solver import ReservationUnavailable

    agent, snapshot = storage_site(tmp_path)
    agent.actor.reservation_failure = failure_mode

    def timeout(*args, **kwargs):
        raise ReservationUnavailable("synthetic initial timeout")

    monkeypatch.setattr(SiteReservation, "from_snapshot", timeout)
    with torch.no_grad():
        result = agent.actor(snapshot)
    site = snapshot.agent_ids[0]
    assert not result.executed[0].decisions
    assert result.diagnostics[site]["status"] == "unresolved"
    assert not result.traces[site].has_policy_decision
    assert not result.traces[site].supervised


def test_missing_ev_service_state_preserves_other_equipment(tmp_path):
    agent, snapshot = storage_site(tmp_path)
    _, full = compile_snapshot(tmp_path / "ev", buildings=("Building_1",))
    charger = next(group for group in full.action_groups if group.group_type == "ev_session")
    charger_parts = tuple(
        replace(part, valid=False) if part.observation_id == "connected_ev_soc" else part
        for part in full.observation_parts if part.sensor_id == charger.module_id
    )
    snapshot = replace(
        snapshot, action_groups=(*snapshot.action_groups, charger),
        observation_parts=(*snapshot.observation_parts, *charger_parts),
    )
    with torch.no_grad():
        result = agent.actor(snapshot, deterministic=True)
    site = snapshot.agent_ids[0]
    assert result.traces[site].has_policy_decision
    decisions = {decision.group_id: decision.mode for decision in result.executed[0].decisions}
    assert decisions[charger.group_id] == "IDLE" and len(decisions) == 3
    assert result.diagnostics[site]["service_status"][charger.group_id] == "service_state_unavailable"


def test_missing_soc_admits_only_safe_charge_from_independent_local_envelope(tmp_path):
    from algorithms.ti_marl.runtime.reservation import SiteReservation

    _, frame = compile_snapshot(tmp_path, buildings=("Building_1",))
    charger = next(group for group in frame.action_groups if group.group_type == "ev_session")
    parts = [part for part in frame.observation_parts if part.sensor_id == charger.module_id]
    soc = next(part for part in parts if part.observation_id == "connected_ev_soc")
    new = [
        replace(soc, observation_id=key, part_id=key, feature_names=(key,), values=(value,))
        for key, value in (("available_charge_power_kw", 3.0), ("connected_ev_energy_to_full_kwh", 0.5))
    ]
    snapshot = replace(
        frame, action_groups=(charger,), constraints=(),
        observation_parts=tuple(part for part in parts if part is not soc) + tuple(new),
    )
    site = SiteReservation.from_snapshot(snapshot, "Building_1")
    assert set(site.admissible_modes(charger.group_id)) == {"IDLE", "CHARGE_EV"}
    site.select_mode(charger.group_id, "CHARGE_EV")
    assert site.fraction_bounds(charger.group_id)[1] * site.power_scale_kw(charger.group_id, "CHARGE_EV") == pytest.approx(2)
    assert not site.protected


def test_complete_decision_budget_prevents_late_solver_calls(tmp_path, monkeypatch):
    from algorithms.ti_marl.runtime.reservation import SiteReservation

    agent, snapshot = storage_site(tmp_path)

    def should_not_solve(*args, **kwargs):
        pytest.fail("The site solver was called after the complete decision deadline")

    monkeypatch.setattr(SiteReservation, "from_snapshot", should_not_solve)
    monkeypatch.setattr("algorithms.ti_marl.policy.joint.monotonic", lambda: 10.1)
    with torch.no_grad():
        result = agent.actor(snapshot, decision_deadline=10.0)
    assert result.traces["Building_1"].unresolved
    assert "Complete decision" in result.diagnostics["Building_1"]["reason"]


def test_replaying_a_saved_prefix_never_reads_unsampled_future_choices(tmp_path):
    agent, snapshot = storage_site(tmp_path)
    with torch.no_grad():
        evaluation = agent.actor(snapshot, deterministic=True)
        site = "Building_1"
        trace = evaluation.traces[site]
        k = len(trace.order)
        partial_trace = replace(trace, choices=trace.choices[:k])
        full = agent.critic.prefix_values(snapshot, evaluation.traces)[site]
        partial = agent.critic.prefix_values(snapshot, {site: partial_trace})[site]
        assert torch.allclose(partial, full[: k + 1])


def test_constraint_messages_follow_weighted_equipment_memberships():
    from algorithms.ti_marl.policy.joint import ConstraintMessages

    torch.manual_seed(17)
    graph = ConstraintMessages(8, 2)
    contexts = {key: torch.randn(8) for key in ("A", "B", "C")}
    limit = LocalConstraint(
        "group",
        "site",
        "group_import_limit_kw",
        upper_bound=4.0,
        member_group_ids=("A", "B"),
        member_group_coefficients=(("A", 1.0), ("B", 0.5)),
    )
    baseline = graph(contexts, (limit,))
    changed = graph({**contexts, "B": -contexts["B"]}, (limit,))
    reweighted = graph(
        contexts, (replace(limit, member_group_coefficients=(("A", 1.0), ("B", 1.0))),)
    )
    assert not torch.allclose(baseline["A"], changed["A"])
    assert not torch.allclose(baseline["A"], reweighted["A"])
    assert torch.equal(changed["C"], contexts["C"])
    assert torch.equal(baseline["C"], contexts["C"])


def test_physical_density_scales_with_the_port_rating():
    from math import log

    from algorithms.ti_marl.policy.joint import Choice, JointActor

    beta = torch.distributions.Beta(2.0, 3.0)
    choice = Choice("A", "ev", "power", 1, lower=0.2, upper=0.8, scale_kw=2.0, unit_sample=0.3)
    before, entropy = JointActor._score(beta, choice, torch.zeros(()))
    after, wider_entropy = JointActor._score(beta, replace(choice, scale_kw=4.0), torch.zeros(()))
    assert (after - before).item() == pytest.approx(-log(2))
    assert (wider_entropy - entropy).item() == pytest.approx(log(2))


def test_ppo_preserves_an_interior_double_precision_ev_power_sample():
    from math import log

    from algorithms.ti_marl.policy.joint import Choice, JointActor

    parameters = torch.tensor([1.5e6, 1.1], dtype=torch.float64, requires_grad=True)
    beta = torch.distributions.Beta(*parameters.unbind())
    sample = 1.0 - 1e-8
    context = torch.zeros(128, dtype=torch.float32)
    assert context.new_tensor(sample).item() == 1.0
    choice = Choice("ev", "ev_session", "power", 1, upper=1.0, scale_kw=11.0, unit_sample=sample)
    old, _ = JointActor._score(beta, choice, context)
    replay, entropy = JointActor._score(beta, replace(choice, old_log_prob=old.item()), context)
    expected = beta.log_prob(parameters.new_tensor(sample)) - log(choice.scale_kw)
    torch.testing.assert_close(old, expected)
    ratio = (replay - old.detach()).exp()
    assert ratio.item() == pytest.approx(1.0)
    (ratio + 0.01 * entropy).backward()
    assert torch.isfinite(parameters.grad).all()


@pytest.mark.parametrize("deterministic", [True, False])
def test_site_decisions_overlap_and_are_independent_of_table_order(tmp_path, monkeypatch, deterministic):
    from threading import Barrier, local

    agent, base = storage_site(tmp_path)
    sites = ("A", "B", "C", "D")
    snapshot = replace(
        base, agent_ids=sites,
        action_groups=tuple(
            replace(g, owner_agent_id=site, group_id=f"{site}:{g.module_id}")
            for site in sites for g in base.action_groups
        ),
        observation_parts=tuple(
            replace(p, owner_agent_id=site, part_id=f"{site}:{p.part_id}")
            for site in sites for p in base.observation_parts
        ),
        constraints=tuple(replace(c, owner_agent_id=site) for site in sites for c in base.constraints),
    )
    actor = agent.actor
    # Favour a charge without fixing the continuous allocation; verify PPO
    # can replay the samples from each worker under the same distribution.
    with torch.no_grad():
        head = actor.mode_heads["stationary_storage"]
        head.weight.zero_()
        head.bias.copy_(head.bias.new_tensor([-30.0, 30.0, -30.0]))
    barrier = Barrier(len(sites), timeout=3.0)
    clock = local()
    reserve = actor._site_reservation

    def four_seconds(snapshot, site, budget, *args):
        assert budget == 5.0
        barrier.wait()
        clock.now = 4.0
        return reserve(snapshot, site, budget, *args)

    monkeypatch.setattr(actor, "_site_reservation", four_seconds)
    monkeypatch.setattr("algorithms.ti_marl.policy.joint.monotonic", lambda: getattr(clock, "now", 0.0))
    with torch.no_grad():
        outputs = []
        for order in (sites, sites[::-1]):
            torch.manual_seed(203)
            frame = replace(snapshot, agent_ids=order)
            result = actor(frame, deterministic=deterministic, decision_deadline=10.0)
            assert tuple(bundle.agent_id for bundle in result.executed) == order
            assert all(row["verified"] and row["construction_seconds"] == 4 for row in result.diagnostics.values())
            assert all(trace.has_policy_decision for trace in result.traces.values())
            for site, scores in actor.replay(frame, result.traces).items():
                assert scores
                for index, logp, _ in scores:
                    assert float(logp) == pytest.approx(result.traces[site].choices[index].old_log_prob, abs=1e-5)
            outputs.append({b.agent_id: [(d.mode, d.fraction) for d in b.decisions] for b in result.executed})
        for site in sites:
            assert [d[0] for d in outputs[0][site]] == [d[0] for d in outputs[1][site]]
            # Reordering the batch can change the last bits of the float32 attention output.
            assert [d[1] for d in outputs[0][site]] == pytest.approx(
                [d[1] for d in outputs[1][site]], abs=1e-7
            )


def test_actor_weights_choose_between_certified_allocations(tmp_path):
    agent, snapshot = storage_site(tmp_path)
    actor = agent.actor
    head = actor.mode_heads["stationary_storage"]
    with torch.no_grad():
        head.weight.zero_()
        for preferred in ("IDLE", "CHARGE_STATIONARY"):
            modes = actor.group_modes["stationary_storage"]
            head.bias.fill_(-20)
            head.bias[modes.index(preferred)] = 20
            result = actor(snapshot, deterministic=True)
            assert result.diagnostics["Building_1"]["verified"]
            assert not result.traces["Building_1"].supervised
            decisions = result.executed[0].decisions
            assert all(d.mode == preferred for d in decisions)
            power = sum(d.fraction * 5 for d in decisions)
            if preferred == "IDLE":
                assert power == 0
            else:
                assert 0 < power <= 3.000001


def test_site_budget_covers_neural_decoding_as_well_as_the_solver(tmp_path, monkeypatch):
    agent, frame = storage_site(tmp_path)
    now = 0.0
    decode = agent.actor._decode_site

    def delayed(*args, **kwargs):
        nonlocal now
        result = decode(*args, **kwargs)
        now = 5.1
        return result

    monkeypatch.setattr("algorithms.ti_marl.policy.joint.monotonic", lambda: now)
    monkeypatch.setattr(agent.actor, "_decode_site", delayed)
    result = agent.actor(frame, deterministic=True, decision_deadline=10.0)
    assert result.traces["Building_1"].unresolved
    assert result.diagnostics["Building_1"]["site_budget_reached"]
    assert not result.executed[0].decisions
