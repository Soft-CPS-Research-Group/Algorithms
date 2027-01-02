"""Proposal equivalence with the original per-site sampler, without learning."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from algorithms.comparators.hybrid_layout import InventoryLayout, OffPolicyInventory
from algorithms.comparators.hybrid_networks import action_vector
from algorithms.comparators.off_policy import OffPolicyLearner
from algorithms.configuration.comparators import MADDPGSettings, MATD3Settings
from algorithms.ti_marl.contracts.enums import HealthState
from algorithms.ti_marl.contracts.models import ObservationPart


def test_off_policy_rows_preserve_missing_changed_and_reordered_readings():
    first = ObservationPart(
        "p", "a", "meter", "power", ("power",), (0.0,), HealthState.HEALTHY, observation_id="kw"
    )
    second = replace(first, part_id="q", observation_id="soc", values=(0.7,))
    changed = replace(first, values=(-0.0,))
    snapshot = SimpleNamespace(
        agent_ids=("a",), outlooks=(), groups_for=lambda _: (), parts_for=lambda _: (first, second)
    )
    reference = InventoryLayout(snapshot)
    trained = OffPolicyInventory(snapshot)
    assert trained.signature == reference.signature
    restored = OffPolicyInventory.from_signature(trained.signature)
    history = []
    for parts in (
        (first, second),
        (second, changed),
        (replace(second, valid=False, estimated=True, age_seconds=60),),
        (replace(first, policy_input=False), second),
        (first, replace(second, values=(0.3, 0.4))),
        (second, replace(first, observation_id="other")),
        (changed, second, first),
        (),
        (first, second),
    ):
        snapshot.parts_for = lambda _, parts=parts: parts
        expected = reference.view(snapshot).tobytes()
        for inventory in (trained, restored):
            history.append((inventory.view(snapshot), expected))
    for row, expected in history:
        assert row.tobytes() == expected


@torch.no_grad()
def _individual_proposals(learner, rows, masks, bounds, deterministic, warmup):
    choices, fractions = [], []
    for actor, row, mask, limits in zip(learner.actors, rows, masks, bounds, strict=True):
        logits, magnitude = actor(row).reshape(learner.slots, 6).split(3, -1)
        if warmup and not deterministic:
            logits = torch.zeros_like(logits)
        logits = logits.masked_fill(~mask, -torch.inf)
        if deterministic:
            choice = F.one_hot(logits.argmax(-1), 3).to(magnitude)
        else:
            choice = F.gumbel_softmax(logits, tau=1.0, hard=True)
        params = magnitude.tanh()
        if warmup and not deterministic:
            params = torch.empty_like(params).uniform_(-1, 1)
        elif not deterministic and learner.settings.exploration_std:
            clip = learner.settings.exploration_clip
            noise = learner.settings.exploration_std * torch.randn_like(params)
            params = (params + noise.clamp(-clip, clip)).clamp(-1, 1)
        lo, hi = limits.unbind(-1)
        mapped = lo + (hi - lo) * ((1 + params) / 2)
        choices.append(choice)
        fractions.append((choice * mapped).sum(-1))
    one_hot, fractions = torch.stack(choices), torch.stack(fractions)
    return one_hot.argmax(-1), fractions, action_vector(one_hot, fractions)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("family", ["ThesisMADDPG", "ThesisMATD3"])
def test_off_policy_proposals_preserve_site_draws(family, device, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(22)
    settings = MADDPGSettings if family == "ThesisMADDPG" else MATD3Settings
    hp = settings(
        typed_interfaces_dir="unused",
        simulator_bindings_path="unused",
        reference_sites=40,
        hidden_size=8,
    )
    rng_state = torch.cuda.get_rng_state if device == "cuda" else torch.get_rng_state
    for slots in (1, 7):
        learner = OffPolicyLearner(family, 9, slots, range(40), hp).to(device)
        rows = torch.randn(40, 9, device=device)
        masks = torch.rand(40, slots, 3, device=device) > 0.4
        masks[..., 0] |= ~masks.any(-1)
        limits = torch.rand(40, slots, 3, 2, device=device).sort(-1).values
        limits[~masks] = 0
        limits[..., 0, :] = 0
        for deterministic, warmup, noise in (
            (True, False, 0.1),
            (True, True, 0.1),
            (False, False, 0.0),
            (False, False, 0.1),
            (False, True, 0.1),
        ):
            learner.settings = hp.model_copy(update={"exploration_std": noise})
            args = rows, masks, limits, deterministic, warmup
            original = [tensor.clone() for tensor in args[:3]]
            torch.manual_seed(71)
            expected = _individual_proposals(learner, *args)
            expected_rng = rng_state()
            torch.manual_seed(71)
            if warmup and not deterministic:
                for actor in learner.actors:
                    monkeypatch.setattr(actor, "forward", lambda _: pytest.fail("unused actor"))
            actual = learner.propose(*args)
            assert torch.equal(rng_state(), expected_rng)
            for result, reference in zip((*actual, *args[:3]), (*expected, *original), strict=True):
                assert result.dtype == reference.dtype
                assert result.shape == reference.shape
                assert torch.equal(result.view(torch.uint8), reference.view(torch.uint8))
