"""Numerical and input contracts of the two reduced charging panels."""

import json
import math
from types import SimpleNamespace

import pytest
import torch

from algorithms.comparators.gnn_dt import FEATURES, GRAPH_SCHEMA, load_trajectories
from algorithms.comparators.paspo import PASPO, joint_ratio_and_kl


@pytest.mark.parametrize(
    ("field", "corrupt", "error"),
    [
        ("edges", [[0, -1]], "outside"),
        ("targets", [[0.0], [1.0]], "Invalid GNN-DT graph"),
    ],
)
def test_gnndt_rejects_misbound_graphs_in_offline_archive(tmp_path, field, corrupt, error):
    graph = {
        "features": [[0.0] * FEATURES] * 2,
        "edges": [[0, 1]],
        "actions": [0.0, 1.0],
        "active": [False, True],
        "targets": [0.0, 1.0],
        field: corrupt,
    }
    archive = {
        "graph_schema": GRAPH_SCHEMA,
        "source": "bau",
        "eligible_start": 0,
        "eligible_end_exclusive": 1,
        "continuation_end_exclusive": 1,
        "steps": [{"absolute_time_step": 0, "reward": 0.0, "site_graphs": {"home": graph}}],
    }
    path = tmp_path / "teacher.jsonl"
    path.write_text(json.dumps(archive), encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        load_trajectories(path, gamma=1.0, horizon=1)


def test_paspo_rejects_an_ev_mode_on_a_stationary_battery_before_planning():
    group = SimpleNamespace(group_id="battery_1", group_type="stationary_storage")
    subject = SimpleNamespace(
        settings=SimpleNamespace(
            ev_service_tolerance_ratio=0.05,
            reserve_programmes_in_certified_window=False,
            reservation_budget_seconds=5,
        ),
        gather=False,
        snapshot=SimpleNamespace(groups_for=lambda site: [group]),
        modes={"battery_1": "CHARGE_EV"},
    )
    with pytest.raises(ValueError, match="CHARGE_EV is incompatible with battery_1"):
        PASPO._domain(subject, "home")


def test_paspo_kl_uses_the_same_joint_allocation_as_its_likelihood_ratio():
    log_two = torch.tensor(math.log(2.0), requires_grad=True)
    ratio, kl = joint_ratio_and_kl([log_two, -log_two])
    assert ratio.requires_grad
    assert float(ratio.detach()) == pytest.approx(1.0)
    assert kl == pytest.approx(0.0)
    ratio, kl = joint_ratio_and_kl([log_two, log_two])
    assert float(ratio.detach()) == pytest.approx(4.0)
    assert kl == pytest.approx(3.0 - math.log(4.0))
