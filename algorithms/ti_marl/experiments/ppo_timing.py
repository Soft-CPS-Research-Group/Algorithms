"""One set of disjoint phase durations per real PPO call in the paired trials."""

from time import perf_counter

import torch


class PhaseTimer:
    """Wait for the model device only at phase boundaries, never per site."""

    def __init__(self, device):
        self.device = device
        self.rollouts = []

    def now(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return perf_counter()

    def start(self):
        return {"start": self.now()}

    def finish(self, steps, marks):
        end = self.now()
        start = marks["start"]
        # A rollout with no eligible decisions can end before the critic.
        critic = marks.get("critic", end)
        credit = marks.get("credit", end)
        actor = marks.get("actor", end)
        self.rollouts.append(
            {
                "steps": steps,
                "graphs": marks.get("graphs", 0),
                **{k: v for k, v in marks.items() if k.startswith("replay_")},
                **({"actor_graphs": marks["actor_graphs"]} if "actor_graphs" in marks else {}),
                **(
                    {"density_graphs": marks["density_graphs"]} if "density_graphs" in marks else {}
                ),
                "seconds": end - start,
                "returns_seconds": critic - start,
                "critic_seconds": credit - critic,
                "credit_seconds": actor - credit,
                "actor_seconds": end - actor,
            }
        )

    def metrics(self):
        metrics = {"Runtime/ppo_calls": len(self.rollouts)}
        for i, row in enumerate(self.rollouts):
            metrics.update({f"Runtime/ppo_{i}_{key}": value for key, value in row.items()})
        return metrics
