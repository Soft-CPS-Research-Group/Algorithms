"""Critic-first PPO on recorded physical intervals and sampled action choices."""

import torch

from algorithms.comparators.hybrid_networks import sampled_choices


def minibatches(count, size):
    order = torch.randperm(count).tolist()
    for start in range(0, count, size):
        yield order[start : start + size]


def return_scale(targets):
    return torch.cat(targets).std(unbiased=False).clamp_min(1.0)


def choice_objective(scores, old_scores, entropies, advantages, settings):
    """Sum the clipped conditional objectives for one instant (chapter 6)."""
    changes = scores - old_scores
    ratios = changes.exp()
    clipped = ratios.clamp(1 - settings.clip_eps, 1 + settings.clip_eps)
    loss = (
        -torch.minimum(ratios * advantages, clipped * advantages)
        - settings.entropy_coeff * entropies
    )
    log_ratio = changes.detach()
    return loss.sum(), (log_ratio.expm1() - log_ratio).sum().item()


class OnPolicyLearner:
    def __init__(self, network, settings):
        self.network = network
        self.settings = settings
        self.rollout = []
        value_modules = [network.value]
        if hasattr(network, "state"):
            value_modules.append(network.state)
        if hasattr(network, "central"):
            value_modules.append(network.central)
        self.value_params = [p for module in value_modules for p in module.parameters()]
        value_ids = {id(p) for p in self.value_params}
        self.actor_params = [p for p in network.parameters() if id(p) not in value_ids]
        self.actor_optimizer = torch.optim.Adam(self.actor_params, lr=settings.actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.value_params, lr=settings.critic_lr)

    def returns(self, gamma):
        samples = []
        trace = {}
        community_trace = 0.0
        for frame, reward, future, terminal, boundary in reversed(self.rollout):
            baseline = frame["value"]
            if self.network.family == "PaddedMAPPO":
                # A departure does not end the common discounted return.
                value = baseline[0] if baseline.numel() else 0.0
                next_value = next(iter(future.values()), 0.0)
                delta = reward + gamma * (not terminal) * next_value - value
                tail = 0.0 if boundary else community_trace
                community_trace = delta + gamma * self.settings.gae_lambda * tail
                target = baseline + community_trace
            else:
                next_trace = {}
                for i, site in enumerate(frame["sites"]):
                    delta = reward + gamma * (not terminal) * future.get(site, 0.0) - baseline[i]
                    tail = 0.0 if boundary else trace.get(site, 0.0)
                    next_trace[site] = delta + gamma * self.settings.gae_lambda * tail
                trace = next_trace
                target = baseline + torch.stack(list(trace.values()))
            samples.append((frame, target))
        return samples

    def train_step(self, gamma):
        if not self.rollout:
            return
        samples = self.returns(gamma)
        self.rollout.clear()
        targets = [target for _, target in samples if target.numel()]
        if not targets:
            return
        settings = self.settings
        scale = return_scale(targets)
        for _ in range(settings.ppo_epochs):
            for indices in minibatches(len(samples), settings.minibatch_size):
                self.critic_optimizer.zero_grad()
                for index in indices:
                    frame, target = samples[index]
                    if target.numel():
                        values = self.network.values(frame["inputs"][0])
                        ((values - target).square().sum() / len(indices)).backward()
                torch.nn.utils.clip_grad_norm_(self.value_params, 0.5)
                self.critic_optimizer.step()

        with torch.no_grad():
            advantages = [
                (target - self.network.values(frame["inputs"][0])) / scale
                if target.numel()
                else target
                for frame, target in samples
            ]
        for _ in range(settings.ppo_epochs):
            for indices in minibatches(len(samples), settings.minibatch_size):
                kl_sum, choice_count = 0.0, 0
                self.actor_optimizer.zero_grad()
                for index in indices:
                    frame, target = samples[index]
                    if not target.numel():
                        continue
                    rows, masks, bounds = frame["inputs"]
                    active = sampled_choices(masks, bounds, frame["modes"])
                    if not active.any():
                        continue
                    *_, scores, entropy = self.network.policy(
                        rows, masks, bounds, given=(frame["modes"], frame["unit"])
                    )
                    site_credit = advantages[index][:, None, None].expand_as(scores)
                    loss, kl = choice_objective(
                        scores[active],
                        frame["log_prob"][active],
                        entropy[active],
                        site_credit[active],
                        settings,
                    )
                    (loss / len(indices)).backward()
                    kl_sum += kl
                    choice_count += int(active.sum())
                if not choice_count:
                    continue
                if kl_sum / choice_count > settings.target_kl:
                    self.actor_optimizer.zero_grad(set_to_none=True)
                    return
                torch.nn.utils.clip_grad_norm_(self.actor_params, 0.5)
                self.actor_optimizer.step()
