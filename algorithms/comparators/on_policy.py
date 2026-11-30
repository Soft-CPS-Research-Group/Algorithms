"""One clipped PPO update over the stored mixed-action likelihoods."""

import torch
from torch.nn import functional as F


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
        value_params = [p for module in value_modules for p in module.parameters()]
        value_ids = {id(p) for p in value_params}
        self.optimizer = torch.optim.Adam(
            [
                {
                    "params": [p for p in network.parameters() if id(p) not in value_ids],
                    "lr": settings.actor_lr,
                },
                {"params": value_params, "lr": settings.critic_lr},
            ]
        )

    def train_step(self, gamma):
        if not self.rollout:
            return
        settings = self.settings
        samples = []
        trace = {}
        community_trace = 0.0
        for frame, reward, future, terminal, boundary in reversed(self.rollout):
            if self.network.family == "PaddedMAPPO":
                # The pooled critic has one community value, repeated across
                # sites. A site leaving never terminates the community return.
                baseline = frame["value"]
                current = baseline[0] if len(baseline) else 0.0
                next_value = next(iter(future.values()), 0.0)
                delta = reward + gamma * (not terminal) * next_value - current
                tail = 0.0 if boundary else community_trace
                community_trace = delta + gamma * settings.gae_lambda * tail
                if len(baseline):
                    advantage = community_trace.expand_as(baseline)
                    samples.append((frame, advantage, baseline + advantage))
                continue
            next_trace = {}
            for i, site in enumerate(frame["sites"]):
                old = frame["value"][i]
                delta = reward + gamma * (not terminal) * future.get(site, 0.0) - old
                next_trace[site] = delta + gamma * settings.gae_lambda * (
                    trace.get(site, 0.0) if not boundary else 0.0
                )
            if next_trace:
                advantage = torch.stack(list(next_trace.values()))
                samples.append((frame, advantage, frame["value"] + advantage))
            trace = next_trace
        self.rollout.clear()
        if not samples:
            return
        all_adv = torch.cat([adv for _, adv, _ in samples])
        mean, spread = all_adv.mean(), all_adv.std(unbiased=False).clamp_min(1e-8)
        for _ in range(settings.ppo_epochs):
            order = torch.randperm(len(samples)).tolist()
            epoch_kl = 0.0
            for offset in range(0, len(order), settings.minibatch_size):
                self.optimizer.zero_grad()
                indices = order[offset : offset + settings.minibatch_size]
                for j in indices:
                    frame, adv, target = samples[j]
                    rows, masks, bounds = frame["inputs"]
                    *_, log_prob, entropy = self.network.policy(
                        rows, masks, bounds, given=(frame["modes"], frame["unit"])
                    )
                    values = self.network.values(rows)
                    advantage = (adv - mean) / spread
                    log_ratio = log_prob - frame["log_prob"]
                    ratio = log_ratio.exp()
                    epoch_kl += float((ratio.detach() - 1 - log_ratio.detach()).mean())
                    clipped = ratio.clamp(1 - settings.clip_eps, 1 + settings.clip_eps)
                    policy = -torch.minimum(ratio * advantage, clipped * advantage).mean()
                    loss = (
                        policy
                        + 0.5 * F.mse_loss(values, target)
                        - settings.entropy_coeff * entropy.mean()
                    )
                    (loss / len(indices)).backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), 0.5)
                self.optimizer.step()
            if epoch_kl / len(samples) > settings.target_kl:
                break
