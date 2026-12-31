"""V5 CUDA experiment for the elementwise PPO objective of one transition."""

import torch


def vector_terms(replay, traces, credits, clip_eps, entropy_coeff):
    """Preserve replay order. Return None to use scalar arithmetic unchanged."""
    if torch.is_autocast_enabled():
        return None
    rows = []
    device = None
    for site, choices in replay.items():
        for k, log_prob, entropy, _ in choices:
            if device is None:
                device = log_prob.device
                if device.type != "cuda":
                    # CPU vector and scalar exp can round differently.
                    return None
            old = traces[site].choices[k].old_log_prob
            advantage = credits[site][k]
            # Stacking mixed categorical/Beta dtypes would promote some
            # choices before the original scalar arithmetic took place.
            if type(old) is not float or any(
                t.ndim or t.dtype != torch.float32 or t.device != device
                for t in (log_prob, entropy, advantage)
            ):
                return None
            rows.append((log_prob, old, advantage, entropy))
    if not rows:
        return None

    scores, previous, advantages, entropies = zip(*rows)
    log_prob = torch.stack(scores)
    ratio = (log_prob - log_prob.new_tensor(previous)).exp()
    clipped = ratio.clamp(1 - clip_eps, 1 + clip_eps)
    advantage = torch.stack(advantages)
    return (
        -torch.minimum(ratio * advantage, clipped * advantage)
        - entropy_coeff * torch.stack(entropies)
    )
