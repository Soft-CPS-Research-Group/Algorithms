"""Check the scalar V5 replay distributions together before returning any scores."""

from collections import defaultdict

import torch
from torch.distributions import Beta, Categorical, Dirichlet, constraints


class ReplayValidation:
    """One local collection per replay, with no change to the scoring graph."""

    def __init__(self):
        self.scalar_inputs = True
        self.logits = []
        self.indices = defaultdict(list)
        self.alphas = []
        self.betas = []
        self.samples = []

    def record(self, distribution, sample=None):
        # Record the normalized logits and rounded samples actually used by
        # PyTorch. The behavior distribution has parameters but no sample.
        if distribution.batch_shape or (sample is not None and sample.ndim != 0):
            self.scalar_inputs = False
            return
        if isinstance(distribution, Categorical):
            logits = distribution.logits
            self.logits.append(logits)
            if sample is not None:
                self.indices[logits.size(-1)].append(sample)
        else:
            self.alphas.append(distribution.concentration1)
            self.betas.append(distribution.concentration0)
            if sample is not None:
                self.samples.append(sample)

    def record_head(self, mode, current, previous, sample):
        """Record owned replay outputs, preserving the original validation order."""
        if mode:
            self.logits.extend((current, previous))
            self.indices[current.numel()].append(sample)
        else:
            a, b = current.unbind()
            pa, pb = previous.unbind()
            self.alphas.extend((a, pa))
            self.betas.extend((b, pb))
            self.samples.append(sample)

    @torch.no_grad()
    def valid(self) -> bool:
        if not self.scalar_inputs:
            return False
        checks = []
        if self.logits:
            # real_vector checks each entry independently, even across masks
            # of different widths. The sample support still depends on width.
            checks.append(Categorical.arg_constraints["logits"].check(torch.cat(self.logits)))
            for width, indices in self.indices.items():
                support = constraints.integer_interval(0, width - 1)
                checks.append(support.check(torch.stack(indices)).all())
        if self.alphas:
            a = torch.stack(self.alphas)
            b = torch.stack(self.betas)
            checks.append(Beta.arg_constraints["concentration1"].check(a).all())
            checks.append(Beta.arg_constraints["concentration0"].check(b).all())
            concentrations = torch.stack((a, b), dim=-1)
            checks.append(Dirichlet.arg_constraints["concentration"].check(concentrations).all())
        if self.samples:
            samples = torch.stack(self.samples)
            checks.append(Beta.support.check(samples).all())
            pairs = torch.stack((samples, 1.0 - samples), dim=-1)
            checks.append(Dirichlet.support.check(pairs).all())
        return not checks or bool(torch.stack(checks).all())
