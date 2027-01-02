"""Reuse verification inputs within a single V5 site decision."""

import numpy as np

from algorithms.ti_marl.runtime.reservation import SiteReservation
from algorithms.ti_marl.runtime.reservation_solver import LinearModel


class CheckedLinearModel(LinearModel):
    # Keep the mutable bounds private. The public verification_problem() still
    # returns a detached snapshot for the original supervised fallback.
    _live_problem = None

    def verify(self, x):
        if not self.loaded:
            return super().verify(x)
        # Loading fixes the columns. Every row addition invalidates the CSR
        # in LinearModel.row, even when it also updates a live relaxation.
        problem = self._live_problem
        if problem is None or problem.rows is not self.matrix:
            problem = self._live_problem = self.verification_problem()
        return problem.verify(x)

    def bound(self, col, lo, hi):
        before = self.bounds[col]
        try:
            super().bound(col, lo, hi)
        except Exception:
            # The Python bounds may have changed before a solver error.
            self._live_problem = None
            raise
        problem = self._live_problem
        if problem is None or before is self.bounds[col]:
            return
        # Only mirror a change when np.asarray(self.bounds) would still infer
        # float64. In particular, never truncate a fractional bound into an
        # initially integral array or narrow higher precision input.
        if (
            problem.bounds.dtype == np.float64
            and type(lo) in (float, np.float64)
            and type(hi) in (float, np.float64)
        ):
            problem.bounds[col] = self.bounds[col]
        else:
            self._live_problem = None


class ActorReservation(SiteReservation):
    model_type = CheckedLinearModel
