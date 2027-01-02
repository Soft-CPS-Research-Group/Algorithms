"""Verify an untrusted feasibility candidate in the independent training audit."""

from contextvars import ContextVar
from functools import partial

import numpy as np

from algorithms.ti_marl.runtime.reservation import SiteReservation
from algorithms.ti_marl.runtime.reservation_solver import LinearModel, ReservationUnavailable

# SiteReservation constructs its model inside from_snapshot, possibly retrying
# on a forecast conflict. Do not retain, publish or share candidates between calls.
_request = ContextVar("audit_request", default=None)


def reservation_for_request(view, site, commands, witness):
    token = _request.set((commands, witness))
    try:
        return ProofReservation.from_snapshot(
            view.snapshot,
            site,
            step_seconds=view.forecasts.step_seconds,
            tolerance_soc=view.settings.ev_service_tolerance_ratio,
            reserve_programmes_in_certified_window=view.settings.reserve_programmes_in_certified_window,
            budget_seconds=view.settings.reservation_budget_seconds,
            allow_partial_forecast_horizon=False,
        )
    finally:
        _request.reset(token)


class ProofReservation(SiteReservation):
    """Keep every original constraint and verify the actual post-wrapper command."""

    model_type = partial(LinearModel, defer_solver=True)
    certified = None

    def _maximise_levels(self, fractions, groups):
        request = _request.get()
        if (
            request is not None
            and fractions is self.coverage
            and not self.model.loaded
            and not self.rolling_service_reserve
            and not self.shared_ev_charge_margin
            and not self.departure_margin
            and self.forecast_alert is None
            and self._certify(*request)
        ):
            # The original first solve asks whether *every* service can reach
            # 1. This is already a global upper bound. Partial service still
            # requires the original ordered optimisations.
            return dict.fromkeys(fractions, 1.0)
        return super()._maximise_levels(fractions, groups)

    def _certify(self, commands, x):
        model = self.model
        if (
            type(x) is not np.ndarray
            or x.dtype != np.float64
            or x.shape != (len(model.bounds),)
            or commands.keys() != self.units.keys()
            or any(x[col] != 1.0 for col in self.coverage.values())
        ):
            return False
        # With no loaded solver these additions affect only Python lists.
        # On rejection roll them back before any solver call or diagnosis.
        start = len(model.rows)
        try:
            self._constrain_request(commands)
            if not model.verification_problem().verify(x, strict=True):
                return False
            model.remaining_seconds()
            self.certified = dict(commands)
            self.witness = x
            for col in self.coverage.values():
                model.bound(col, 1.0, 1.0)
            return True
        except ReservationUnavailable:
            return False
        finally:
            if self.certified is None:
                del model.rows[start:]
                del model.limits[start:]
                model.matrix = None

    def check_request(self, commands):
        if self.certified is None:
            return super().check_request(commands)
        if commands != self.certified:
            raise ReservationUnavailable("Request changed after independent verification")
        self.model.remaining_seconds()
