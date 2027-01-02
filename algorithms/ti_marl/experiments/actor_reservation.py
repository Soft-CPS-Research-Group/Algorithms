"""Short-lived feasibility checks for one standard V5 actor decision."""

import math

import numpy as np

from algorithms.ti_marl.runtime.reservation import SiteReservation
from algorithms.ti_marl.runtime.reservation_solver import LinearModel


class ActorLinearModel(LinearModel):
    def verify(self, x):
        problem = self._current_problem()
        if (
            type(x) is not np.ndarray
            or x.dtype != np.float64
            or x.ndim != 1
            or not 0 < len(x) <= 24
            or len(x) != len(problem.bounds)
            or len(problem.row_bounds) > 48
            or problem.bounds.dtype != np.float64
            or problem.row_bounds.dtype != np.float64
            or problem.rows.dtype != np.float64
        ):
            return problem.verify(x)
        # For short vectors the temporary NumPy reductions cost more than
        # the comparisons. Keep the CSR product and every float64 operation
        # in their original order. Strict audit checks use their own model.
        tol = 1e-6
        values = x.tolist()
        for value, (lower, upper) in zip(values, problem.bounds.tolist(), strict=True):
            if not math.isfinite(value) or value < lower - tol or value > upper + tol:
                return False
        activity = (problem.rows @ x).tolist()
        for value, (lower, upper) in zip(activity, problem.row_bounds.tolist(), strict=True):
            if value < lower - tol or value > upper + tol:
                return False
        for col in problem.integer_columns:
            value = values[col]
            if abs(value - round(value)) > tol:
                return False
        return True


class DecisionReservation(SiteReservation):
    model_type = ActorLinearModel

    def admissible_modes(self, key):
        if (
            key in self.mode_cache
            or self.n != 1
            or len(self.units) != 1
            or key not in self.units
            or self.fixed_modes
            or self.coverage
            or self.service_status
            or self.forecast_alert is not None
            or self.declared_modes
            or self.charging_rule_decisions is not None
            or self.rolling_service_reserve
            or self.shared_ev_charge_margin
            or self.departure_margin
        ):
            return super().admissible_modes(key)
        unit = self.units[key]
        if (
            unit.battery is None
            or unit.deadline_seconds is not None
            or unit.target_kwh is not None
            or unit.programme_kw
            or next(iter(self.modes[key]), None) != "IDLE"
            or not self.modes[key].keys() <= {"IDLE", "CHARGE_STATIONARY", "DISCHARGE_STATIONARY"}
            or not self.binary
            or any(self.witness[col] != 0.0 for col in self.controls.values())
        ):
            return super().admissible_modes(key)
        self.model.remaining_seconds()
        # A mode probe only fixes switch columns. With zero power the same
        # energy trajectory may witness every switch assignment. Prove each
        # one against all current constraints, including taper and reserves.
        problem = self.model._current_problem()
        candidates = {}
        for name, mode in self.modes[key].items():
            if not mode.available_now or (name != "IDLE" and (key, 0, name) not in self.binary):
                continue
            # Never use the verifier tolerance to bridge a positive minimum
            # or to qualify a forced setpoint as a zero-power alternative.
            if name != "IDLE" and (mode.min_kw != 0.0 or mode.forced_fraction is not None):
                return super().admissible_modes(key)
            x = self.witness.copy()
            for (_, _, kind), col in self.binary.items():
                x[col] = float(name == kind)
            if not problem.verify(x, strict=True):
                # This says nothing about feasibility at nonzero power.
                # The solver, its bounds and the original witness are untouched.
                return super().admissible_modes(key)
            candidates[key, name] = x
        if not candidates:
            return super().admissible_modes(key)
        self.model.remaining_seconds()
        # A continuous choice will obtain its final witness from the original
        # LP extrema and selected setpoint. IDLE has no such pass. Leave its
        # witness unset so _fix_witness tests the original initial solution
        # under the fixed bits, exactly like the first IDLE probe, including
        # the solver's signed zeros when it needs to solve again.
        self.mode_witnesses.update(
            (slot, x) for slot, x in candidates.items() if slot[1] != "IDLE"
        )
        self.mode_cache[key] = tuple(name for _, name in candidates)
        return self.mode_cache[key]


class CalendarLinearModel(ActorLinearModel):
    """Keep the live checker across binary fixes in a single actor calendar."""

    _proved_problem = None
    _proved_vector = None
    _switches = None

    def _round_relaxation(self, x):
        """Map the current LP solution to discrete switches in column order."""
        if (
            not self.loaded
            or len(self.integer) < 80
            or type(x) is not np.ndarray
            or x.dtype != np.float64
            or x.shape != (len(self.bounds),)
        ):
            return super()._round_relaxation(x)
        if self._switches is None:
            # Wiring is final when the model is loaded. A power column is
            # continuous, so no binary assignment can affect a later read.
            cols = np.asarray(self.integer, dtype=np.intp)
            powers = np.asarray([self.mode_powers.get(j, -1) for j in self.integer], dtype=np.intp)
            self._switches = cols, powers
        cols, powers = self._switches
        bounds = self._current_problem().bounds
        mask = bounds[cols, 0] != bounds[cols, 1]
        free = cols[mask]
        source = powers[mask]
        has_power = source >= 0
        starts = free[~has_power]
        if not np.isfinite(x[starts]).all():
            return super()._round_relaxation(x)
        # np.rint retains negative zero, whereas round(x) returns an int.
        x[starts] = np.rint(x[starts]) + 0.0
        x[free[has_power]] = x[source[has_power]] > 1e-8
        return free.tolist()

    def fix_calendar(self, bits, witness):
        """Fix disjoint binary columns together between two solver operations."""
        problem = self._verification
        if (
            len(bits) < 6
            or not self.loaded
            or problem is None
            or problem.rows is not self.matrix
            or problem.bounds.dtype != np.float64
            or type(witness) is not np.ndarray
            or witness.dtype != np.float64
            or witness.ndim != 1
        ):
            return super().fix_calendar(bits, witness)
        # Use the same ties-to-even rounding and the same positive zero
        # as round(np.float64). Keep fixed columns untouched.
        changes = []
        values = []
        for col in sorted(bits):
            value = float(round(float(witness[col])))
            if self.bounds[col] != (value, value):
                changes.append(col)
                values.append(value)
        if not changes:
            return
        cols = np.asarray(changes, dtype=np.int32)
        fixed = np.asarray(values, dtype=np.float64)
        import highspy

        for backend in (self.solver, self.relaxation):
            if backend is not None:
                status = backend.changeColsBounds(len(cols), cols, fixed, fixed)
                if status != highspy.HighsStatus.kOk:
                    # Reapply the full block through the scalar path.
                    return super().fix_calendar(bits, witness)
        problem.bounds[cols] = fixed[:, None]
        for col, value in zip(changes, values, strict=True):
            self.bounds[col] = (value, value)

    def bound(self, col, lo, hi):
        # Programme starts and future modes are rounded to Python ints.
        # Fixing a float column at exactly 0 or 1 need not change its dtype
        # or rebuild all the other columns and row bounds.
        if type(lo) is type(hi) is int and lo == hi and lo in (0, 1):
            lo = hi = float(lo)
        super().bound(col, lo, hi)

    def verify(self, x):
        if (
            type(x) is not np.ndarray
            or x.dtype != np.float64
            or x.ndim != 1
            or not x.flags.c_contiguous
            or len(x) <= 24
            or len(x) != len(self.bounds)
        ):
            return super().verify(x)
        problem = self._current_problem()
        # The private problem owns immutable rows and integer indices.
        # Only the column bounds can change in place. Check them on every
        # call, even when an identical vector already proved the other rows.
        vector = x.tobytes()
        if self._proved_problem is problem and self._proved_vector == vector:
            lower, upper = problem.bounds.T
            return not ((x < lower - 1e-6).any() or (x > upper + 1e-6).any())
        if not problem.verify(x):
            return False
        self._proved_problem = problem
        self._proved_vector = vector
        return True


class CalendarReservation(DecisionReservation):
    model_type = CalendarLinearModel
