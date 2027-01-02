"""A mutable, single-threaded HiGHS feasibility model for one site decision."""

from __future__ import annotations

import math
from dataclasses import dataclass
from time import monotonic

import numpy as np
from scipy.sparse import csr_matrix

from algorithms.utils.highs_scheduler import highs_scheduler


class ReservationUnavailable(RuntimeError):
    """No independently verified decision was obtained, including on timeout."""


class ReservationInfeasible(ReservationUnavailable):
    """HiGHS proved the current prefix infeasible."""


@dataclass(frozen=True)
class _RequestRows:
    """Detached rows for a small, single-use storage proof with no solver."""

    row: np.ndarray
    column: np.ndarray
    data: np.ndarray
    count: int

    def __matmul__(self, x):
        # Unbuffered addition visits even repeated indices in the original
        # equation order. Unused rows retain zero activity.
        values = self.data * x[self.column]
        activity = np.zeros(self.count, dtype=values.dtype)
        np.add.at(activity, self.row, values)
        return activity


@dataclass(frozen=True)
class VerificationProblem:
    bounds: np.ndarray
    rows: csr_matrix | _RequestRows
    row_bounds: np.ndarray
    integer_columns: tuple[int, ...]

    def verify(self, x, *, strict=False):
        if len(x) != len(self.bounds) or not np.isfinite(x).all():
            return False
        tol = 1e-10 if strict else 1e-6
        if self.bounds.size:
            lower, upper = self.bounds.T
            if (x < lower - tol).any() or (x > upper + tol).any():
                return False
        if self.row_bounds.size:
            lower, upper = self.row_bounds.T
            activity = self.rows @ x
            if strict and not np.isfinite(activity).all():
                return False
            if (activity < lower - tol).any() or (activity > upper + tol).any():
                return False
        if not self.integer_columns:
            return True
        binary = x[list(self.integer_columns)]
        if strict:
            return np.array_equal(binary, np.rint(binary))
        return bool((np.abs(binary - np.rint(binary)) <= tol).all())


class LinearModel:
    def __init__(self, budget_seconds, *, defer_solver=False):
        if not defer_solver:
            import highspy

        if not math.isfinite(budget_seconds) or budget_seconds <= 0:
            raise ValueError("Reservation time budget must be finite and positive")
        self.finish = monotonic() + budget_seconds
        self.solver = None
        if not defer_solver:
            self._create_solver(highspy)
        self.bounds = []
        self.integer = []
        self.rows = []
        self.limits = []
        self.matrix = None
        self._verification = None
        self.cost = {}
        self.loaded = False
        self.solves = 0
        self.relaxation = None
        self.mode_powers = {}
        self.try_relaxation = False

    def _create_solver(self, highspy):
        self.solver = highspy.Highs()
        _, self.lp_primal_tolerance = self.solver.getOptionValue("primal_feasibility_tolerance")
        self.solver.setOptionValue("output_flag", False)
        self.solver.setOptionValue("threads", 1)
        self.solver.setOptionValue("mip_rel_gap", 0.0)
        self.solver.setOptionValue("mip_abs_gap", 0.0)
        self.solver.setOptionValue("mip_feasibility_tolerance", 1e-8)

    def remaining_seconds(self):
        remaining = self.finish - monotonic()
        if remaining <= 0:
            raise ReservationUnavailable("Site reservation time budget expired")
        return remaining

    def var(self, lo=0.0, hi=1.0, *, binary=False):
        if self.loaded:
            raise RuntimeError("All reservation variables must precede the first solve")
        if not math.isfinite(lo) or not math.isfinite(hi) or lo > hi:
            raise ReservationUnavailable(f"Invalid reservation bounds {lo}, {hi}")
        col = len(self.bounds)
        self.bounds.append((lo, hi))
        self._verification = None
        self.matrix = None
        if binary:
            self.integer.append(col)
        return col

    def row(self, terms, lo=-np.inf, hi=np.inf):
        if math.isnan(lo) or math.isnan(hi):
            raise ReservationUnavailable("Invalid reservation equation")
        # Validate and detach the sparse coefficients in one traversal.
        nonzero = {}
        for col, value in terms.items():
            if value:
                if not math.isfinite(value):
                    raise ReservationUnavailable("Invalid reservation equation")
                nonzero[col] = value
        terms = nonzero
        self.rows.append(terms)
        self.limits.append((lo, hi))
        self.matrix = None
        if self.loaded:
            self.solver.addRow(lo, hi, len(terms), list(terms), list(terms.values()))
            if self.relaxation is not None:
                self.relaxation.addRow(lo, hi, len(terms), list(terms), list(terms.values()))

    def bound(self, col, lo, hi):
        if self.bounds[col] == (lo, hi):
            return
        previous = self.bounds[col]
        self.bounds[col] = (lo, hi)
        # A mode probe usually fixes one bit, then releases it. Leave the
        # row bounds and all unrelated columns in place. Only patch a
        # float64 array when the replacement preserves dtype inference.
        problem = self._verification
        if (
            problem is not None
            and problem.rows is self.matrix
            and problem.bounds.dtype == np.float64
            and type(lo) in (float, np.float64)
            and type(hi) in (float, np.float64)
            and type(previous[0]) in (float, np.float64)
            and type(previous[1]) in (float, np.float64)
        ):
            problem.bounds[col] = lo, hi
        else:
            self._verification = None
        if self.loaded:
            self.solver.changeColBounds(col, lo, hi)
            if self.relaxation is not None:
                self.relaxation.changeColBounds(col, lo, hi)

    def fix_calendar(self, bits, witness):
        """Fix one solved block of binary decisions before the next objective."""
        for col in bits:
            value = round(witness[col])
            self.bound(col, value, value)

    def _round_relaxation(self, x):
        free = [j for j in self.integer if self.bounds[j][0] != self.bounds[j][1]]
        for j in free:
            power = self.mode_powers.get(j)
            x[j] = round(x[j]) if power is None else float(x[power] > 1e-8)
        return free

    def _csr(self):
        if self.matrix is None:
            ptr, indices, values = [0], [], []
            for row in self.rows:
                indices.extend(row)
                values.extend(row.values())
                ptr.append(len(values))
            # Column IDs and offsets are generated locally. Supply their final
            # width so SciPy need not infer it by scanning two Python lists.
            shape = len(self.rows), len(self.bounds)
            width = np.int32 if max(*shape, len(values)) < 2**31 else np.int64
            self.matrix = csr_matrix(
                (values, np.asarray(indices, dtype=width), np.asarray(ptr, dtype=width)),
                shape=shape,
            )
        return self.matrix

    def _relaxed_witness(self, cost, known_feasible):
        """Use a warm LP bound, accepting only a verified integer optimum."""
        import highspy

        lp = self.relaxation
        if lp is None:
            lp = highspy.Highs()
            lp.setOptionValue("output_flag", False)
            lp.setOptionValue("threads", 1)
            lp.passModel(self.solver.getLp())
            lp.changeColsIntegrality(len(self.integer), self.integer, np.zeros(len(self.integer), dtype=np.uint8))
            self.relaxation = lp

        def run():
            limit = lp.getRunTime() + min(0.08, self.remaining_seconds() * 0.1)
            lp.setOptionValue("time_limit", limit)
            lp.run()
            return lp.getModelStatus()

        status = run()
        if status == highspy.HighsModelStatus.kInfeasible:
            if known_feasible is None or not self.verify(known_feasible):
                raise ReservationInfeasible("No continuation in the continuous relaxation")
        if status != highspy.HighsModelStatus.kOptimal:
            return None
        bound = lp.getObjectiveValue()
        discrete = bool(cost) and all(j in self.integer and float(v).is_integer() for j, v in cost.items())
        if discrete:
            bound = math.ceil(bound - 1e-7)

        def certifies(x):
            if x is None:
                return False
            # Rank actual binary decisions. With large place values even a
            # feasible solver tolerance can otherwise hide a whole rank.
            value = sum(v * (round(x[j]) if discrete else x[j]) for j, v in cost.items())
            return value <= bound + 1e-8 and self.verify(x)
        if certifies(known_feasible):
            self.remaining_seconds()
            return known_feasible
        x = np.asarray(lp.getSolution().col_value)
        free = self._round_relaxation(x)
        if not self.verify(x):
            if not free:
                return None
            # Keeping the candidate calendar fixed lets the LP restore charger
            # minima and energy balances. This restricted solve is never a
            # proof of infeasibility or a dual bound for the full model.
            bits = x[free].copy()
            lp.changeColsBounds(len(free), free, bits, bits)
            try:
                if run() != highspy.HighsModelStatus.kOptimal:
                    return None
                x = np.asarray(lp.getSolution().col_value)
            finally:
                lows, highs = zip(*(self.bounds[j] for j in free))
                lp.changeColsBounds(len(free), free, lows, highs)
        if certifies(x):
            self.remaining_seconds()
            return x
        return None

    def solve(self, cost=None, *, known_feasible=None):
        """Return an optimal, independently checked primal; never use a timed-out incumbent."""
        import highspy

        if not self.bounds:
            x = np.empty(0)
            if self.verify(x):
                return x
            raise ReservationInfeasible("Unavoidable load exceeds the bound")
        if not self.loaded:
            if self.solver is None:
                self._create_solver(highspy)
            if self.try_relaxation:
                # The same long mixed EV/storage model changes bounds many
                # times. Repeated MIP presolve dominates these prefix proofs.
                self.solver.setOptionValue("presolve", "off")
            problem = self._current_problem()
            lower, upper = problem.bounds.astype(float, copy=False).T
            self.solver.addVars(len(lower), lower, upper)
            if self.integer:
                self.solver.changeColsIntegrality(
                    len(self.integer), self.integer, np.ones(len(self.integer), dtype=np.uint8)
                )
            matrix = problem.rows
            if self.rows:
                lo, hi = problem.row_bounds.T
                self.solver.addRows(
                    len(lo), lo, hi, matrix.nnz, matrix.indptr, matrix.indices, matrix.data
                )
            self.loaded = True
        cost = cost or {}
        if self.cost != cost:
            cols = sorted(self.cost.keys() | cost.keys())
            costs = [cost.get(col, 0.0) for col in cols]
            self.solver.changeColsCost(len(cols), cols, costs)
            if self.relaxation is not None:
                self.relaxation.changeColsCost(len(cols), cols, costs)
            self.cost = dict(cost)

        def optimise():
            # HiGHS measures this limit cumulatively across runs on the model.
            limit = self.solver.getRunTime() + self.remaining_seconds()
            self.solver.setOptionValue("time_limit", limit)
            self.solves += 1
            if self.solver.run() == highspy.HighsStatus.kError:
                raise ReservationUnavailable("HiGHS failed to run the reservation model")
            return self.solver.getModelStatus()

        try:
            with highs_scheduler(highspy, 1, timeout=self.remaining_seconds()):
                if self.try_relaxation:
                    witness = self._relaxed_witness(cost, known_feasible)
                    if witness is not None:
                        return witness
                status = optimise()
                if (
                    status == highspy.HighsModelStatus.kInfeasible
                    and known_feasible is not None
                    and self.verify(known_feasible)
                ):
                    # A previous optimum satisfies the new priority floor. Resolve the
                    # identical problem without reductions before accepting infeasibility.
                    _, presolve = self.solver.getOptionValue("presolve")
                    self.solver.clearSolver()
                    self.solver.setOptionValue("presolve", "off")
                    try:
                        self.solver.setSolution(
                            len(self.bounds),
                            np.arange(len(self.bounds), dtype=np.int32),
                            np.asarray(known_feasible, dtype=float),
                        )
                        status = optimise()
                    finally:
                        self.solver.setOptionValue("presolve", presolve)
        except TimeoutError as exc:
            raise ReservationUnavailable("Site time budget expired waiting for HiGHS") from exc
        if status == highspy.HighsModelStatus.kInfeasible:
            raise ReservationInfeasible("No continuation for these conditions")
        if status != highspy.HighsModelStatus.kOptimal:
            raise ReservationUnavailable(
                f"Unresolved reservation ({self.solver.modelStatusToString(status)})"
            )
        x = np.asarray(self.solver.getSolution().col_value)
        if not self.verify(x):
            raise ReservationUnavailable("Returned witness failed the independent check")
        self.remaining_seconds()
        return x

    def relax_fixed_integers(self):
        # All integer modes (and programme delivery fractions) must be fixed
        # before dropping integrality. Keep the indices for independent checks.
        fixed = [j for j in self.integer if self.bounds[j][0] == self.bounds[j][1]]
        self.try_relaxation = False
        self.relaxation = None
        if fixed:
            self.solver.changeColsIntegrality(
                len(fixed), fixed, np.zeros(len(fixed), dtype=np.uint8)
            )
        if len(fixed) != len(self.integer):
            raise ReservationUnavailable("A discrete choice remained free in the power pass")
        # HiGHS can retain the MIP primal tolerance after solving the calendar.
        # Restore the LP setting before minimising or maximising a continuous setpoint.
        self.solver.setOptionValue("primal_feasibility_tolerance", self.lp_primal_tolerance)

    def _current_problem(self):
        # Private to this model. Only bound() may update the cached columns.
        # Row additions and rollback rebuild the CSR, including before load.
        problem = self._verification
        if problem is None or problem.rows is not self.matrix:
            # Adding command equalities to an independent audit only changes
            # rows. Column additions or incompatible bounds clear the cache.
            bounds = np.asarray(self.bounds) if problem is None else problem.bounds
            columns = tuple(self.integer) if problem is None else problem.integer_columns
            problem = self._verification = VerificationProblem(
                bounds, self._csr(), np.asarray(self.limits), columns
            )
        return problem

    def storage_request_problem(self):
        """Freeze all original constraints without first loading a sparse solver matrix."""
        if self.loaded or self.matrix is not None or len(self.rows) > 64:
            return self.verification_problem()
        row, column, data = [], [], []
        for i, terms in enumerate(self.rows):
            row.extend([i] * len(terms))
            column.extend(terms)
            data.extend(terms.values())
        rows = _RequestRows(
            np.asarray(row, dtype=np.intp), np.asarray(column, dtype=np.intp),
            np.asarray(data), len(self.rows),
        )
        return VerificationProblem(
            np.asarray(self.bounds), rows, np.asarray(self.limits), tuple(self.integer)
        )

    def verification_problem(self):
        # Public snapshots retain their bounds when the prefix changes.
        # The CSR is replaced on mutation, never edited in place.
        problem = self._current_problem()
        return VerificationProblem(
            problem.bounds.copy(), problem.rows, problem.row_bounds.copy(), problem.integer_columns
        )

    def verify(self, x):
        return self._current_problem().verify(x)
