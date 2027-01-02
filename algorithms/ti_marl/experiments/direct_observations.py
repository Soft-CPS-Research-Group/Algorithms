"""Isolate the c69c2e6 table reader on V5, keeping the original safety path."""

from algorithms.comparators.operating_compiler import ComparatorCompiler
from algorithms.ti_marl.experiments.observation_compiler import RuleCompiler


class DirectObservations(RuleCompiler):
    # This trial deliberately excludes the separate 47f17f2 indexing change.
    _apply_safety = ComparatorCompiler._apply_safety
    _constraints = ComparatorCompiler._constraints
    reuse_declarations = False
    _declared = None

    def for_community(self, metadata):
        compiler = super().for_community(metadata)
        if compiler is not self:
            # Keep the execution mode, never the old bindings, readings or state.
            compiler.reuse_declarations = self.reuse_declarations
            compiler.gather_readings = self.gather_readings
        return compiler

    def _dependencies(self):
        # Only frozen commissioning records, sorted by the original compiler.
        # A reload can change them without changing the observation layout.
        if not self.reuse_declarations:
            return super()._dependencies()
        key = self.interface_registry.registry_hash
        if self._declared is None or self._declared[0] != key:
            self._declared = (key, super()._dependencies())
        return self._declared[1]

    def reset_runtime_state(self, *, new_environment=False):
        self._declared = None
        self.adapter.plan = None
        super().reset_runtime_state(new_environment=new_environment)

    def restore_state(self, payload):
        self._declared = None
        self.adapter.plan = None
        super().restore_state(payload)

    def load_checkpoint_state(self, payload):
        self._declared = None
        self.adapter.plan = None
        super().load_checkpoint_state(payload)
