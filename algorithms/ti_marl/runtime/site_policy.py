"""Actor-only TI-MARL site execution against an installation's typed frame compiler."""

import math
from time import monotonic
from dataclasses import asdict, replace

import torch

from algorithms.configuration.agents import canonical_timarl_variant
from algorithms.ti_marl.policy.household import HouseholdActor
from algorithms.ti_marl.policy.joint import JointActor
from algorithms.ti_marl.runtime.commands import TypedCommandBuilder
from algorithms.ti_marl.runtime.contracts import RUNTIME_CONTRACT_VERSION, TypedRuntimeFrame
from algorithms.ti_marl.runtime.forecasts import ForecastInputs, reservation_envelopes


def site_compiler_class(contract):
    from algorithms.comparators.operating_compiler import ComparatorCompiler, TariffOnlyComparatorCompiler
    from algorithms.ti_marl.compiler.compiler import TypedInterfaceCompiler

    if contract.get("observed_view") == "chapter7_v4":
        return TariffOnlyComparatorCompiler
    if contract.get("observed_view") == "chapter7_v5":
        return ComparatorCompiler
    if contract.get("observed_view") is not None:
        raise ValueError("Unknown typed site observation view")
    return TypedInterfaceCompiler


class TypedSitePolicy:
    """One sequential session. The installation owns telemetry, clock and actuator bindings."""

    def __init__(self, actor_path, compiler, *, device="cpu"):
        state = torch.load(actor_path, map_location="cpu", weights_only=True)
        contract = state["serving_contract"]
        if (
            state["format"] != "ti_marl_deployment_bundle_v1"
            or contract["version"] != "ti_marl.serving.v1"
            or contract["input"] != RUNTIME_CONTRACT_VERSION
            or canonical_timarl_variant(state.get("method_variant")) != "V5-Choice-Critic"
            or canonical_timarl_variant(contract["actor_constructor"].get("variant")) != "V5-Choice-Critic"
            or contract.get("comparison_settings")
            or contract["requires_community_coordinator"]
        ):
            raise ValueError("Typed site execution requires a standalone V5-Choice-Critic site actor without a restricted comparison panel")
        if (not isinstance(compiler, site_compiler_class(contract))
                or getattr(compiler, "observed_view", None) != contract.get("observed_view")):
            raise ValueError("Installation compiler differs from the trained observation view")
        if contract["compatibility_signature"] != asdict(compiler.compatibility_signature):
            raise ValueError("Installation compiler differs from the exported typed contract")
        dt = contract["training_step_seconds"]
        if (
            not dt
            or dt != compiler.seconds_per_time_step
            or dt != contract["decision_settings"]["step_seconds"]
        ):
            raise ValueError(
                "Installation and trained actor need the same physical decision interval"
            )
        actors = {
            "standard": JointActor,
            "household": HouseholdActor,
            "household_start": HouseholdActor,
        }
        actor = actors[state.get("actor_readout", "standard")](
            compiler.type_registry, **contract["actor_constructor"]
        )
        for key, value in contract["decision_settings"].items():
            if key not in {
                "step_seconds",
                "tolerance_soc",
                "departure_margin_seconds",
                "reserve_programmes_in_certified_window",
                "rolling_service_reserve",
                "use_partial_ev_outlook",
                "observe_programme_start_solar",
                "reservation_failure",
            }:
                raise ValueError(f"Unknown typed decision setting {key!r}")
            setattr(actor, key, value)
        actor.order_seed = contract.get("evaluation_order_seed", 0)
        actor.load_state_dict(state["actor"], strict=True)
        self.actor = actor.to(device).eval()
        self.compiler = compiler
        self.forecasts = ForecastInputs(
            dt, metered_export_reserve=contract["metered_export_reserve"],
            rolling_service_reserve=actor.rolling_service_reserve,
            adaptive_reservation_error=contract.get("adaptive_reservation_error"),
            frozen_calibration=bool(contract.get("observed_view")) and not (
                contract.get("adaptive_reservation_error") or contract["metered_export_reserve"]
            ),
        )
        self.error_kw = contract["reservation_error_kw"]
        self.commands = TypedCommandBuilder()
        self.last = None
        self.last_reservations = {}

    @classmethod
    def from_bundle(cls, root, *, installation_interfaces=None):
        """Open the sealed actor and the site's approved typed registry for offline integration."""
        from pathlib import Path

        from algorithms.export.portable import confined_path, read_json
        from utils.bundle_validator import validate_bundle_contract

        root = Path(root)
        manifest = read_json(confined_path(root, "artifact_manifest.json"))
        validate_bundle_contract(manifest, root)
        if (
            manifest.get("contract") != "algorithms.bundle.v2"
            or len(manifest["agent"]["artifacts"]) != 1
        ):
            raise ValueError("Expected a single typed policy artifact")
        artifact = manifest["agent"]["artifacts"][0]
        contract = artifact["config"]["serving_contract"]
        directory = Path(artifact["path"]).parent
        actor = confined_path(root, (directory / contract["actor"]).as_posix())
        first = confined_path(root, (directory / contract["site_interfaces"][0]).as_posix())
        compiler = site_compiler_class(contract)(
            contract_version=contract["contract_version"],
            typed_interfaces_dir=installation_interfaces or first.parent,
        )
        compiler.seconds_per_time_step = float(contract["training_step_seconds"])
        return cls(actor, compiler)

    @torch.inference_mode()
    def propose(self, frame: TypedRuntimeFrame, *, issued_forecasts, pv_lag_steps, decision_background_kw=None):
        deadline = monotonic() + 10.0
        if frame.version != RUNTIME_CONTRACT_VERSION or not math.isfinite(frame.timestamp_seconds):
            raise ValueError("Invalid typed runtime clock or contract")
        if self.last and (
            frame.sequence != self.last[0] + 1
            or not math.isclose(
                frame.timestamp_seconds - self.last[1],
                self.forecasts.step_seconds,
                rel_tol=0,
                abs_tol=1e-6,
            )
        ):
            raise ValueError("Expected the next physical decision frame")
        if any(
            not r["issued_at_seconds"] <= r["received_at_seconds"] <= frame.timestamp_seconds
            for r in issued_forecasts.values()
        ):
            raise ValueError("A forecast has not arrived at the current decision time")
        if decision_background_kw is not None:
            if (not decision_background_kw.keys() <= set(frame.active_agent_ids)
                    or any(not row.keys() <= {"total", "L1", "L2", "L3"}
                           or any(type(v) not in (int, float) or not math.isfinite(v) for v in row.values())
                           for row in decision_background_kw.values())):
                raise ValueError("Invalid decision-time passive power evidence")
        incoming = {site: {"site": site, **record} for site, record in issued_forecasts.items()}
        selected = self.forecasts.live.at(frame.timestamp_seconds, None, incoming)
        snapshot = self.compiler.compile_frame(frame)
        snapshot = self.forecasts.snapshot(
            snapshot,
            selected,
            frame.timestamp_seconds,
            error_kw=self.error_kw,
            pv_lag_steps=pv_lag_steps,
            native_policy_price_only=getattr(self.compiler, "native_policy_price_only", False),
        )
        bounds = reservation_envelopes(snapshot, self.compiler.interface_registry, self.error_kw)
        snapshot = replace(snapshot, reservation_envelopes=bounds, decision_background_kw=decision_background_kw)
        result = self.actor(snapshot, deterministic=True, decision_deadline=deadline)
        self.last_reservations = result.diagnostics
        # The installation must receive no actuator command from an unresolved site.
        accepted = tuple(bundle for bundle in result.executed if not result.traces[bundle.agent_id].unresolved)
        commands = self.commands.build(snapshot, accepted)
        self.last = (frame.sequence, frame.timestamp_seconds)
        return commands
