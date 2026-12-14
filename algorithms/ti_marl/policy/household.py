"""V2 household readouts shared across devices of the same type.

The physical decoder still chooses admissible modes and power intervals jointly.
Forecast conditioning and transferred EV dosage operate on each port's own state.
"""

import numpy as np
import torch
from torch import nn
from torch.distributions import Beta, Categorical

from algorithms.ti_marl.policy.ev_dose import FEATURES, ContinuousDose, scalar_head
from algorithms.ti_marl.policy.joint import JointActor
from algorithms.ti_marl.runtime.forecasts import ESTIMATED, PUBLISHED, policy_forecast_series
from algorithms.ti_marl.runtime.reservation_inputs import _parts_by_sensor, physical_reading


def solar_peak_threshold(values, quality):
    """Use only the site's admitted six-hour load and PV outlook."""
    if values.shape[1] < 24:
        return None
    # Slot zero may be the current meter. Flat fallback at future leads
    # cannot establish whether a larger surplus is expected later.
    if not np.isin(quality[1:3, 1:24], (ESTIMATED, PUBLISHED)).all():
        return None
    surplus = values[2, :24] - values[1, :24]
    threshold = 0.9 * surplus.max()
    if threshold > 0 and surplus[0] >= threshold:
        return threshold
    return None


def solar_charge_window(snapshot, site, peak_threshold_kw):
    """Require metered surplus near the export limit or the forecast peak."""
    declarations = getattr(snapshot, "electrical_declarations", None) or {}
    rating = declarations.get(site, {}).get("grid_export", {})
    limit = rating.get("max")
    if rating.get("unit") != "kW" or limit is None or not np.isfinite(limit) or limit < 0:
        return False
    fields = {"pv_power_kw", "non_shiftable_load_power_kw"}
    meters = {
        part.observation_id: part.values[0]
        for part in snapshot.parts_for(site)
        if part.observation_id in fields and part.sensor_id == "self"
        and part.owner_agent_id == site and part.unit == "kW" and part.policy_input
        and physical_reading(part)
    }
    if meters.keys() != fields:
        return False
    surplus = meters["pv_power_kw"] - meters["non_shiftable_load_power_kw"]
    threshold = 0.9 * limit
    if peak_threshold_kw is not None:
        threshold = min(threshold, peak_threshold_kw)
    return surplus > 0 and surplus >= threshold


def car_features(group, obs, curves, dt, *, use_partial_outlook=False):
    """Keep the announced departure time and summarise only the issued forecast samples."""
    hours = obs.get("hours_until_departure")
    if hours is None or not np.isfinite(hours) or hours < 0:
        return None
    n = int(np.ceil(hours * 4 - 1e-6))
    if not (obs.get("connected_state") == 1 and (n > 0 or use_partial_outlook)
            and curves is not None and dt == 900):
        return None
    if (
        curves.shape[1] == 0
        or (n > curves.shape[1] and not use_partial_outlook)
        or not {
            "connected_ev_required_soc_departure",
            "connected_ev_soc",
            "connected_ev_battery_capacity_kwh",
        }
        <= obs.keys()
    ):
        return None
    price, load, pv = curves[:, :max(1, n)]
    charger_eta = obs.get("charge_efficiency_at_max_ratio", obs.get("charger_efficiency_ratio"))
    battery_eta = dict(group.reservation_profile).get("battery_efficiency")
    if charger_eta is None or battery_eta is None:
        return None
    eta = charger_eta * battery_eta**0.5
    power = group.max_charge_power_kw
    if power <= 0 or eta <= 0 or obs.get("can_discharge", 0):
        return None
    need = (
        (obs["connected_ev_required_soc_departure"] - obs["connected_ev_soc"])
        * obs["connected_ev_battery_capacity_kwh"]
        / (0.25 * power * eta)
    )
    sun = np.clip((pv - load) / power, 0.0, 1.0)
    later = sun[1:].sum()
    return (
        need,
        n / 4,
        (n - need) / 4,
        price[0] / 0.1,
        (price[0] - price.mean()) / 0.1,
        sun[0],
        sun[0] - sun.mean(),
        float(need <= 1e-7),
        (price[0] - price.min()) / 0.1,
        (price.max() - price[0]) / 0.1,
        sun.max() - sun[0],
        np.clip(need - (price[1:] < price[0]).sum(), -6, 6),
        np.clip(need - (price[1:] <= price[0]).sum(), -6, 6),
        min(later, 6),
        np.clip(need - later, -6, 6),
    )


def dose_bounds(choice, rated_kw):
    """Express the native feasible interval in the nominal EV head's units."""
    ratio = choice.scale_kw / rated_kw
    return choice.lower * ratio, choice.upper * ratio


def shared_appliance_port(snapshot, site, groups):
    """Find a lone single-phase EV sharing its phase with an idle appliance."""
    ports = [g for g in groups if g.enabled and g.group_type == "ev_session"]
    if len(ports) != 1:
        return None
    port = ports[0]
    phases = [phase for phase, weight in port.phase_weights if weight > 0]
    if len(phases) != 1:
        return None
    sensors = {
        g.module_id for g in groups if g.enabled and g.group_type == "deferrable"
        and dict(g.phase_weights).get(phases[0], 0) > 0
    }
    if not sensors:
        return None
    required = {(sensor, key) for sensor in sensors for key in ("pending", "running")}
    seen = set()
    for part in snapshot.parts_for(site):
        key = (part.sensor_id, part.observation_id)
        if key not in required or part.owner_agent_id != site or not part.policy_input:
            continue
        if key in seen or not physical_reading(part) or part.values[0] != 0:
            return None
        seen.add(key)
    return port.group_id if seen == required else None


def phase_aware_dose(distribution, choice, ev, rated_kw, ratio):
    """Leave a soft margin for unannounced starts when EV charging has slack.

    The simulator checks starts against the previous settled phase power.
    Change only the mean above the required average, retaining the feasible
    interval and the same Beta concentration for rollout and policy replay.
    """
    site, downstream = choice.margins_kw
    need, hours = ev[:2]  # remaining full-power quarters and time to departure
    if (not ratio or site is None or downstream is None or not 0 < downstream < min(site, rated_kw)
            or hours <= 0 or need <= 2.1):  # preserve the terminal dose curve
        return distribution
    lo, hi = choice.lower * choice.scale_kw, choice.upper * choice.scale_kw
    if hi <= lo or abs(hi - downstream) > 1e-5:
        return distribution
    floor = max(lo, need * rated_kw / (4 * hours))
    if floor >= hi:
        return distribution
    spare = (distribution.mean - (floor - lo) / (hi - lo)).clamp_min(0)
    shift = spare * min(0.5, ratio * hi / (hi - floor))
    a, b = distribution.concentration1, distribution.concentration0
    change = shift * (a + b)
    return Beta(a - change, b + change)


class HouseholdActor(JointActor):
    """Per-port continuous EV head and learned adjustments for joint household decisions."""

    def __init__(self, *args, stationary_export_solar_gain=0.0, stationary_solar_peak=False,
                 ev_phase_headroom_ratio=0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.stationary_export_solar_gain = stationary_export_solar_gain
        self.stationary_solar_peak = stationary_solar_peak
        self.ev_phase_headroom_ratio = ev_phase_headroom_ratio
        self.ev_gate = scalar_head(FEATURES + 4, self.d_model)
        self.ev_watts = ContinuousDose(scalar_head(FEATURES + 6, self.d_model))
        self.observe_programme_start_solar = False
        self.use_partial_ev_outlook = False
        self.coordination = nn.Parameter(torch.zeros(5, 8))

    def _contexts(self, snapshot):
        contexts = JointActor._contexts(self, snapshot)
        curves = {}
        partial_ev_curves = {}
        peak_thresholds = {}
        for curve in snapshot.outlooks:
            values, quality = policy_forecast_series(curve)
            quality = np.asarray(quality)
            valid = np.all(quality > 0, axis=0)
            if not valid.size:
                continue
            if valid.all():
                curves[curve.site] = np.asarray(values)
                if self.stationary_solar_peak:
                    peak_thresholds[curve.site] = solar_peak_threshold(curves[curve.site], quality)
            elif self.use_partial_ev_outlook and valid[0]:
                # The last issued tariff may expire after the EV's departure.
                # Keep only consecutive, admitted samples from this decision.
                stop = np.flatnonzero(~valid)[0]
                partial_ev_curves[curve.site] = np.asarray(values)[:, :stop]
        self.household_inputs = {}
        self.phase_headroom_ports = set()
        for site in snapshot.agent_ids:
            obs = _parts_by_sensor(snapshot, site)
            groups = snapshot.groups_for(site)
            if self.ev_phase_headroom_ratio:
                port = shared_appliance_port(snapshot, site, groups)
                if port is not None:
                    self.phase_headroom_ports.add(port)
            household_curve = curves.get(site)
            ev_curve = partial_ev_curves.get(site, household_curve)
            outstanding = []
            for g in groups:
                reading = obs.get(g.module_id, {})
                if g.group_type == "ev_session":
                    x = car_features(
                        g, reading, ev_curve, self.step_seconds,
                        use_partial_outlook=self.use_partial_ev_outlook,
                    )
                    if x is not None:
                        outstanding.append((g.group_id, x))
            by_port = dict(outstanding)
            for g in groups:
                z = obs.get(g.module_id, {})
                curve = ev_curve if g.group_id in by_port else household_curve
                inputs = None
                solar_bonus = 0.0
                if curve is not None:
                    duration = min(24, curve.shape[1])
                    p, load, pv = curve[:, :duration]
                    n = max(
                        1,
                        min(
                            duration,
                            int(
                                np.ceil(z.get("cycle_duration_steps", 1) * self.step_seconds / 900)
                            ),
                        ),
                    )
                    price = p[:n].mean()
                    sun = (pv[:n] - load[:n]).mean()
                    rivals = [x for key, x in outstanding if g.group_id != key and x[0] > 0]
                    urgency = max((x[0] / max(1, 4 * x[1]) for x in rivals), default=0.0)
                    device_state = z.get("soc", 0.0) - 0.5
                    if self.observe_programme_start_solar and g.group_type == "deferrable":
                        # Start demand is incurred immediately. The mean across the
                        # cycle cannot distinguish solar now from solar arriving later.
                        device_state = np.clip((pv[0] - load[0]) / 4, 0.0, 2.0)
                    inputs = (
                        1.0,
                        (price - p.mean()) / 0.1,
                        (price - p.min()) / 0.1,
                        (p.max() - price) / 0.1,
                        np.clip(sun / 4, -2, 2),
                        device_state,
                        urgency,
                        z.get("urgency_ratio", 0.0),
                    )
                    if (g.group_type == "stationary_storage" and self.stationary_export_solar_gain
                            and inputs[4] > 0 and solar_charge_window(
                                snapshot, site, peak_thresholds.get(site)
                            )):
                        solar_bonus = self.stationary_export_solar_gain * inputs[4]
                self.household_inputs[g.group_id] = (
                    by_port.get(g.group_id),
                    inputs,
                    g.max_charge_power_kw,
                    solar_bonus,
                )
        return contexts

    def _distribution(self, context, state, c):
        base = JointActor._distribution(self, context, state, c)
        ev, inputs, rated_kw, solar_bonus = self.household_inputs[c.group_id]
        if inputs is None:
            return base
        x = context.new_tensor(inputs)
        modes = self.group_modes[c.group_type]
        if c.group_type == "ev_session" and ev is not None:
            features = context.new_tensor(ev)
            if c.stage == "mode":
                gate = self.ev_gate(features).squeeze() + self.coordination[0] @ x
                active = modes.index("CHARGE_EV")
                return Categorical(
                    logits=base.logits + gate * x.new_tensor([i == active for i in c.allowed])
                )
            z = torch.cat((features, x.new_tensor(dose_bounds(c, rated_kw))))
            residual = self.ev_watts(z).squeeze().double().clamp(-14, 14)
            dose = Beta(
                base.concentration1.double() * residual.clamp_min(0).exp(),
                base.concentration0.double() * (-residual).clamp_min(0).exp(),
            )
            if c.group_id in self.phase_headroom_ports and modes[c.mode] == "CHARGE_EV":
                return phase_aware_dose(dose, c, ev, rated_kw, self.ev_phase_headroom_ratio)
            return dose
        if c.group_type == "stationary_storage" and c.stage == "power":
            # A separate learned magnitude can reduce a discharge even when the
            # physical decoder has enough headroom for the full battery rating.
            shift = (self.coordination[4] @ x).clamp(-10, 10)
            return Beta(
                base.concentration1 * shift.clamp_min(0).exp(),
                base.concentration0 * (-shift).clamp_min(0).exp(),
            )
        if c.stage != "mode" or c.group_type not in {"stationary_storage", "deferrable"}:
            return base
        storage = c.group_type == "stationary_storage"
        score = self.coordination[1 if storage else 2] @ x
        if solar_bonus:
            score = score + solar_bonus
        direction = {"START": 1, "CHARGE_STATIONARY": 1, "DISCHARGE_STATIONARY": -1}
        adjustments = x.new_tensor([direction.get(modes[i], 0) for i in c.allowed]) * score
        if storage:
            active = x.new_tensor([modes[i] != "IDLE" for i in c.allowed])
            adjustments = adjustments + active * (self.coordination[3] @ x)
        return Categorical(logits=base.logits + adjustments)

    def initialise_from_ev(self, source):
        """Transfer identical V2 architecture, including the learned continuous power law."""
        if source.d_model != self.d_model or source.group_modes != self.group_modes:
            raise ValueError("Incompatible V2 EV checkpoint")
        # The isolated experiment also contains an endpoint classifier. This controller
        # uses its continuous interior power law and the native joint decoder.
        transferred = {k: v for k, v in source.state_dict().items() if not k.startswith("ev_band.")}
        missing, extra = self.load_state_dict(transferred, strict=False)
        if missing != ["coordination"] or extra:
            raise ValueError("Incompatible V2 EV parameter names")
