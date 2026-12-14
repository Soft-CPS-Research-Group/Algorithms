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
from algorithms.ti_marl.runtime.forecasts import (
    ESTIMATED,
    MISSING,
    PUBLISHED,
    policy_forecast_series,
)
from algorithms.ti_marl.runtime.reservation_inputs import _parts_by_sensor, physical_reading

_HOUSEHOLD_SLOTS = 24


def published_prices(values, quality):
    """Keep the contiguous published tariff admitted to the local actor."""
    prices = np.asarray(values[0])
    mask = np.asarray(quality)
    valid = (mask[0] == PUBLISHED) & np.all(mask > 0, axis=0) & np.isfinite(prices)
    gaps = np.flatnonzero(~valid)
    return prices[: gaps[0]] if gaps.size else prices


def ev_tariff_signal(ev, prices, rated_kw, battery_kw, margins_kw):
    """Prefer waiting only if the requested charge plus a spare slot fits cheaper prices.

    The live import margin estimates charging time, without promising future
    capacity. The reservation solver still determines all admissible modes.
    """
    need, hours = ev[:2]  # remaining full-power quarters and announced hours
    if not np.isfinite(need) or need <= 2.1 or not np.isfinite(hours) or hours <= 0:
        return 0.0  # keep the terminal dose curve unchanged
    if margins_kw[0] is None or battery_kw is None:
        return 0.0
    limits = [rated_kw, battery_kw, *(value for value in margins_kw if value is not None)]
    if not all(np.isfinite(value) and value > 0 for value in limits):
        return 0.0
    future = prices[1 : int(hours * 4)]
    quarters = need * rated_kw / min(limits)
    if quarters > len(future) - 1:
        return 0.0
    # The zero-based index after the required slots reserves one extra quarter.
    boundary = np.sort(future)[int(np.ceil(quarters))]
    solar_share = ev[5]  # current local PV surplus divided by charger power
    return max(0.0, (prices[0] - boundary) / 0.1) * (1.0 - solar_share)


def minimum_charge_signal(ev, rated_kw, minimum_kw):
    """Estimate when even the smallest quarter-hour charge increases target error.

    Both remaining demand and minimum charge use full-power quarters.
    car_features already accounts for the charger and battery efficiencies.
    The preference tapers to zero at equal absolute errors for charging and waiting.
    """
    need = ev[0]
    if minimum_kw is None or not all(np.isfinite(v) for v in (need, rated_kw, minimum_kw)):
        return 0.0
    if not 0 < minimum_kw <= rated_kw:
        return 0.0
    return max(0.0, 1.0 - 2 * max(0.0, need) * rated_kw / minimum_kw)


def discharge_export_fraction(snapshot, site, group, *, require_zero_pv=False):
    """Scale overlapping battery discharge and local and community exports by the rating.

    All readings describe the last settled interval. This is a preference signal,
    not an attribution of exported energy or a limit on the next action.
    """
    rating = group.max_discharge_power_kw
    if not np.isfinite(rating) or rating <= 0:
        return 0.0
    required = {
        ("self", "net_power_kw"): "local",
        ("community", "community_net_power_kw"): "community",
        (group.module_id, "last_applied_power_kw"): "local",
    }
    pv_key = ("community", "community_pv_power_kw")
    if require_zero_pv:
        required[pv_key] = "community"
    values = {}
    for part in snapshot.parts_for(site):
        key = (part.sensor_id, part.observation_id)
        if key not in required or part.owner_agent_id != site:
            continue
        if (
            key in values
            or not part.policy_input
            or part.scope != required[key]
            or part.unit != "kW"
            or not physical_reading(part)
        ):
            return 0.0
        values[key] = -part.values[0]
    if values.keys() != required.keys():
        return 0.0
    # Protect the daytime solar incentive. The PV reading only qualifies the
    # previous interval and must not enter the minimum of the export powers.
    if require_zero_pv and values.pop(pv_key) != 0.0:
        return 0.0
    return max(0.0, min(rating, *values.values())) / rating


def measured_zero_pv(snapshot, site):
    """Require fresh zero production on both meters available to the actor."""
    required = {
        ("self", "pv_power_kw"): "local",
        ("community", "community_pv_power_kw"): "community",
    }
    seen = set()
    for part in snapshot.parts_for(site):
        key = (part.sensor_id, part.observation_id)
        if key not in required or part.owner_agent_id != site:
            continue
        if (
            key in seen
            or not part.policy_input
            or part.scope != required[key]
            or part.unit != "kW"
            or not physical_reading(part)
            or part.values[0] != 0.0
        ):
            return False
        seen.add(key)
    return seen == required.keys()


def community_solar_surplus_kw(snapshot, site):
    """Scale a home's exported PV surplus by the community net export / PV ratio.

    Only the agent's own admitted meters are available here. The last settled
    exchange is a preference signal, not a forecast or a physical power bound.
    """
    fields = {
        "pv_power_kw": ("self", "local"),
        "non_shiftable_load_power_kw": ("self", "local"),
        "net_power_kw": ("self", "local"),
        "community_net_power_kw": ("community", "community"),
        "community_pv_power_kw": ("community", "community"),
    }
    meters = {}
    for part in snapshot.parts_for(site):
        key = part.observation_id
        if key not in fields or part.owner_agent_id != site or not part.policy_input:
            continue
        if (part.sensor_id, part.scope) != fields[key]:
            continue
        if key in meters or part.unit != "kW" or not physical_reading(part):
            return 0.0
        meters[key] = part.values[0]
    if meters.keys() != fields.keys():
        return 0.0
    pv, load = meters["pv_power_kw"], meters["non_shiftable_load_power_kw"]
    community_pv = meters["community_pv_power_kw"]
    if not community_pv >= pv > load >= 0:
        return 0.0
    site_export = max(0.0, -meters["net_power_kw"])
    community_export = max(0.0, -meters["community_net_power_kw"])
    return min(pv - load, site_export) * min(1.0, community_export / community_pv)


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
        if part.observation_id in fields
        and part.sensor_id == "self"
        and part.owner_agent_id == site
        and part.unit == "kW"
        and part.policy_input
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
    if not (
        obs.get("connected_state") == 1
        and (n > 0 or use_partial_outlook)
        and curves is not None
        and dt == 900
    ):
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
    price, load, pv = curves[:, : max(1, n)]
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
        g.module_id
        for g in groups
        if g.enabled
        and g.group_type == "deferrable"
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
    if (
        not ratio
        or site is None
        or downstream is None
        or not 0 < downstream < min(site, rated_kw)
        or hours <= 0
        or need <= 2.1
    ):  # preserve the terminal dose curve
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

    def __init__(
        self,
        *args,
        stationary_export_solar_gain=0.0,
        stationary_solar_peak=False,
        ev_phase_headroom_ratio=0.0,
        ev_tariff_delay_gain=0.0,
        ev_tariff_buffer_quarters=0,
        ev_minimum_charge_gain=0.0,
        stationary_export_feedback=False,
        stationary_no_pv_idle_bias=0.0,
        stationary_community_surplus=False,
        stationary_outlook="complete",
        shared_ev_charge_margin=False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.stationary_export_solar_gain = stationary_export_solar_gain
        self.stationary_solar_peak = stationary_solar_peak
        self.ev_phase_headroom_ratio = ev_phase_headroom_ratio
        self.ev_tariff_delay_gain = ev_tariff_delay_gain
        self.ev_tariff_buffer_quarters = ev_tariff_buffer_quarters
        self.ev_minimum_charge_gain = ev_minimum_charge_gain
        self.stationary_export_feedback = stationary_export_feedback
        self.stationary_no_pv_idle_bias = stationary_no_pv_idle_bias
        self.stationary_community_surplus = stationary_community_surplus
        self.stationary_outlook = stationary_outlook
        self.shared_ev_charge_margin = shared_ev_charge_margin
        self.ev_gate = scalar_head(FEATURES + 4, self.d_model)
        self.ev_watts = ContinuousDose(scalar_head(FEATURES + 6, self.d_model))
        self.observe_programme_start_solar = False
        self.use_partial_ev_outlook = False
        self.coordination = nn.Parameter(torch.zeros(5, 8))

    def _contexts(self, snapshot):
        contexts = JointActor._contexts(self, snapshot)
        curves = {}
        partial_ev_curves = {}
        tariffs = {}
        storage_curves = {}
        peak_thresholds = {}
        for curve in snapshot.outlooks:
            values, quality = policy_forecast_series(curve)
            quality = np.asarray(quality)
            valid = np.all(quality > 0, axis=0)
            if not valid.size:
                continue
            if self.ev_tariff_delay_gain:
                tariffs[curve.site] = published_prices(values, quality)
            if valid.all():
                curves[curve.site] = np.asarray(values)
                if self.stationary_solar_peak:
                    peak_thresholds[curve.site] = solar_peak_threshold(curves[curve.site], quality)
                continue
            stop = np.flatnonzero(~valid)[0]
            if (
                self.stationary_outlook != "complete"
                and self.rolling_service_reserve
                and self.step_seconds == 900
            ):
                # Use up to six hours. A shorter comparison requires the
                # current and at least one future published price. A hole
                # within the tariff or missing load/PV is not an expiry.
                ends_early = (
                    self.stationary_outlook == "available"
                    and 2 <= stop < _HOUSEHOLD_SLOTS
                    and np.all(quality[0, :stop] == PUBLISHED)
                    and np.all(quality[0, stop:] == MISSING)
                )
                if stop >= _HOUSEHOLD_SLOTS or ends_early:
                    window = np.asarray(values)[:, : min(stop, _HOUSEHOLD_SLOTS)]
                    if np.isfinite(window).all():
                        storage_curves[curve.site] = window
            if self.use_partial_ev_outlook and valid[0]:
                # The last issued tariff may expire after the EV's departure.
                # Keep only consecutive, admitted samples from this decision.
                partial_ev_curves[curve.site] = np.asarray(values)[:, :stop]
        self.household_inputs = {}
        self.ev_tariff_inputs = {}
        self.ev_minimum_penalties = {}
        self.phase_headroom_ports = set()
        for site in snapshot.agent_ids:
            obs = _parts_by_sensor(snapshot, site)
            groups = snapshot.groups_for(site)
            if self.ev_phase_headroom_ratio:
                port = shared_appliance_port(snapshot, site, groups)
                if port is not None:
                    self.phase_headroom_ports.add(port)
            minimum_kw = {}
            if self.ev_minimum_charge_gain:
                for part in snapshot.parts_for(site):
                    if (
                        part.observation_id == "min_charging_power_kw"
                        and part.owner_agent_id == site
                        and part.policy_input
                        and part.unit == "kW"
                        and physical_reading(part)
                    ):
                        # Conflicting declarations cannot justify reducing a charge.
                        minimum_kw[part.sensor_id] = (
                            None if part.sensor_id in minimum_kw else part.values[0]
                        )
            household_curve = curves.get(site)
            ev_curve = partial_ev_curves.get(site, household_curve)
            outstanding = []
            for g in groups:
                reading = obs.get(g.module_id, {})
                if g.group_type == "ev_session":
                    x = car_features(
                        g,
                        reading,
                        ev_curve,
                        self.step_seconds,
                        use_partial_outlook=self.use_partial_ev_outlook,
                    )
                    if x is not None:
                        outstanding.append((g.group_id, x))
                        if g.module_id in minimum_kw and g.enabled and not g.output_unconfirmed:
                            signal = minimum_charge_signal(
                                x, g.max_charge_power_kw, minimum_kw[g.module_id]
                            )
                            if signal:
                                self.ev_minimum_penalties[g.group_id] = (
                                    self.ev_minimum_charge_gain * signal
                                )
            by_port = dict(outstanding)
            if site in tariffs:
                ports = [g for g in groups if g.group_type == "ev_session" and g.enabled]
                if len(ports) == 1 and ports[0].group_id in by_port:
                    port = ports[0]
                    battery_kw = dict(port.reservation_profile).get("ev_battery_rating_kw")
                    hours = obs[port.module_id]["hours_until_departure"]
                    # The schedule may overstate connection time. Count only complete
                    # quarters before the buffered departure for the tariff preference.
                    # A published prefix ending earlier stays intact.
                    cutoff = max(0, int(hours * 4) - self.ev_tariff_buffer_quarters)
                    self.ev_tariff_inputs[port.group_id] = (
                        tariffs[site][:cutoff],
                        battery_kw,
                    )
            for g in groups:
                z = obs.get(g.module_id, {})
                curve = ev_curve if g.group_id in by_port else household_curve
                if g.group_type == "stationary_storage" and curve is None:
                    curve = storage_curves.get(site)
                inputs = None
                solar_bonus = export_fraction = idle_bias = 0.0
                if curve is not None:
                    duration = min(_HOUSEHOLD_SLOTS, curve.shape[1])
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
                    if (
                        g.group_type == "stationary_storage"
                        and self.stationary_export_solar_gain
                        and inputs[4] > 0
                    ):
                        if solar_charge_window(snapshot, site, peak_thresholds.get(site)):
                            solar_bonus = self.stationary_export_solar_gain * inputs[4]
                        elif self.stationary_community_surplus:
                            # Same 4 kW scale as the solar feature. Never stack
                            # two incentives or amplify a smaller issued surplus.
                            signal = min(inputs[4], community_solar_surplus_kw(snapshot, site) / 4)
                            solar_bonus = self.stationary_export_solar_gain * signal
                    if g.group_type == "stationary_storage" and self.stationary_export_feedback:
                        export_fraction = discharge_export_fraction(
                            snapshot,
                            site,
                            g,
                            require_zero_pv=self.stationary_export_feedback == "no_pv",
                        )
                    if (
                        g.group_type == "stationary_storage"
                        and self.stationary_no_pv_idle_bias
                        and inputs[4] <= 0
                        and measured_zero_pv(snapshot, site)
                    ):
                        idle_bias = self.stationary_no_pv_idle_bias
                self.household_inputs[g.group_id] = (
                    by_port.get(g.group_id),
                    inputs,
                    g.max_charge_power_kw,
                    solar_bonus,
                    export_fraction,
                    idle_bias,
                )
        return contexts

    def _distribution(self, context, state, c):
        base = JointActor._distribution(self, context, state, c)
        ev, inputs, rated_kw, solar_bonus, export_fraction, idle_bias = self.household_inputs[
            c.group_id
        ]
        if inputs is None:
            return base
        x = context.new_tensor(inputs)
        modes = self.group_modes[c.group_type]
        if c.group_type == "ev_session" and ev is not None:
            features = context.new_tensor(ev)
            if c.stage == "mode":
                gate = self.ev_gate(features).squeeze() + self.coordination[0] @ x
                if {modes[i] for i in c.allowed} == {"IDLE", "CHARGE_EV"}:
                    if c.group_id in self.ev_tariff_inputs:
                        prices, battery_kw = self.ev_tariff_inputs[c.group_id]
                        signal = ev_tariff_signal(ev, prices, rated_kw, battery_kw, c.margins_kw)
                        gate = gate - self.ev_tariff_delay_gain * signal
                    if c.group_id in self.ev_minimum_penalties:
                        gate = gate - self.ev_minimum_penalties[c.group_id]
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
            shift = self.coordination[4] @ x
            if export_fraction and modes[c.mode] == "DISCHARGE_STATIONARY":
                shift = shift - export_fraction
            shift = shift.clamp(-10, 10)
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
            adjustments = adjustments + active * (self.coordination[3] @ x - idle_bias)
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
