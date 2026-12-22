"""Compact first-command evidence for changing equipment inventories."""

import math


def record_commands(rows, step, site, check, entries):
    """Match the submitted value to the simulator ledger, including explicit idle commands."""
    for slot, device in check.get("devices", {}).items():
        owner, action = device["owner"], device["feature"]
        key = site, owner, action
        if key not in rows:
            rows[key] = {
                "site": site,
                "owner": owner,
                "action": action,
                "first_step": step,
                "last_step": None,
                "first_policy_step": None,
                "first_nonzero_policy_step": None,
                "first_bau_step": None,
                "first_unverified_step": None,
                "policy_intervals": 0,
                "bau_fallback_intervals": 0,
                "unverified_intervals": 0,
            }
        row = rows[key]
        if row["last_step"] is not None and row["last_step"] >= step:
            raise ValueError(f"Repeated or out-of-order command for {key} at {step}")
        row["last_step"] = step
        entry = entries.get((owner, action)) or {}
        try:
            value = float(entry.get("requested_value"))
        except (ValueError, TypeError, OverflowError):
            value = math.nan
        source = device.get("command_source")
        valid = (
            math.isfinite(value)
            and math.isfinite(check["controller_output"][slot])
            and math.isclose(value, check["requested"][slot], rel_tol=2e-7, abs_tol=1e-8)
        )
        if not valid or source not in ("policy", "bau"):
            row["unverified_intervals"] += 1
            if row["first_unverified_step"] is None:
                row["first_unverified_step"] = step
        elif source == "bau":
            row["bau_fallback_intervals"] += 1
            if row["first_bau_step"] is None:
                row["first_bau_step"] = step
        else:
            row["policy_intervals"] += 1
            if row["first_policy_step"] is None:
                row["first_policy_step"] = step
            if value != 0 and row["first_nonzero_policy_step"] is None:
                row["first_nonzero_policy_step"] = step
