"""One site's executable inventory and its decision-time SoftCPS meter frame."""

from copy import deepcopy

import numpy as np

from algorithms.export.portable import decode, encode, read_json
from algorithms.runtime.atomic import atomic_json

LOCAL = {"ThesisLocalRBC", "LocalMPC"}
VISITS = ("charger_to_ev_connected", "charger_to_ev_incoming")


def public_feature(name):
    """Public clocks, weather, tariffs and explicitly issued demand-response requests."""
    return name in {
        "hour",
        "minutes",
        "seconds",
        "day",
        "day_type",
        "month",
        "year",
        "daylight_savings_status",
        "is_weekend",
        "topology_version",
        "dr_active",
        "dr_direction",
        "dr_issuer_code",
        "dr_target_power_kw",
        "dr_time_remaining_hours",
        "dr_activation_price_eur_per_kwh",
        "dr_shortfall_penalty_eur_per_kwh",
    } or name.startswith(
        (
            "hour_",
            "day_type_",
            "month_",
            "seconds_of_day_",
            "electricity_pricing",
            "forecast_price_",
            "outdoor_",
            "diffuse_solar_irradiance",
            "direct_solar_irradiance",
            "carbon_intensity",
        )
    )


def local_column(kind, name):
    return public_feature(name) if kind == "district" else "community" not in name.casefold()


def local_observation(name):
    if name.startswith("district__"):
        return public_feature(name.removeprefix("district__"))
    return local_column("building", name)


def select(values, key):
    return {key: values[key]} if key in values else {}


def site_rows(kind, ids, site):
    if kind == "district":
        return list(range(len(ids)))
    if kind == "ev":
        return []  # Visiting vehicles are identified on the current charger edges.
    if kind == "building":
        return [ids.index(site)]
    return [i for i, value in enumerate(ids) if value.startswith(site + "/")]


def project_policy(package, data, site, index, reference):
    """Publish only this installation. Roaming vehicles are bound by ID on each decision."""
    attach = decode(data["attachment"])
    original_specs = attach["metadata"]["entity_specs"]
    specs = deepcopy(original_specs)
    if "published_service_contracts" in specs:
        specs["published_service_contracts"] = select(specs["published_service_contracts"], site)
    for section in ("tables", "actions"):
        for kind, table in specs.get(section, {}).items():
            ids = table["ids"]
            table["ids"] = [ids[i] for i in site_rows(kind, ids, site)]
    if "topology" in specs:
        specs["topology"]["active_ids"] = {
            k: v["ids"] for k, v in specs["tables"].items() if k != "district"
        }
        specs["topology"]["member_lifecycle"] = select(
            specs["topology"].get("member_lifecycle", {}), site
        )
    meta = attach["metadata"]
    metadata = {
        k: meta[k] for k in ("interface", "seconds_per_time_step", "topology_mode") if k in meta
    }
    metadata.update(building_names=[site], entity_specs=specs)
    names = attach["observation_names"][index]
    raw_indices = [i for i, name in enumerate(names) if local_observation(name)]
    raw = [names[i] for i in raw_indices]
    local_attach = {
        "metadata": metadata,
        "observation_names": [raw],
        "observation_space": [
            {
                key: np.asarray(values)[raw_indices] if len(values) else []
                for key, values in attach["observation_space"][index].items()
            }
        ],
        "action_names": [attach["action_names"][index]],
        "action_space": [attach["action_space"][index]],
    }
    inventories = decode(data["inventories"])
    for inventory in inventories.values():
        values = inventory["data"]
        if values is not None:
            inventory["data"] = {
                "building_order": [site],
                **{
                    k: select(values[k], site)
                    for k in ("storage_info", "electrical_service_info", "charger_info")
                },
            }
    if data["algorithm"] == "LocalMPC":
        equipment = read_json(package / "equipment.json")
        equipment["buildings"] = select(equipment["buildings"], site)
        # Vehicle nameplates are usable only after a locally observed connection.
        if "robustness" in equipment:
            robustness = equipment["robustness"] or {}
            equipment["robustness"] = {
                k: robustness[k]
                for k in ("enabled", "agent_observation_contract", "missing_replacement_value")
                if k in robustness
            }
        atomic_json(package / "equipment.json", equipment)
    else:
        bindings = read_json(package / "bindings.json")
        if "agents" in bindings:
            bindings["agents"] = select(bindings["agents"], site)
        atomic_json(package / "bindings.json", bindings)
    if "context_history" in data:
        history = data["context_history"]
        history["sites"] = select(history["sites"], site)
        compiler = decode(history["compiler"])
        ev_ids = project_frame(reference, original_specs, site)["payload"]["meta"]["local_ev_ids"]
        local_health = {}
        for subject, value in compiler["health"].items():
            _, kind, target, feature = subject.split(":", 3)
            row = {"target_type": kind, "target_id": target, "target_feature": feature}
            if scoped_status({"health": [row]}, site, ev_ids)["health"]:
                local_health[subject] = value
        history["compiler"] = encode(
            {
                "health": local_health,
                "mismatch_counts": {
                    k: v for k, v in compiler["mismatch_counts"].items() if k[0] == site
                },
                "unconfirmed_outputs": {
                    k: v
                    for k, v in compiler["unconfirmed_outputs"].items()
                    if k.startswith(site + ":")
                },
                "observed_bindings": {
                    row for row in compiler.get("observed_bindings", ()) if row[0] == site
                },
                "charger_commitments": {
                    k: v
                    for k, v in compiler.get("charger_commitments", {}).items()
                    if k.startswith(site + ":")
                },
                "programme_commitments": {
                    k: v
                    for k, v in compiler.get("programme_commitments", {}).items()
                    if k[0].startswith(site + ":")
                },
            }
        )
    data.update(attachment=encode(local_attach), inventories=encode(inventories))
    atomic_json(package / "entity-policy.json", data)
    return local_attach, original_specs, raw_indices


def input_tables(specs):
    return {
        kind: {
            "ids": table["ids"],
            "features": [name for name in table["features"] if local_column(kind, name)],
        }
        for kind, table in specs["tables"].items()
    }


def scoped_status(status, site, ev_ids):
    def belongs(row):
        if row.get("target_type") in {"district", "community", "grid", "*"} and not row.get(
            "building_id"
        ):
            feature = row.get("target_feature")
            return not feature or feature == "*" or public_feature(feature)
        return any(
            key == site or key in ev_ids or (isinstance(key, str) and key.startswith(site + "/"))
            for key in (row.get("building_id"), row.get("target_id"), row.get("source_id"))
        )

    return {
        k: [r for r in v if belongs(r)] if isinstance(v, (tuple, list)) else v
        for k, v in status.items()
    }


def local_forecast_disturbances(context, site):
    district = context.get("district_id", "district_0")
    district_targets = {district, "district", "District", "district_0", "*"}
    events = [
        event
        for event in context.get("events", ())
        if (event["target_type"] == "building" and event["target_id"] in {site, "*"})
        or (
            event["target_type"] == "district"
            and event["target_id"] in district_targets
            and (event["target_feature"] in ("", "*") or public_feature(event["target_feature"]))
        )
    ]
    baselines = context.get("native_baselines", {})
    district_key = f"district:{district}"
    local_baselines = select(baselines, f"building:{site}")
    if district_key in baselines:
        local_baselines[district_key] = {
            k: v for k, v in baselines[district_key].items() if public_feature(k)
        }
    return {**context, "native_baselines": local_baselines, "events": events}


def project_frame(frame, specs, site):
    """Translate a captured source interval to the exact input supplied by the site gateway."""
    payload = frame["payload"]
    tables = specs["tables"]
    rows = {kind: site_rows(kind, table["ids"], site) for kind, table in tables.items()}
    edges = payload.get("edges", {})
    visitors = set()
    for relation in VISITS:
        for (c, e), active in zip(
            edges.get(relation, []), edges.get(relation + "_mask", []), strict=True
        ):
            if active > 0.5 and c in rows.get("charger", ()):
                if not 0 <= e < len(tables["ev"]["ids"]):
                    raise ValueError("Invalid vehicle on a site charger")
                visitors.add(int(e))
    if "ev" in rows:
        rows["ev"] = sorted(visitors)
    indices = {k: {row: i for i, row in enumerate(v)} for k, v in rows.items()}
    local_edges = {}
    for relation, pairs in edges.items():
        if relation.endswith("_mask"):
            continue
        left, right = ("charger", "ev") if relation in VISITS else relation.split("_to_")
        kept = []
        mask = edges.get(relation + "_mask")
        for i, (a, b) in enumerate(pairs):
            if mask is not None and mask[i] <= 0.5:
                continue
            if a in indices[left] and b in indices[right]:
                kept.append([indices[left][a], indices[right][b]])
        local_edges[relation] = kept
        if mask is not None:
            local_edges[relation + "_mask"] = [1] * len(kept)
    ev_ids = [tables["ev"]["ids"][i] for i in rows.get("ev", ())]
    meta = payload["meta"]
    local_meta = {
        k: meta[k]
        for k in (
            "time_step",
            "endogenous_time_step",
            "temporal_semantics",
            "seconds_per_time_step",
            "spec_version",
            "topology_version",
        )
        if k in meta
    }
    if "runtime_status" in meta:
        local_meta["runtime_status"] = scoped_status(meta["runtime_status"], site, ev_ids)
    if "algorithms_forecast_disturbances" in meta:
        local_meta["algorithms_forecast_disturbances"] = local_forecast_disturbances(
            meta["algorithms_forecast_disturbances"], site
        )
    if site in meta.get("algorithms_day_ahead_tariff", {}):
        local_meta["algorithms_day_ahead_tariff"] = {site: meta["algorithms_day_ahead_tariff"][site]}
    if "forecast_config" in meta:
        local_meta["forecast_config"] = {
            k: v
            for k, v in meta["forecast_config"].items()
            if k in {"price_source", "load_pv_method"}
        }
    if "algorithms_connected_ev_sessions" in meta:
        chargers = {tables["charger"]["ids"][i] for i in rows.get("charger", ())}
        local_meta["algorithms_connected_ev_sessions"] = {
            key: value
            for key, value in meta["algorithms_connected_ev_sessions"].items()
            if key in chargers
        }
    if "entity_action_execution" in meta:
        execution = meta["entity_action_execution"]
        local_meta["entity_action_execution"] = {
            **execution,
            "entries": [r for r in execution.get("entries", ()) if r.get("agent_id") == site],
        }
    local_meta["ti_marl_forecasts"] = select(meta.get("ti_marl_forecasts", {}), site)
    local_meta["local_ev_ids"] = ev_ids
    local_tables = {}
    for k, table in tables.items():
        cols = [i for i, name in enumerate(table["features"]) if local_column(k, name)]
        matrix = np.asarray(payload["tables"][k]).reshape(len(table["ids"]), len(table["features"]))
        local_tables[k] = matrix[np.ix_(rows[k], cols)]
    result = {
        "payload": {"tables": local_tables, "edges": local_edges, "meta": local_meta},
        "episode_start_time_step": frame["episode_start_time_step"],
    }
    if "forecasts" in payload:
        # Keep precisely the building row owned by this site, masks included.
        desc = meta["forecast_observations"]
        local_meta["forecast_observations"] = dict(desc)
        series = payload["forecasts"]
        selected = {}
        valid = {}
        for key in desc["signals"]:
            selected[key] = np.asarray(series[key])[rows["building"]]
            valid[key] = np.asarray(series["valid"][key])[rows["building"]]
        if "price_per_kwh" in selected:
            selected["published_price"] = np.asarray(series["published_price"])[rows["building"]]
        result["payload"]["forecasts"] = {**selected, "valid": valid}
    for k in ("issued", "appliance_tables"):
        if k in frame:
            result[k] = select(frame[k], site)
    return result


def bind_frame(policy, frame):
    """Bind the visiting EVs; unavailable community channels never enter the gateway contract."""
    (site,) = policy.names
    payload, unit = frame["payload"], policy.unit
    meta = payload["meta"]
    specs = unit._attachment["metadata"]["entity_specs"]
    tables = specs["tables"]
    ids = meta["local_ev_ids"]
    if (
        not isinstance(ids, list)
        or not all(isinstance(v, str) and v for v in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Invalid local vehicle identities")
    for group in (
        meta.get("ti_marl_forecasts", {}),
        meta.get("algorithms_day_ahead_tariff", {}),
        frame.get("issued", {}),
        frame.get("appliance_tables", {}),
    ):
        if set(group) - {site}:
            raise ValueError("A local decision accepts only this site's forecasts and programmes")
    status = meta.get("runtime_status", {})
    if scoped_status(status, site, ids) != status:
        raise ValueError("Foreign status in a local decision")
    disturbances = meta.get("algorithms_forecast_disturbances")
    if disturbances is not None and local_forecast_disturbances(disturbances, site) != disturbances:
        raise ValueError("Foreign forecast disturbance in a local decision")
    if set(meta.get("algorithms_connected_ev_sessions", {})) - set(
        tables.get("charger", {}).get("ids", ())
    ):
        raise ValueError("Foreign charger session in a local decision")
    if set(payload["tables"]) != set(tables):
        raise ValueError("Entity tables differ from the site inventory")
    if any(
        (row.get("agent_id") or row.get("owner_module_id")) != site
        for row in meta.get("entity_action_execution", {}).get("entries", ())
    ):
        raise ValueError("Foreign execution feedback in a local decision")
    visitors = set()
    edges = payload["edges"]
    chargers = len(tables.get("charger", {}).get("ids", ()))
    for relation in VISITS:
        for (c, e), active in zip(
            edges.get(relation, ()), edges.get(relation + "_mask", ()), strict=True
        ):
            if active > 0.5:
                if not 0 <= c < chargers or not 0 <= e < len(ids):
                    raise ValueError("Vehicle edge outside the site inventory")
                visitors.add(e)
    if visitors != set(range(len(ids))):
        raise ValueError("Only vehicles observed at this site's chargers may supply EV meters")
    values = {}
    for kind, table in tables.items():
        cols = [i for i, name in enumerate(table["features"]) if local_column(kind, name)]
        matrix = np.asarray(payload["tables"][kind], dtype=float)
        shape = (len(ids) if kind == "ev" else len(table["ids"])), len(cols)
        if matrix.size == 0 and not shape[0]:
            matrix = matrix.reshape(shape)
        if matrix.shape != shape:
            raise ValueError(f"{kind} meter layout differs from the local inventory")
        full = np.full((shape[0], len(table["features"])), np.nan)
        full[:, cols] = matrix
        values[kind] = full
    if "ev" in tables and ids != tables["ev"]["ids"]:
        tables["ev"] = {**tables["ev"], "ids": list(ids)}
        if unit.agent_name == "LocalMPC":
            unit.indices["ev"] = (
                {key: i for i, key in enumerate(ids)},
                {key: i for i, key in enumerate(tables["ev"]["features"])},
            )
        else:
            unit.compiler.attach_entity_specs(
                specs, seconds_per_time_step=unit.forecasts.step_seconds
            )
    return {**frame, "payload": {**payload, "tables": values}}
