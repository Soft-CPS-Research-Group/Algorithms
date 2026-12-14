"""Versioned final-evaluation scorecard, separate from simulator diagnostic CSVs."""

import csv
import json
import math
from importlib.metadata import PackageNotFoundError, version

from algorithms.runtime.atomic import atomic_json
from utils.training_provenance import file_digest

UNITS = {
    "kwh": "kWh",
    "kw": "kW",
    "eur": "EUR",
    "ratio": "1",
    "percent": "%",
    "hours": "h",
    "count": "count",
    "c": "degC",
    "kg": "kg",
    "kgco2": "kgCO2",
}


def baseline_reference(enabled):
    """Name the native diagnostic, independently of the primary job comparator."""
    if not enabled:
        return None
    try:
        simulator_version = version("softcpsrecsimulator")
    except PackageNotFoundError:
        simulator_version = None
    from citylearn.agents.baseline import BusinessAsUsualAgent

    definition = getattr(BusinessAsUsualAgent, "DEFINITION_VERSION", "deadline-spread-v1")
    immediate = definition == "immediate-full-charge-v1"
    return {
        "implementation": "citylearn.agents.baseline.BusinessAsUsualAgent",
        "package": "softcpsrecsimulator",
        "version": simulator_version,
        "definition": definition,
        "equivalent_to_normal_policy": False,
        "equivalent_to_primary_reference": False,
        "role": "simulator_native_diagnostic",
        "description": (
            "Simulator native counterfactual requests immediate EV charging to 100%. "
            "It shares the operational BAU objective with Algorithms NormalPolicy; "
            "the implementations and configurable limits are not identical. "
            "The primary Algorithms reference is NormalTargetPolicy, using a separate matched job."
        )
        if immediate
        else (
            "Simulator native counterfactual, with deadline-spread EV charging. "
            "Algorithms NormalPolicy instead requests immediate charging. "
            "Compare separate jobs with identical inputs for a NormalPolicy baseline."
        ),
    }


def primary_comparison_reference():
    """Declare the comparison convention without claiming a baseline was run."""
    return {
        "algorithm": "NormalTargetPolicy",
        "label": "BAU",
        "definition": "immediate-user-target-self-consumption-v1",
        "requires_matched_reference_job": True,
        "reductions_computed_here": False,
        "reduction_percent_formula": "100 * (reference - candidate) / reference",
        "full_charge_variant": "NormalPolicy",
    }


def _kpi_rows(path):
    if path.suffix == ".parquet":
        import pandas as pd

        frame = pd.read_parquet(path)
        if not len(frame.columns) or frame.columns[0] != "KPI":
            raise ValueError("Unrecognised simulator KPI columns")
        yield from frame.to_dict(orient="records")
    else:
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or reader.fieldnames[0] != "KPI":
                raise ValueError("Unrecognised simulator KPI columns")
            yield from reader


def _district_import_peak(wrapper, manifest):
    """Measure community import over completed transitions, in kW."""
    completed = manifest["completed_intervals"]
    seconds = manifest["seconds_per_time_step"]
    env = wrapper.env.unwrapped
    grid_kwh = env.net_electricity_consumption
    if not 0 < completed <= len(grid_kwh) or seconds <= 0 or seconds != env.seconds_per_time_step:
        raise ValueError("The KPI manifest differs from the native community meter")
    measured = grid_kwh[:completed]
    if not all(math.isfinite(value) for value in measured):
        raise ValueError("The native community meter is incomplete")
    return max(0.0, float(max(measured))) * 3600.0 / seconds


def write_scorecard(context, wrapper):
    paths = context.paths
    export = context.config["simulator"]["export"]
    evaluated = getattr(wrapper, "evaluated_policy", None)
    candidates = sorted(
        path
        for suffix in ("csv", "parquet")
        for path in paths["simulation_data_dir"].rglob(f"exported_kpis.{suffix}")
    )
    requested = export.get("export_kpis_on_episode_end", True)
    reason = "not_requested" if not requested else "no_final_evaluation" if not evaluated else None
    week = (context.config.get("evaluation") or {}).get("comparison_week")
    if not week and requested and evaluated and len(candidates) != 1:
        raise ValueError(f"Expected exactly one final KPI export, found {len(candidates)}")
    records, sources = [], []
    scoring_window = None
    if week and reason is None:
        from algorithms.runtime.comparison_week import STEPS_PER_DAY, WEEK

        path = paths["results_dir"] / "comparison-week.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        start = week["start_time_step"]
        if (
            report["schema"] != "comparison-week-v2"
            or report["start_time_step"] != start
            or report["scored_steps"] != WEEK
            or report["continuation_steps"] != STEPS_PER_DAY
            or report["controller"] != context.config["pipeline"][0]["algorithm"]
        ):
            raise ValueError("Weekly KPI report differs from the evaluated job")
        scoring_window = {"start_step": start, "end_step_exclusive": start + WEEK}
        sources.append(
            {"path": path.relative_to(paths["job_dir"]).as_posix(), "sha256": file_digest(path)}
        )
        for field in (
            "billed_eur",
            "adjusted_eur",
            "equal_service_billed_eur",
            "equal_service_adjusted_eur",
        ):
            value = report[field]
            if value is not None and not math.isfinite(value):
                raise ValueError(f"Nonfinite comparison-week metric {field}")
            records.append(
                {
                    "name": f"district_comparison_week_{field}",
                    "entity": "District",
                    "level": "community",
                    "value": value,
                    "valid": value is not None,
                    "missing_reason": "unresolved_service" if value is None else None,
                    "unit": "EUR",
                    "unit_source": "comparison_week",
                }
            )
    elif reason is None:
        for path in candidates:
            sources.append(
                {"path": path.relative_to(paths["job_dir"]).as_posix(), "sha256": file_digest(path)}
            )
            for row in _kpi_rows(path):
                name = row.pop("KPI")
                for entity, raw in row.items():
                    scope = "community" if entity == "District" else "building"
                    if name.startswith("district_") != (scope == "community"):
                        continue
                    try:
                        value = float(raw)
                        valid = math.isfinite(value)
                        missing = None if valid else "simulator_nonfinite"
                    except (TypeError, ValueError):
                        value, valid, missing = None, False, "simulator_unavailable"
                    unit = UNITS.get(name.rsplit("_", 1)[-1])
                    records.append(
                        {
                            "name": name,
                            "entity": entity,
                            "level": scope,
                            "value": value if valid else None,
                            "valid": valid,
                            "missing_reason": missing,
                            "unit": unit,
                            "unit_source": "simulator_metric_suffix" if unit else "undeclared",
                        }
                    )
        if export.get("include_district_import_peak"):
            manifest_path = candidates[0].with_suffix(".manifest.json")
            sources.append(
                {
                    "path": manifest_path.relative_to(paths["job_dir"]).as_posix(),
                    "sha256": file_digest(manifest_path),
                }
            )
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            records.append(
                {
                    "name": "district_metered_import_peak_kw",
                    "entity": "District",
                    "level": "community",
                    "value": _district_import_peak(wrapper, manifest),
                    "valid": True,
                    "missing_reason": None,
                    "unit": "kW",
                    "unit_source": "native_community_meter",
                }
            )
    result = {
        "schema_version": "algorithms.kpis.v1",
        "eligible_for_scorecard": reason is None,
        "missing_reason": reason,
        "evaluation": evaluated,
        "sources": sources,
        "baseline_calculation_enabled": export.get("include_business_as_usual", True),
        "baseline_reference": baseline_reference(export.get("include_business_as_usual", True)),
        "primary_comparison_reference": primary_comparison_reference(),
        "metrics": records,
    }
    if scoring_window is not None:
        result["scoring_window"] = scoring_window
    atomic_json(paths["results_dir"] / "kpis.json", result)
    return result
