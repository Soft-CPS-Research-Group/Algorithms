"""Publications and native scalar transformations only. No controller or simulator."""

import json

import numpy as np
import pandas as pd
import pytest

from algorithms.runtime.atomic import file_hash
from algorithms.runtime.forecast_publication import VERSION, check_confirmation, publication_path
from algorithms.runtime.forecast_tariff_points import TariffPoints, tariff_events
from scripts.prepare_local_mpc_forecasts import prepare as prepare_mpc
from scripts.prepare_ti_marl_forecasts import prepare as publish


def scenario(root):
    schema = dict(
        seconds_per_time_step=900,
        simulation_end_time_step=199,
        start_date="2025-01-01",
        timezone="UTC",
        root_directory=".",
        buildings={"A": dict(pricing="tariff.parquet", energy_simulation="energy.parquet")},
        robustness=dict(enabled=True, events_file="events.parquet"),
        observation_bundles={"entity_forecasts_derived": True},
        derived_forecasts=dict(
            price_source="publication_aware_day_ahead_market_input", price_horizon_steps=[4, 24, 96]
        ),
    )
    path = root / "schema.json"
    path.write_text(json.dumps(schema))
    prices = pd.DataFrame(
        {
            "electricity_pricing": np.full(200, 3.0),
            **{f"electricity_pricing_predicted_{i}": np.arange(200) / 1000 + i for i in [1, 2, 3]},
        }
    )
    prices.to_parquet(root / "tariff.parquet")
    pd.DataFrame(
        {"non_shiftable_load": np.full(200, 90.0), "solar_generation": np.full(200, 20.0)}
    ).to_parquet(root / "energy.parquet")
    events = [
        dict(
            module="forecast",
            target_type=target,
            target_id="*",
            target_feature=feature,
            start_time_step=100,
            end_time_step=101,
            mode="bias",
            value=0.025,
        )
        for target, feature in [
            ("district", "forecast_price_next_1h"),
            ("district", "forecast_price_next_15m"),
            ("district", "electricity_pricing_predicted_1"),
            ("building", "electricity_pricing_predicted_1"),
        ]
    ]
    pd.DataFrame(events).to_parquet(root / "events.parquet")
    return schema, path, prices


def test_nominal_cold_start_uses_only_meters_settled_since_reset(tmp_path):
    schema, path, _ = scenario(tmp_path)
    schema.pop("robustness")
    path.write_text(json.dumps(schema))
    energy = pd.DataFrame({"non_shiftable_load": np.arange(200) / 4 + 0.25, "solar_generation": np.zeros(200)})
    energy.to_parquet(tmp_path / "energy.parquet")
    margins = tmp_path / "margins.json"
    margins.write_text(json.dumps({"A": {"calibration_end_utc": "2025-01-01T00:00:00Z", "calibration_error_kw": [2, 0]}}))
    common = tmp_path / "common.jsonl"
    publish(path, common, 0, 96, frozen_calibration=margins, settled_cold_start=True)
    rows = [json.loads(line) for line in common.read_text().splitlines()]
    assert rows[0]["non_shiftable_kw"] == rows[0]["solar_kw"] == [None] * 96
    assert rows[1]["non_shiftable_kw"] == [1.0] * 96
    assert rows[96]["non_shiftable_kw"] == [float(i) for i in range(1, 97)]

    energy.loc[96:, "non_shiftable_load"] += 1000
    energy.to_parquet(tmp_path / "energy.parquet")
    changed = tmp_path / "changed.jsonl"
    publish(path, changed, 0, 96, frozen_calibration=margins, settled_cold_start=True)
    assert changed.read_bytes() == common.read_bytes()

    candidate = tmp_path / "mpc.jsonl"
    prepare_mpc(path, common, candidate, "previous_day", settled_cold_start=True)
    for row, issued in zip(rows, candidate.read_text().splitlines(), strict=True):
        delivered = json.loads(issued)
        assert delivered.pop("mpc_candidate") == "previous_day"
        assert delivered.pop("mpc_calendar_origin_utc") == "2025-01-01T00:00:00+00:00"
        assert delivered == row


def release(
    path, schema_path, rows, method="reference", reference=None, period=(100, 101), gaps=None
):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    meta = dict(
        version=VERSION,
        publication_boundary="site_received_after_disturbances",
        publisher="fixture Predictor",
        method=method,
        coverage_steps=list(period),
        archive_sha256=file_hash(path),
        schema_sha256=file_hash(schema_path),
        events_sha256=file_hash(schema_path.parent / "events.parquet"),
    )
    if gaps is not None:
        meta["no_issue_ranges"] = gaps
    if reference is not None:
        meta["reference_archive_sha256"] = file_hash(reference)
    publication_path(path).write_text(json.dumps(meta))
    return meta


def test_native_prices_apply_at_publication_and_keep_original_issue(tmp_path):
    schema, _, prices = scenario(tmp_path)
    native = TariffPoints(schema, prices, tariff_events(schema, tmp_path))
    curve = native.development_curve(100)
    assert curve[0] == 3.0
    assert curve[1] == pytest.approx(1.097 + 0.025)
    assert curve[2] == pytest.approx(1.098)
    assert curve[4] == pytest.approx(1.100 + 0.025)
    assert native.development_curve(101)[3] == pytest.approx(1.100 + 0.025)
    assert native.development_curve(102)[1] == pytest.approx(1.099)
    assert native.development_curve(102)[2] == pytest.approx(1.100 + 0.025)


def test_native_scalar_holds_issue_value_file_order_and_scope(tmp_path):
    schema, _, prices = scenario(tmp_path)
    rows = tariff_events(schema, tmp_path)
    event = next(e for e in rows if e["target_feature"] == "forecast_price_next_1h")
    rows += [{**event, "mode": "stuck"}, {**event, "mode": "clip", "max_value": 1.1245}]
    native = TariffPoints(schema, prices, rows)
    assert native.development_curve(101)[4] == pytest.approx(1.1245)
    assert native.development_curve(102)[4] == pytest.approx(1.102)
    schema["robustness"]["modules"] = {"forecasts": {"enabled": False}}
    assert not tariff_events(schema, tmp_path)


def test_development_uses_site_received_meters_and_rejects_clean_development_tariff(tmp_path):
    schema, path, _ = scenario(tmp_path)
    output = tmp_path / "reference"
    with pytest.raises(ValueError, match="Disturbed scenario"):
        publish(path, output, 100, 100)
    with pytest.raises(ValueError, match="Disturbed MPC"):
        prepare_mpc(path, output, tmp_path / "mpc", "previous_day")
    meters = tmp_path / "observed.parquet"
    frame = pd.DataFrame(
        dict(
            site=["A"] * 200,
            step=np.arange(200),
            non_shiftable_kw=np.ones(200),
            solar_kw=np.zeros(200),
        )
    )
    frame.loc[4, "non_shiftable_kw"] = np.nan
    frame.loc[5, "non_shiftable_kw"] = 2.5
    frame.to_parquet(meters)
    frozen = tmp_path / "margins"
    frozen.write_text(
        json.dumps(
            {"A": {"calibration_error_kw": [1, 2], "calibration_end_utc": "2024-12-31T23:45:00Z"}}
        )
    )
    publish(path, output, 100, 100, development_meters=meters, frozen_calibration=frozen)
    row = json.loads(output.read_text())
    assert row["non_shiftable_kw"][:3] == [None, 2.5, 1.0]
    # The current meter is observed. No publication times were supplied for future prices.
    assert row["published_price"] == [True] + [False] * 95
    assert set(row) == {
        "site",
        "issued_at_seconds",
        "valid_from_seconds",
        "received_at_seconds",
        "interval_seconds",
        "calibration_error_kw",
        "calibration_end_seconds",
        "non_shiftable_kw",
        "solar_kw",
        "price_eur_per_kwh",
        "published_price",
    }
    assert not publication_path(output).exists()
    dest = tmp_path / "mpc"
    prepare_mpc(path, output, dest, "previous_day", development_meters=meters)
    assert json.loads(dest.read_text())["non_shiftable_kw"] == row["non_shiftable_kw"]
    row["price_eur_per_kwh"][4] -= 0.025
    output.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="same native tariff"):
        prepare_mpc(path, output, tmp_path / "rejected", "previous_day", development_meters=meters)


def test_published_import_stale_receipt_explicit_gaps_and_common_candidate(tmp_path):
    schema, path, prices = scenario(tmp_path)
    native = TariffPoints(schema, prices, tariff_events(schema, tmp_path))
    provider = tmp_path / "supplier"
    base = dict(
        site="A",
        issued_at_seconds=90000,
        received_at_seconds=90735,
        valid_from_seconds=90000,
        interval_seconds=900,
        price_eur_per_kwh=native.development_curve(100),
        non_shiftable_kw=[None] * 96,
        solar_kw=[0] * 96,
        calibration_error_kw=[0.2, 0.3],
        calibration_end_seconds=-900,
    )
    release(provider, path, [base], gaps={"A": [[101, 101]]})
    output = tmp_path / "published"
    publish(path, output, 100, 101, published_release=provider)
    assert output.read_bytes() == provider.read_bytes()
    candidate = tmp_path / "supplier-mpc"
    mpcrow = {**base, "mpc_candidate": "previous_day", "non_shiftable_kw": [1] * 96}
    release(
        candidate,
        path,
        [mpcrow],
        method="previous_day",
        reference=provider,
        gaps={"A": [[101, 101]]},
    )
    candidate_output = tmp_path / "mpc"
    prepare_mpc(path, output, candidate_output, "previous_day", published_release=candidate)
    assert candidate_output.read_bytes() == candidate.read_bytes()
    config = dict(
        experiment_protocol=dict(phase="confirmation"),
        simulator=dict(dataset_path=str(path)),
        tracking=dict(action_audit=dict(issued_forecasts_path=str(output))),
        pipeline=[
            dict(
                algorithm="LocalMPC",
                hyperparameters=dict(
                    forecast_candidate="previous_day", issued_forecasts_path=str(candidate_output)
                ),
            )
        ],
    )
    digests = {p: dict(sha256=file_hash(p)) for p in (output, candidate_output)}
    records = []
    check_confirmation(config, schema, tmp_path, records, digests, 100, 102)
    assert len(records) == 2
    publication_path(candidate_output).unlink()
    with pytest.raises(ValueError, match="manifest"):
        check_confirmation(config, schema, tmp_path, [], digests, 100, 102)
    config["experiment_protocol"]["phase"] = "development"
    check_confirmation(config, schema, tmp_path, [], digests, 100, 102)
    altered = {**mpcrow, "calibration_error_kw": [0.2, 0.4]}
    release(
        candidate,
        path,
        [altered],
        method="previous_day",
        reference=provider,
        gaps={"A": [[101, 101]]},
    )
    with pytest.raises(ValueError, match="differ"):
        prepare_mpc(
            path, output, tmp_path / "different", "previous_day", published_release=candidate
        )
    for change, message in [
        ({"event_id": "private"}, "public Predictor"),
        ({"calibration_end_seconds": 900}, "frozen"),
        ({"price_eur_per_kwh": [1.1] * 96}, "perturbed native"),
    ]:
        release(provider, path, [{**base, **change}], gaps={"A": [[101, 101]]})
        with pytest.raises(ValueError, match=message):
            publish(path, tmp_path / "bad", 100, 101, published_release=provider)
    release(provider, path, [base])
    with pytest.raises(ValueError, match="undeclared"):
        publish(path, tmp_path / "bad", 100, 101, published_release=provider)
    provider.write_text("[]")
    with pytest.raises(ValueError, match="archive mismatch"):
        publish(path, tmp_path / "bad", 100, 101, published_release=provider)


def test_seeded_noise_uses_real_district_key_and_missing_point_is_null(tmp_path):
    import hashlib

    schema, _, prices = scenario(tmp_path)
    schema["robustness"]["random_seed"] = 17
    rows = tariff_events(schema, tmp_path)
    base = next(e for e in rows if e["target_feature"] == "forecast_price_next_1h")
    rows = [
        {**base, "event_id": "forecast-noise", "mode": "noise", "std": 0.06},
        {**base, "target_feature": "forecast_price_next_15m", "mode": "missing"},
    ]
    native = TariffPoints(schema, prices, rows)
    seed = int.from_bytes(
        hashlib.sha256(
            b"17:forecast-noise:100:district:district_0:forecast_price_next_1h"
        ).digest()[:4],
        "little",
    )
    assert native.development_curve(100)[1] is None
    assert native.development_curve(100)[4] == pytest.approx(
        1.1 + np.random.RandomState(seed).normal(0, 0.06)
    )


def test_confirmation_outlook_uses_only_archived_deliveries_for_policy_and_audit(tmp_path):
    from types import SimpleNamespace

    from algorithms.comparators.interface import ComparatorView
    from algorithms.runtime.forecast_publication import confirmed_reference_path
    from algorithms.ti_marl.contracts.models import InterfaceSnapshot
    from algorithms.ti_marl.runtime.forecasts import MISSING

    common = tmp_path / "issued.jsonl"
    row = dict(
        site="A",
        issued_at_seconds=0,
        received_at_seconds=0,
        valid_from_seconds=0,
        interval_seconds=900,
        non_shiftable_kw=[2] * 96,
        price_eur_per_kwh=[0.1] * 96,
        solar_kw=[0] * 96,
    )
    common.write_text(json.dumps(row) + "\n")
    config = dict(
        pipeline=[
            dict(algorithm="ThesisMAPPO", hyperparameters=dict(issued_forecasts_path=str(common)))
        ],
        tracking=dict(action_audit={}),
    )
    metadata = dict(
        interface="entity", building_names=["A", "B"], entity_specs={}, seconds_per_time_step=900
    )
    stage = ComparatorView.__new__(ComparatorView)
    audit = ComparatorView.__new__(ComparatorView)
    for view, path in ((stage, common), (audit, None)):
        view.settings = SimpleNamespace(issued_forecasts_path=path)
        view.archive = view.forecasts = None
        view.reservation_error = None
        view.metered_export_reserve = False
        view.compiler = SimpleNamespace(
            attach_entity_specs=lambda *args, **kwargs: None, interface_registry=None
        )
        view.codec = SimpleNamespace(attach=lambda **kwargs: None)
    base = InterfaceSnapshot(
        contract_version="fixture",
        compiler_version="fixture",
        topology_version=0,
        time_step=1,
        agent_ids=("A", "B"),
        modules=(),
        entities=(),
        fault_evidence=(),
        health=(),
        observation_parts=(),
        action_groups=(),
        dependencies=(),
        constraints=(),
        shared_resources=(),
    )
    payload = {
        "meta": {
            "ti_marl_forecasts": {
                "A": {**row, "non_shiftable_kw": [77] * 96},
                "B": {**row, "site": "B", "issued_at_seconds": 900, "received_at_seconds": 900},
            }
        }
    }
    for view in (stage, audit):
        view.attach_environment(
            metadata={**metadata, "confirmation_forecasts_path": confirmed_reference_path(config)},
            action_names=[],
            action_space=[],
        )
        a, b = view._prepare_outlook(base, payload, {}).outlooks
        assert a.values[1][0] == 2 and a.received_at_seconds == 0
        assert b.issued_at_seconds is None and set(b.quality[1]) == {MISSING}
    for view, meta in [
        (stage, metadata),
        (audit, {**metadata, "confirmation_forecasts_path": None}),
    ]:
        view.attach_environment(metadata=meta, action_names=[], action_space=[])
        a, b = view._prepare_outlook(base, payload, {}).outlooks
        assert a.values[1][0] == 77 and b.received_at_seconds == 900


def test_csv_input_validation_without_offline_extras(tmp_path):
    import subprocess
    import sys
    from textwrap import dedent

    script = dedent("""
        import importlib.abc
        import json
        import sys
        from pathlib import Path

        class BlockOffline(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path=None, target=None):
                if name.split(".")[0] in {"pyarrow","scipy"} or name in {
                    "algorithms.comparators.mpc_data","algorithms.runtime.forecast_tariff_points"
                }:
                    raise ModuleNotFoundError(name, name=name)
        sys.meta_path.insert(0,BlockOffline())
        from algorithms.runtime.inputs import validate_inputs
        root=Path(sys.argv[1])
        table=root/"meter.csv"
        table.write_text("non_shiftable_load\\n1\\n2\\n")
        schema={"root_directory":str(root),"simulation_end_time_step":1,"seconds_per_time_step":900,
                "buildings":{"A":{"energy_simulation":table.name}}}
        schema_path=root/"schema.json"
        schema_path.write_text(json.dumps(schema))
        feed=root/"forecasts.jsonl"
        feed.write_text("{}\\n")
        config={"simulator":{"dataset_path":str(schema_path)},
                "pipeline":[{"algorithm":"ThesisMAPPO","hyperparameters":{"issued_forecasts_path":str(feed)}}]}
        assert validate_inputs(config,schema)["files"]
        assert "algorithms.runtime.forecast_publication" not in sys.modules
        config["experiment_protocol"]={"phase":"confirmation"}
        assert validate_inputs(config,schema)["files"]
        assert "algorithms.runtime.forecast_tariff_points" not in sys.modules
        """)
    subprocess.run([sys.executable, "-c", script, str(tmp_path)], check=True)
