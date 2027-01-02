"""Verify canonical bytes before comparing the cached V5 snapshot digest."""

from dataclasses import dataclass, fields, replace
from unittest.mock import patch

import numpy as np
import pytest

from algorithms.ti_marl.contracts import enums, models
from algorithms.ti_marl.experiments import snapshot_json
from algorithms.ti_marl.runtime.forecasts import ForecastInputs
from tests.test_ti_marl_policy_runtime import compile_snapshot


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    _, frame = compile_snapshot(tmp_path_factory.mktemp("snapshot"), time_step=2)
    return frame


def _check_standard(frame):
    reference = models.canonical_json(frame)
    digest = models.content_hash(frame)
    assert "snapshot_hash" not in vars(frame)
    before = {k: id(v) for k, v in vars(frame).items()}
    with patch.object(models, "asdict", side_effect=AssertionError("unexpected full traversal")):
        assert snapshot_json._snapshot_json(frame).encode("utf-8") == reference.encode("utf-8")
        snapshot_json.prepare_snapshot(frame)
        assert frame.snapshot_hash == digest
    after = {k: id(v) for k, v in vars(frame).items()}
    assert after == {**before, "snapshot_hash": id(frame.snapshot_hash)}
    with patch.object(snapshot_json, "_snapshot_json", side_effect=AssertionError("repeated hash")):
        snapshot_json.prepare_snapshot(frame)
    assert frame.snapshot_hash == digest
    assert snapshot_json._snapshot_json(frame) == reference


def test_snapshot_json_includes_contract_and_operating_fields(base):
    frame = replace(base)
    site = frame.agent_ids[0]
    frame.groups_for(site)
    frame.metadata_for(site)
    frame.parts_for(site)
    _check_standard(frame)
    operating = ForecastInputs(900).snapshot(frame, {}, 0)
    curve = replace(
        operating.outlooks[0],
        residual_kw=(None, -0.0),
        delivery_timings=((0.0, 900.0, 3600.0),),
        delivery_source_ids=((1, 0), (0, 1), (0, 0)),
        native_net_upper_kw=(1.25, None),
        calibration_error_kw=(0.125, -0.25),
    )
    operating = replace(
        operating,
        outlooks=(curve, *operating.outlooks[1:]),
        measured_peak_kw=-0.0,
        incentives_by_site={site: (-0.0, 0.125) * 48},
        reservation_envelopes={site + ":L1": (0.25,) * 96},
        decision_background_kw={site: {"total": 0.75, "L1": -0.25}},
    )
    _check_standard(operating)
    changed = replace(operating, measured_peak_kw=0.0)
    _check_standard(changed)
    assert operating.snapshot_hash != changed.snapshot_hash


def test_snapshot_json_preserves_mapping_collisions_arrays_and_enums(base):
    details = {
        "ações 🚗": [None, False, (True, -0.0, enums.HealthState.STALE)],
        1: "first",
        "1": "last",
        "other": {"1": "first", 1: "last"},
        None: np.uint64(2**63 + 13),
        enums.QualityState.UNKNOWN: np.float32(0.1),
        "matrix": np.asarray([[1, 2], [-3, 0]], dtype=np.int16).T,
        "numbers": np.array([0.0, -0.0, 0.123], dtype=np.float32)[::-1],
        "names": np.array(["a", "ñ"]),
        "empty": np.zeros((2, 0)),
        "scalar": np.array(True),
    }
    frame = replace(
        base,
        execution_feedback=(details,),
        topology_events=({"tipo": "ligação", "estado": enums.ConnectionState.CONNECTED},),
        closure_log=({"mode": None, "actions": []},),
        electrical_declarations={"A": {"low": None, "high": np.float64(3.125)}},
    )
    _check_standard(frame)


@dataclass(frozen=True)
class _Extension:
    labels: set


class _CustomCopy:
    def __deepcopy__(self, memo):
        return "copied"

    def tolist(self):
        return "original"


@pytest.mark.parametrize("extra", [_CustomCopy(), _Extension({"b", "a"}), np.array([None], object)])
def test_snapshot_json_honours_original_semantics_for_extensions(base, extra):
    frame = replace(base, closure_log=({"extra": extra},))
    digest = models.content_hash(frame)
    with patch.object(models, "canonical_json", wraps=models.canonical_json) as fallback:
        snapshot_json.prepare_snapshot(frame)
        fallback.assert_called_once_with(frame)
    assert frame.snapshot_hash == digest


@pytest.mark.parametrize("invalid", [float("inf"), np.array([float("nan")]), object()])
def test_snapshot_json_preserves_errors_and_does_not_cache_failures(base, invalid):
    frame = replace(base, execution_feedback=({"invalid": invalid},))
    with pytest.raises((TypeError, ValueError)) as expected:
        models.content_hash(frame)
    with pytest.raises(type(expected.value)) as actual:
        snapshot_json.prepare_snapshot(frame)
    assert str(actual.value) == str(expected.value)
    assert "snapshot_hash" not in vars(frame)


def test_snapshot_json_leaves_derived_snapshots_to_the_original_property(base):
    class CustomSnapshot(models.InterfaceSnapshot):
        pass

    frame = CustomSnapshot(**{f.name: getattr(base, f.name) for f in fields(base)})
    snapshot_json.prepare_snapshot(frame)
    assert "snapshot_hash" not in vars(frame)
    assert frame.snapshot_hash == models.content_hash(frame)
