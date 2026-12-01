"""Exercise the source-only commands without contacting the cluster or running user code."""

import hashlib
import io
import json
import os
import subprocess
import threading
import zipfile
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import unquote

import pytest

from scripts import manage_remote_experiment as manager
from scripts import training_source_bundle as bundle


@pytest.fixture
def checkout(tmp_path):
    root = tmp_path / "checkout"
    root.mkdir()

    def write(path, data):
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)

    for path in (
        "run_experiment.py",
        "algorithms/__init__.py",
        "algorithms/remove.py",
        "utils/helper.py",
    ):
        write(path, b"# tracked\r\n")
    write("utils/runtime.json", b'{"x":1}')
    write(".gitignore", b"ignored.py\n")
    subprocess.run(["git", "init", "-q", root], check=True)
    subprocess.run(["git", "-C", root, "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            root,
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.org",
            "commit",
            "-qm",
            "initial",
        ],
        check=True,
    )
    write("algorithms/new.py", b"version = 'A'\r\n")
    write("algorithms/ignored.py", b"excluded")
    write("configs/private.yaml", b"excluded")
    (root / "algorithms/remove.py").unlink()
    return root


def test_snapshot_includes_working_files_and_explicit_resources(checkout, tmp_path):
    target = tmp_path / "source.zip"
    info = bundle.package(checkout, ["utils/runtime.json"], target)
    a = target.read_bytes()
    os.chmod(checkout / "algorithms/new.py", 0o700)
    os.utime(checkout / "algorithms/new.py", (1000, 1000))
    bundle.package(checkout, ["utils/runtime.json"], target)
    assert a == target.read_bytes()
    assert (
        bundle.read_package(target)[1]["sha256"] == hashlib.sha256(a).hexdigest() == info["sha256"]
    )
    assert info["changes_outside_bundle"] == ["configs/private.yaml"]
    with zipfile.ZipFile(io.BytesIO(a)) as z:
        assert z.namelist() == [
            "algorithms/__init__.py",
            "algorithms/new.py",
            "run_experiment.py",
            "utils/helper.py",
            "utils/runtime.json",
        ]
        assert z.read("algorithms/new.py") == b"version = 'A'\r\n"
        assert all(
            i.external_attr >> 16 == 0o100644 and i.date_time == bundle.ZIP_DATE
            for i in z.infolist()
        )
    target.write_bytes(a + b"external bytes")
    with pytest.raises(ValueError):
        bundle.read_package(target)


@pytest.mark.parametrize(
    "bad",
    [
        "algorithms/.private.py",
        "algorithms/NEW.py",
        "algorithms/cafe\u0301.py",
        "algorithms/a\\b.py",
    ],
)
def test_rejects_nonportable_sources(checkout, tmp_path, bad):
    (checkout / bad).write_bytes(b"x")
    with pytest.raises(ValueError):
        bundle.package(checkout, [], tmp_path / "source.zip")


def test_links_missing_requirements_and_size_limits(checkout, tmp_path, monkeypatch):
    out = tmp_path / "a.zip"
    link = checkout / "utils/linked.py"
    link.symlink_to(checkout / "configs/private.yaml")
    with pytest.raises(ValueError, match="regular file"):
        bundle.package(checkout, [], out)
    link.unlink()
    with pytest.raises(ValueError, match="Resource"):
        bundle.package(checkout, ["configs/private.yaml"], out)
    monkeypatch.setattr(bundle, "MAX_FILE", 2)
    with pytest.raises(ValueError, match="size limit"):
        bundle.package(checkout, [], out)
    (checkout / "run_experiment.py").unlink()
    with pytest.raises(ValueError, match="mandatory"):
        bundle.package(checkout, [], out)
    assert not out.exists()


@pytest.fixture
def gateway(monkeypatch):
    state = {"bundles": {}, "jobs": {}, "keys": {}, "calls": [], "verification": None}
    base = "/ai-training-api/api/training/workspaces/lab"

    class Handler(BaseHTTPRequestHandler):
        def handle_api(self):
            path = unquote(self.path.removeprefix(base))
            state["calls"].append((self.command, path))

            def send(status, body):
                self.send_response(status)
                self.end_headers()
                self.wfile.write(json.dumps(body).encode())

            if self.path == "/ai-training-api/openapi.json":
                properties = (
                    {} if state.get("old_bridge") else {"source_bundle_id": {"type": "string"}}
                )
                return send(
                    200,
                    {
                        "paths": {
                            "/api/training/workspaces/{wid}/source-bundles": {"post": {}},
                            "/api/training/workspaces/{wid}/bridge/run-simulation": {
                                "post": {
                                    "requestBody": {
                                        "content": {
                                            "application/json": {
                                                "schema": {"$ref": "#/components/schemas/Launch"}
                                            }
                                        }
                                    }
                                }
                            },
                        },
                        "components": {"schemas": {"Launch": {"properties": properties}}},
                    },
                )
            if (
                not self.path.startswith(base + "/")
                or self.headers.get("Cookie") != "energaize_session=fixture"
            ):
                return send(401, {})
            raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            if path == "/source-bundles":
                if state.get("unsupported"):
                    return send(404, {})
                msg = BytesParser(policy=policy.default).parsebytes(
                    ("Content-Type: " + self.headers["Content-Type"] + "\r\n\r\n").encode() + raw
                )
                fields = {
                    part.get_param("name", header="Content-Disposition"): part.get_payload(
                        decode=True
                    )
                    for part in msg.iter_parts()
                }
                digest = hashlib.sha256(fields["file"]).hexdigest()
                assert (
                    digest.encode() == fields["sha256"]
                    and fields["format"] == b"algorithms-source-v1"
                )
                identifier = "sha256:" + digest
                with zipfile.ZipFile(io.BytesIO(fields["file"])) as archive:
                    record = bundle.identity(fields["file"], len(archive.namelist()))
                    marker = (
                        archive.read("algorithms/new.py").decode()
                        if "algorithms/new.py" in archive.namelist()
                        else "removed"
                    )
                status = 200 if identifier in state["bundles"] else 201
                state["bundles"][identifier] = record, marker
                return send(status, record)
            if path.startswith("/source-bundles/"):
                rec = state["bundles"].get(path.rsplit("/", 1)[1])
                return send(200, rec[0]) if rec else send(404, {})
            if path.endswith("/provenance"):
                job_id = path.split("/")[2]
                job = state["jobs"][job_id]
                return send(
                    200,
                    {
                        "job_id": state.get("returned_job", job_id),
                        "input": job["input"],
                        "execution": state["verification"],
                    },
                )
            req = json.loads(raw)
            k = req["idempotency_key"]
            if k in state["keys"]:
                old, result = state["keys"][k]
                return send(200, result) if old == (path, req) else send(409, {})
            job_id = f"job-{len(state['jobs']) + 1}"
            if path == "/bridge/run-simulation":
                source = req["source_bundle_id"]
                assert req["target_host"] == "union-inesctec"
                assert "submitted_by" not in req
                frozen = {
                    "workspace_id": "lab",
                    "source_bundle_id": source,
                    "source_sha256": source[7:],
                    "image_ref": "repo@sha256:" + "3" * 64,
                    "replay_of": None,
                }
                result = {"job_id": job_id}
            elif path.endswith("/replay"):
                parent = path.split("/")[2]
                frozen = {**state["jobs"][parent]["input"], "replay_of": parent}
                result = {"job_id": job_id, "replay_of": parent}
            else:
                return send(404, {})
            state["jobs"][job_id] = {
                "input": frozen,
                "marker": state["bundles"][frozen["source_bundle_id"]][1],
            }
            state["keys"][k] = (path, req), result
            return send(200, result)

        do_POST = do_GET = handle_api

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        monkeypatch.setenv("ENERGAIZE_SESSION", "fixture")
        monkeypatch.setenv("ENERGAIZE_URL", f"http://127.0.0.1:{server.server_port}")
        try:
            yield state
        finally:
            server.shutdown()
            t.join()


def test_cli_submit_retry_replay_and_worker_attestation(checkout, tmp_path, gateway, capsys):
    def ok(*args):
        assert manager.main(list(args)) == 0
        return json.loads(capsys.readouterr().out)

    archive = str(tmp_path / "A.zip")
    info = ok("source-pack", "--checkout", str(checkout), "--output", archive)
    payload = tmp_path / "job.json"
    payload.write_text(
        json.dumps(
            {
                "target_host": "union-inesctec",
                "image_tag": "existing-tag",
                "config_path": "configs/registered.yaml",
            }
        )
    )
    common = ["--workspace", "lab", "--confirm-submit"]
    send = ["source-submit", *common, "--payload", str(payload)]
    a = ok(*send, "--bundle", archive, "--idempotency-key", "request-A")["job_id"]
    assert ok(*send, "--bundle", archive, "--idempotency-key", "request-A")["job_id"] == a
    assert (
        ok(*send, "--bundle-id", info["source_bundle_id"], "--idempotency-key", "request-A")[
            "job_id"
        ]
        == a
    )
    (checkout / "algorithms/new.py").unlink()
    b = str(tmp_path / "B.zip")
    ok("source-pack", "--checkout", str(checkout), "--output", b)
    assert manager.main([*send, "--bundle", b, "--idempotency-key", "request-A"]) == 2
    assert "409" in capsys.readouterr().err
    new = ok(*send, "--bundle", b, "--idempotency-key", "request-B")["job_id"]
    again = ok("source-replay", *common, "--job-id", a, "--idempotency-key", "replay-AA")["job_id"]
    assert len({a, new, again}) == 3
    assert (
        gateway["jobs"][a]["marker"]
        == gateway["jobs"][again]["marker"]
        != gateway["jobs"][new]["marker"]
    )
    verify = [
        "source-provenance",
        "--workspace",
        "lab",
        "--job-id",
        a,
        "--expect-host",
        "union-inesctec",
        "--expect-bundle-id",
        info["source_bundle_id"],
    ]
    assert ok(*verify)["verification"] == "pending"
    gateway["verification"] = {
        "attempt": 1,
        "target_host": "union-inesctec",
        "source_bundle_id": info["source_bundle_id"],
        "verified_source_sha256": info["sha256"],
        "image_ref": gateway["jobs"][a]["input"]["image_ref"],
    }
    assert ok(*verify)["verification"] == "confirmed"
    gateway["returned_job"] = again
    assert manager.main(verify) == 2
    del gateway["returned_job"]
    gateway["jobs"][a]["input"]["workspace_id"] = "another-workspace"
    assert manager.main(verify) == 2
    gateway["jobs"][a]["input"]["workspace_id"] = "lab"
    gateway["verification"]["verified_source_sha256"] = "0" * 64
    assert manager.main(verify) == 2
    gateway["unsupported"] = True
    gateway["calls"].clear()
    assert manager.main([*send, "--bundle", archive, "--idempotency-key", "request-C"]) == 2
    assert gateway["calls"] == [
        ("GET", "/ai-training-api/openapi.json"),
        ("POST", "/source-bundles"),
    ]
    gateway["old_bridge"] = True
    gateway["calls"].clear()
    assert manager.main([*send, "--bundle", archive, "--idempotency-key", "request-C"]) == 2
    assert gateway["calls"] == [("GET", "/ai-training-api/openapi.json")]


def test_immutable_output_and_unselected_resources(checkout, tmp_path):
    path = tmp_path / "trial.zip"
    a = bundle.package(checkout, [], path)
    assert a["available_unselected_resources"] == ["utils/runtime.json"]
    with zipfile.ZipFile(path) as archive:
        assert "utils/runtime.json" not in archive.namelist()
    (checkout / "utils/helper.py").write_bytes(b"new")
    with pytest.raises(ValueError, match="Existing ZIP differs"):
        bundle.package(checkout, [], path)
    assert bundle.read_package(path)[1]["sha256"] == a["sha256"]


def test_prepared_inline_payload_uses_workspace_data_and_signed_owner():
    from scripts.training_source_client import local_submission

    body = {
        "job_name": "example",
        "image_tag": "released",
        "target_host": "union-inesctec",
        "config": {
            "simulator": {"dataset_name": "core", "dataset_path": "/data/datasets/core/schema.json"}
        },
        "submitted_by": "from legacy prepare",
    }
    assert "submitted_by" not in local_submission(body)
    body["config"]["simulator"]["dataset_path"] = "./datasets/test.json"
    with pytest.raises(ValueError, match="registered workspace dataset"):
        local_submission(body)


def test_lost_submission_response_reuses_original_key(
    checkout, tmp_path, gateway, monkeypatch, capsys
):
    import requests

    archive = tmp_path / "source.zip"
    bundle.package(checkout, [], archive)
    payload = tmp_path / "request.json"
    payload.write_text(
        json.dumps(
            {
                "config_path": "registered.yaml",
                "image_tag": "released",
                "target_host": "union-inesctec",
            }
        )
    )
    args = [
        "source-submit",
        "--workspace",
        "lab",
        "--bundle",
        str(archive),
        "--payload",
        str(payload),
        "--idempotency-key",
        "lost-response",
        "--confirm-submit",
    ]
    original = requests.Session.request

    def lose_first_reply(session, method, url, **kwargs):
        response = original(session, method, url, **kwargs)
        if url.endswith("/bridge/run-simulation"):
            raise requests.Timeout("connection lost after commit")
        return response

    with monkeypatch.context() as patch:
        patch.setattr(requests.Session, "request", lose_first_reply)
        assert manager.main(args) == 2
    assert "same key" in capsys.readouterr().err
    assert manager.main(args) == 0
    assert json.loads(capsys.readouterr().out)["job_id"] == "job-1"
    assert len(gateway["jobs"]) == 1


def test_remote_gateway_requires_https(monkeypatch, capsys):
    monkeypatch.setenv("ENERGAIZE_URL", "http://training.example.invalid")
    assert manager.main(["source-provenance", "--workspace", "lab", "--job-id", "trial"]) == 2
    assert "Use HTTPS" in capsys.readouterr().err


@pytest.mark.parametrize(
    "simulator",
    [
        {},
        {"dataset_name": "core"},
        {"dataset_path": "/data/datasets/core/schema.json"},
        {"dataset_name": "core", "dataset_path": None},
        {"dataset_name": "core", "dataset_path": ""},
    ],
)
def test_incomplete_dataset_rejected_before_upload(simulator, checkout, tmp_path, gateway):
    archive = tmp_path / "source.zip"
    bundle.package(checkout, [], archive)
    payload = tmp_path / "trial.json"
    payload.write_text(
        json.dumps(
            {
                "target_host": "union-inesctec",
                "image_tag": "published",
                "config": {"simulator": simulator},
            }
        )
    )
    assert (
        manager.main(
            [
                "source-submit",
                "--workspace",
                "lab",
                "--payload",
                str(payload),
                "--bundle",
                str(archive),
                "--idempotency-key",
                "dataset-test",
                "--confirm-submit",
            ]
        )
        == 2
    )
    assert gateway["calls"] == []


@pytest.mark.parametrize("permitted", [True, False])
def test_interactive_training_role(monkeypatch, permitted):
    from types import SimpleNamespace
    from scripts import training_source_client as client

    monkeypatch.delenv("ENERGAIZE_SESSION", raising=False)
    monkeypatch.setenv("ENERGAIZE_EMAIL", "operator@example.invalid")
    monkeypatch.setattr(client.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(client.getpass, "getpass", lambda prompt: "fixture")
    calls = []

    def identity(session, method, url, **kwargs):
        assert not session.trust_env
        route = url.rsplit("/", 1)[-1]
        calls.append((method, route))
        if route == "me":
            return {
                "role": "prosumer",
                "roles": ["prosumer", "training_manager"] if permitted else ["prosumer"],
            }
        if route == "role":
            assert kwargs["json"] == {"role": "training_manager"}
            return {"role": "training_manager"}
        return {}

    monkeypatch.setattr(client, "request", identity)
    ctx = client.workspace(SimpleNamespace(gateway="http://127.0.0.1:8080", workspace="lab"))
    if permitted:
        with ctx:
            assert calls == [("POST", "login"), ("GET", "me"), ("POST", "role")]
    else:
        with pytest.raises(ValueError, match="no training_manager role"), ctx:
            pytest.fail("A user without the role must not enter the workspace")
        assert calls == [("POST", "login"), ("GET", "me")]
