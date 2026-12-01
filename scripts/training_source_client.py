"""Authenticated workspace operations for the SOF-280 source-bundle contract."""

from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import sys
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import quote, urlsplit

from scripts.training_source_bundle import FORMAT, package, read_package


def segment(value):
    if (
        not isinstance(value, str)
        or not value.strip()
        or value in {".", ".."}
        or "/" in value
        or "\\" in value
    ):
        raise ValueError("Invalid workspace or job identifier")
    return quote(value, safe="")


def source_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", value):
        raise ValueError("Invalid source_bundle_id")
    return value


def request(session, method, url, statuses=(200,), **kwargs):
    import requests

    try:
        response = session.request(method, url, timeout=(8, 120), allow_redirects=False, **kwargs)
    except requests.RequestException as exc:
        raise ValueError(
            "Training request interrupted. Retry the original inputs with the same key."
        ) from exc
    if response.status_code not in statuses:
        raise ValueError(
            f"AI Training returned HTTP {response.status_code} for {method} {urlsplit(url).path}"
        )
    data = response.json()
    if not isinstance(data, dict):
        raise ValueError("AI Training returned an unexpected response")
    return data


def check_launch_contract(session, base):
    # A partially deployed bridge might ignore a field it does not recognise.
    api = request(session, "GET", base.split("/api/training/workspaces/")[0] + "/openapi.json")
    paths = api.get("paths", {})
    launch = next(
        (
            route["post"]
            for path, route in paths.items()
            if path.endswith("/bridge/run-simulation") and "post" in route
        ),
        {},
    )
    schema = (
        launch.get("requestBody", {})
        .get("content", {})
        .get("application/json", {})
        .get("schema", {})
    )
    if "$ref" in schema:
        schema = (
            api.get("components", {}).get("schemas", {}).get(schema["$ref"].rsplit("/", 1)[-1], {})
        )
    if "source_bundle_id" not in schema.get("properties", {}) or not any(
        path.endswith("/source-bundles") and "post" in route for path, route in paths.items()
    ):
        raise ValueError("This Training deployment does not advertise source-bundle submissions")


@contextmanager
def workspace(args):
    try:
        import requests
    except ModuleNotFoundError as exc:
        raise ValueError("Install the platform client with pip install '.[platform]'") from exc

    gateway = (args.gateway or os.getenv("ENERGAIZE_URL", "")).rstrip("/")
    origin = urlsplit(gateway)
    if (
        origin.scheme not in {"https", "http"}
        or not origin.hostname
        or origin.username is not None
        or origin.query
        or origin.fragment
        or origin.path
    ):
        raise ValueError("Set ENERGAIZE_URL to the configured gateway origin")
    if origin.scheme == "http" and origin.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("Use HTTPS for a remote gateway or a loopback tunnel")
    base = f"{gateway}/ai-training-api/api/training/workspaces/{segment(args.workspace)}"
    with requests.Session() as session:
        if origin.scheme == "http":
            session.trust_env = False
        cookie = os.getenv("ENERGAIZE_SESSION")
        if cookie:
            session.cookies.set("energaize_session", cookie)
        else:
            email = os.getenv("ENERGAIZE_EMAIL")
            if not email or not sys.stdin.isatty():
                raise ValueError(
                    "Use the operator session in ENERGAIZE_SESSION, or ENERGAIZE_EMAIL with an interactive password prompt"
                )
            password = getpass.getpass("AI Training password: ")
            identity = gateway + "/community-api/api/identity"
            request(
                session,
                "POST",
                identity + "/login",
                json={"email": email, "password": password, "remember": False},
            )
            account = request(session, "GET", identity + "/me")
            if account.get("role") != "training_manager":
                if "training_manager" not in account.get("roles", []):
                    raise ValueError("This account has no training_manager role")
                account = request(
                    session, "POST", identity + "/role", json={"role": "training_manager"}
                )
                if account.get("role") != "training_manager":
                    raise ValueError("Could not activate the training_manager role")
        yield session, base


def key(args):
    if not args.confirm_submit:
        raise ValueError("Use --confirm-submit to launch the requested workspace job")
    if not 8 <= len(args.idempotency_key) <= 160 or not args.idempotency_key.strip():
        raise ValueError("idempotency_key must contain 8 to 160 characters")
    return args.idempotency_key


def local_submission(payload):
    supported = {
        "config",
        "config_path",
        "target_host",
        "image_tag",
        "job_name",
        "save_as",
        "submitted_by",
    }
    if not isinstance(payload, dict) or payload.keys() - supported:
        raise ValueError("Use a workspace job payload with a single explicit target_host")
    data = dict(payload)
    data.pop("submitted_by", None)  # Training derives ownership from the session.
    if not all(
        isinstance(data.get(k), str) and data[k].strip() for k in ("target_host", "image_tag")
    ):
        raise ValueError("A source trial requires target_host and a published image_tag")
    if ("config" in data) == ("config_path" in data):
        raise ValueError("Supply exactly one of config and config_path")
    if "config_path" in data:
        path = data["config_path"]
        if (
            not isinstance(path, str)
            or ("/" in path and not path.startswith("configs/"))
            or "\\" in path
            or any(p in ("", ".", "..") for p in path.split("/"))
        ):
            raise ValueError("config_path must name a registered workspace config")
    else:
        cfg = data["config"]
        if not isinstance(cfg, dict) or not isinstance(cfg.get("simulator"), dict):
            raise ValueError("Expected a prepared inline Algorithms config")
        path = cfg["simulator"].get("dataset_path")
        name = cfg["simulator"].get("dataset_name")
        if (
            not isinstance(name, str)
            or not name.strip()
            or name in (".", "..")
            or "/" in name
            or "\\" in name
            or path != f"/data/datasets/{name}/schema.json"
        ):
            raise ValueError("Inline config must reference the registered workspace dataset")
    return data


def submit(args):
    operation_key = key(args)
    data = local_submission(json.loads(args.payload.read_text(encoding="utf-8")))
    if args.bundle is not None:
        content, expected = read_package(args.bundle)
    else:
        identifier = source_id(args.bundle_id)
        expected = {"format": FORMAT, "source_bundle_id": identifier, "sha256": identifier[7:]}
    with workspace(args) as (session, base):
        check_launch_contract(session, base)
        endpoint = base + "/source-bundles"
        if args.bundle is not None:
            received = request(
                session,
                "POST",
                endpoint,
                (200, 201),
                data={"format": FORMAT, "sha256": expected["sha256"]},
                files={"file": ("source.zip", content, "application/zip")},
            )
        else:
            received = request(
                session, "GET", endpoint + "/" + segment(expected["source_bundle_id"])
            )
        if any(received.get(k) != v for k, v in expected.items()):
            raise ValueError("AI Training returned a different source bundle identity")
        data.update(source_bundle_id=expected["source_bundle_id"], idempotency_key=operation_key)
        result = request(session, "POST", base + "/bridge/run-simulation", json=data)
    segment(result.get("job_id"))
    return {
        "job_id": result["job_id"],
        "source_bundle_id": data["source_bundle_id"],
        "idempotency_key": operation_key,
        "workspace": args.workspace,
        "target_host": data["target_host"],
    }


def replay(args):
    operation_key = key(args)
    with workspace(args) as (session, base):
        result = request(
            session,
            "POST",
            base + "/jobs/" + segment(args.job_id) + "/replay",
            json={"idempotency_key": operation_key},
        )
    segment(result.get("job_id"))
    if result.get("replay_of") != args.job_id or result["job_id"] == args.job_id:
        raise ValueError("Invalid replay identity in AI Training response")
    return result


def provenance(args):
    with workspace(args) as (session, base):
        response = request(session, "GET", base + "/jobs/" + segment(args.job_id) + "/provenance")
    inputs = response.get("input")
    if (
        response.get("job_id") != args.job_id
        or not isinstance(inputs, dict)
        or inputs.get("workspace_id") != args.workspace
    ):
        raise ValueError("The provenance belongs to a different job or workspace")
    identifier = source_id(inputs.get("source_bundle_id"))
    sha = identifier[7:]
    image = inputs.get("image_ref")
    if (
        inputs.get("source_sha256") != sha
        or not isinstance(image, str)
        or not re.fullmatch(r"[^\s@]+@sha256:[0-9a-f]{64}", image)
    ):
        raise ValueError("Incomplete source or image identity in job inputs")
    if args.expect_bundle_id and identifier != source_id(args.expect_bundle_id):
        raise ValueError("The recorded inputs do not match the requested source")
    if "execution" not in response:
        raise ValueError("The server did not return v1 execution provenance")
    execution = response["execution"]
    if execution is not None:
        if (
            not isinstance(execution, dict)
            or execution.get("source_bundle_id") != identifier
            or execution.get("verified_source_sha256") != sha
            or execution.get("image_ref") != image
            or type(execution.get("attempt")) is not int
            or execution["attempt"] < 1
            or not isinstance(execution.get("target_host"), str)
            or not execution["target_host"].strip()
            or (args.expect_host and execution["target_host"] != args.expect_host)
        ):
            raise ValueError("Worker execution identity differs from the requested job")
    return {
        "job_id": args.job_id,
        "verification": "pending" if execution is None else "confirmed",
        "input": inputs,
        "execution": execution,
    }


def run(args):
    if args.command == "source-pack":
        result = package(args.checkout, args.resource, args.output)
    else:
        result = {
            "source-submit": submit,
            "source-replay": replay,
            "source-provenance": provenance,
        }[args.command](args)
    print(json.dumps(result, indent=2, ensure_ascii=True))
    return 0


def add_commands(parsers: argparse._SubParsersAction):
    pack = parsers.add_parser(
        "source-pack", help="Snapshot working Python files for an AI Training trial"
    )
    pack.add_argument("--checkout", type=Path, default=Path.cwd())
    pack.add_argument(
        "--resource",
        action="append",
        default=[],
        help="Include a runtime JSON/YAML path relative to the checkout",
    )
    pack.add_argument("--output", type=Path, required=True)
    pack.set_defaults(func=run)
    for command, help_text in (
        ("source-submit", "Upload/select source and launch a workspace job"),
        ("source-replay", "Launch again from the original frozen inputs"),
        ("source-provenance", "Check the requested and worker-confirmed code"),
    ):
        parser = parsers.add_parser(command, help=help_text)
        parser.add_argument("--workspace", required=True)
        parser.add_argument("--gateway", help="Defaults to ENERGAIZE_URL")
        if command == "source-submit":
            parser.add_argument("--payload", required=True, type=Path)
            sources = parser.add_mutually_exclusive_group(required=True)
            sources.add_argument("--bundle", type=Path)
            sources.add_argument("--bundle-id")
        else:
            parser.add_argument("--job-id", required=True)
        if command == "source-provenance":
            parser.add_argument("--expect-bundle-id")
            parser.add_argument("--expect-host")
        else:
            parser.add_argument("--idempotency-key", required=True)
            parser.add_argument("--confirm-submit", action="store_true")
        parser.set_defaults(func=run)
