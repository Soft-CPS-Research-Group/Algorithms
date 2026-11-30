"""Build the complete algorithms-source-v1 tree from working files, independently of HEAD."""

from __future__ import annotations

import hashlib
import io
import os
import stat
import subprocess
import tempfile
import unicodedata
import zipfile
from pathlib import Path

FORMAT = "algorithms-source-v1"
ROOTS = {"algorithms", "utils", "reward_function"}
REQUIRED = {"run_experiment.py", "algorithms/__init__.py"}
RESOURCES = {".json", ".yaml", ".yml"}
MAX_FILE = 8 * 1024**2
MAX_ARCHIVE = 32 * 1024**2
MAX_COUNT = 4096
ZIP_DATE = (1980, 1, 1, 0, 0, 0)
MODE = stat.S_IFREG | 0o644


def git(root, *args):
    result = subprocess.run(["git", "-C", root, *args], capture_output=True)
    if result.returncode:
        raise ValueError(f"Git could not enumerate the checkout ({args[0]})")
    return result.stdout


def git_paths(root, *args):
    return {os.fsdecode(p) for p in git(root, *args).split(b"\0") if p}


def allowed(path):
    parts = path.split("/")
    return path == "run_experiment.py" or (
        len(parts) > 1 and parts[0] in ROOTS and Path(path).suffix in RESOURCES | {".py"}
    )


def validate_names(names):
    if not REQUIRED.issubset(names) or len(names) > MAX_COUNT:
        raise ValueError("Missing mandatory files or too many files for algorithms-source-v1")
    seen = {}
    files = set()
    for name in names:
        parts = name.split("/")
        if (
            not allowed(name)
            or not unicodedata.is_normalized("NFC", name)
            or len(name.encode("utf-8")) > 240
            or "\\" in name
            or "\0" in name
            or any(not p or p.startswith(".") for p in parts)
        ):
            raise ValueError(f"Invalid source bundle path: {name!r}")
        if name in files:
            raise ValueError(f"Duplicate path: {name!r}")
        files.add(name)
        for i in range(1, len(parts) + 1):
            prefix = "/".join(parts[:i])
            folded = unicodedata.normalize("NFC", prefix.casefold())
            if seen.setdefault(folded, prefix) != prefix:
                raise ValueError(f"Case-insensitive path collision: {prefix!r}")
    if any(str(parent) in files for name in files for parent in Path(name).parents):
        raise ValueError("A file is also used as a directory")


def write_entry(archive, name, content):
    info = zipfile.ZipInfo(name, ZIP_DATE)
    info.create_system = 3
    info.external_attr = MODE << 16
    archive.writestr(info, content)


def package(checkout, resources, output):
    root = Path(checkout).resolve()
    if git(root, "rev-parse", "--show-prefix").strip():
        raise ValueError("--checkout must be the repository root")
    paths = git_paths(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
    resources = set(resources)
    for resource in resources:
        if resource not in paths or not allowed(resource) or Path(resource).suffix not in RESOURCES:
            raise ValueError(
                f"Resource must be a selected runtime JSON/YAML in the checkout: {resource!r}"
            )
    candidates = {p for p in paths if p in resources or (allowed(p) and p.endswith(".py"))}
    # A deletion from disk is part of the snapshot, even before git add.
    names = sorted((p for p in candidates if os.path.lexists(root / p)), key=str.encode)
    if not resources.issubset(names):
        raise ValueError("A selected resource is missing")
    validate_names(names)
    modified = git_paths(root, "diff", "--name-only", "--no-renames", "-z", "HEAD")
    new = git_paths(root, "ls-files", "-z", "--others", "--exclude-standard")
    outside = sorted(
        p for p in modified | new if not (allowed(p) and (p.endswith(".py") or p in resources))
    )
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", allowZip64=False) as archive:
        for name in names:
            path = root / name
            if path.resolve() != path or not stat.S_ISREG(path.lstat().st_mode):
                raise ValueError(f"Source must be a regular file without symlinks: {name!r}")
            with path.open("rb") as source:
                content = source.read(MAX_FILE + 1)
            if len(content) > MAX_FILE or data.tell() + len(content) > MAX_ARCHIVE:
                raise ValueError("Source bundle exceeds the contract size limit")
            write_entry(archive, name, content)
    content = data.getvalue()
    if len(content) > MAX_ARCHIVE:
        raise ValueError("Source bundle exceeds 32 MiB")
    output = Path(output)
    if output.suffix != ".zip":
        raise ValueError("Use a .zip output path outside the selected source files")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as pending:
        path = Path(pending.name)
        try:
            pending.write(content)
            pending.flush()
            try:
                os.link(path, output)
            except FileExistsError:
                if (
                    output.is_symlink()
                    or not output.is_file()
                    or output.stat().st_size != len(content)
                    or output.read_bytes() != content
                ):
                    raise ValueError("Existing ZIP differs. Choose another output path.")
        finally:
            path.unlink(missing_ok=True)
    return {
        **identity(content, len(names)),
        "archive": str(output),
        "git_head": git(root, "rev-parse", "HEAD").decode().strip(),
        "changes_outside_bundle": outside,
        "available_unselected_resources": sorted(
            p
            for p in paths - resources
            if allowed(p) and Path(p).suffix in RESOURCES and (root / p).is_file()
        ),
    }


def identity(content, count):
    digest = hashlib.sha256(content).hexdigest()
    return {
        "format": FORMAT,
        "sha256": digest,
        "source_bundle_id": f"sha256:{digest}",
        "size_bytes": len(content),
        "file_count": count,
    }


def read_package(path):
    with Path(path).open("rb") as f:
        data = f.read(MAX_ARCHIVE + 1)
    if len(data) > MAX_ARCHIVE:
        raise ValueError("Source bundle exceeds 32 MiB")
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            entries = archive.infolist()
            validate_names(archive.namelist())
            if (
                archive.comment
                or archive.namelist() != sorted(archive.namelist(), key=str.encode)
                or sum(i.file_size for i in entries) > len(data)
            ):
                raise ValueError("Invalid source archive layout")
            canonical = io.BytesIO()
            with zipfile.ZipFile(canonical, "w", allowZip64=False) as checked:
                for entry in entries:
                    if (
                        entry.compress_type != zipfile.ZIP_STORED
                        or entry.date_time != ZIP_DATE
                        or entry.create_system != 3
                        or entry.external_attr >> 16 != MODE
                        or entry.comment
                        or entry.extra
                        or entry.extract_version >= 45
                        or entry.flag_bits & ~0x800
                        or entry.file_size > MAX_FILE
                        or entry.compress_size != entry.file_size
                    ):
                        raise ValueError(f"Noncanonical archive entry: {entry.filename!r}")
                    write_entry(checked, entry.filename, archive.read(entry))
            if canonical.getvalue() != data:
                raise ValueError("Source ZIP contains unexpected archive data")
    except zipfile.BadZipFile as exc:
        raise ValueError("Invalid source ZIP") from exc
    return data, identity(data, len(entries))
