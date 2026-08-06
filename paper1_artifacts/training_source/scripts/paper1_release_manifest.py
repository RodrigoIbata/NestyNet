#!/usr/bin/env python3
"""Build or validate the dual-identity Paper I release manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from typing import Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.paper1_source_identity import build_training_source_identity  # noqa: E402

SCHEMA_VERSION = 1
SNAPSHOT_DIGEST_SCHEME = "nestynet-paper1-source-snapshot-sha256-v1"
IGNORED_PARTS = {
    ".DS_Store",
    "__pycache__",
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
}
IGNORED_SUFFIXES = {".pyc", ".pyo"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def snapshot_paths(root: Path) -> list[Path]:
    root = root.resolve()
    return sorted(
        (
            path
            for path in root.rglob("*")
            if path.is_file()
            and not path.is_symlink()
            and not any(part in IGNORED_PARTS for part in path.relative_to(root).parts)
            and path.suffix not in IGNORED_SUFFIXES
        ),
        key=lambda path: path.relative_to(root).as_posix(),
    )


def combined_snapshot_digest(root: Path, paths: Iterable[Path]) -> str:
    root = root.resolve()
    digest = hashlib.sha256()
    digest.update(SNAPSHOT_DIGEST_SCHEME.encode("ascii"))
    digest.update(b"\0")
    for path in paths:
        relative = path.relative_to(root).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest()


def source_snapshot_identity(root: Path) -> dict[str, object]:
    root = root.resolve()
    paths = snapshot_paths(root)
    return {
        "scheme": SNAPSHOT_DIGEST_SCHEME,
        "sha256": combined_snapshot_digest(root, paths),
        "file_count": len(paths),
    }


def build_release_manifest(
    *,
    release_root: Path,
    training_source_root: Path,
    capsule_path: Path | None = None,
) -> dict[str, object]:
    release_root = release_root.resolve()
    training_source_root = training_source_root.resolve()
    manifest: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "artifact_training_source_identity": build_training_source_identity(
            training_source_root
        ),
        "release_source_identity": build_training_source_identity(release_root),
        "training_source_snapshot": source_snapshot_identity(training_source_root),
        "policy": "immutable_paper_capsule_with_evolving_release_source",
    }
    if capsule_path is not None:
        capsule_path = capsule_path.resolve()
        manifest["training_source_capsule"] = {
            "filename": capsule_path.name,
            "sha256": sha256_file(capsule_path),
            "bytes": capsule_path.stat().st_size,
        }
    return manifest


def validate_capsule_contents(
    capsule_path: Path,
    *,
    expected_snapshot: object,
    expected_training_identity: object,
) -> None:
    with tempfile.TemporaryDirectory(prefix="nestynet-paper1-capsule-") as temporary:
        destination = Path(temporary)
        with tarfile.open(capsule_path, mode="r:gz") as archive:
            members = archive.getmembers()
            for member in members:
                relative = PurePosixPath(member.name)
                if (
                    relative.is_absolute()
                    or ".." in relative.parts
                    or member.issym()
                    or member.islnk()
                    or not (member.isdir() or member.isfile())
                ):
                    raise RuntimeError(
                        f"unsafe path or member in Paper I source capsule: "
                        f"{member.name!r}"
                    )
            archive.extractall(destination, members=members)

        observed_snapshot = source_snapshot_identity(destination)
        if observed_snapshot != expected_snapshot:
            raise RuntimeError(
                "Paper I source capsule does not reconstruct the recorded source "
                f"snapshot: recorded={expected_snapshot!r}, "
                f"capsule={observed_snapshot!r}"
            )
        observed_training_identity = build_training_source_identity(destination)
        if observed_training_identity != expected_training_identity:
            raise RuntimeError(
                "Paper I source capsule does not reconstruct the recorded training "
                f"identity: recorded={expected_training_identity!r}, "
                f"capsule={observed_training_identity!r}"
            )


def validate_release_manifest(
    path: Path,
    *,
    release_root: Path,
    training_source_root: Path,
) -> dict[str, object]:
    path = path.resolve()
    recorded = json.loads(path.read_text(encoding="utf-8"))
    expected = build_release_manifest(
        release_root=release_root,
        training_source_root=training_source_root,
    )
    for key, value in expected.items():
        if recorded.get(key) != value:
            raise RuntimeError(
                f"Paper I release manifest field {key!r} does not match: "
                f"recorded={recorded.get(key)!r}, current={value!r}"
            )
    capsule = recorded.get("training_source_capsule")
    if not isinstance(capsule, dict):
        raise RuntimeError("Paper I release manifest lacks capsule provenance")
    for key in ("filename", "sha256", "bytes"):
        if key not in capsule:
            raise RuntimeError(
                f"Paper I release manifest capsule lacks field {key!r}"
            )
    capsule_path = path.parent / str(capsule["filename"])
    if not capsule_path.is_file():
        raise FileNotFoundError(
            f"Paper I source capsule recorded by the release manifest is missing: "
            f"{capsule_path}"
        )
    if capsule_path.stat().st_size != capsule["bytes"]:
        raise RuntimeError(f"Paper I source capsule size mismatch: {capsule_path}")
    if sha256_file(capsule_path) != capsule["sha256"]:
        raise RuntimeError(f"Paper I source capsule checksum mismatch: {capsule_path}")
    validate_capsule_contents(
        capsule_path,
        expected_snapshot=recorded.get("training_source_snapshot"),
        expected_training_identity=recorded.get(
            "artifact_training_source_identity"
        ),
    )
    return recorded


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--validate", action="store_true")
    parser.add_argument("--release-root", type=Path, required=True)
    parser.add_argument("--training-source-root", type=Path, required=True)
    parser.add_argument("--capsule", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.write:
        if args.capsule is None:
            raise RuntimeError("--write requires --capsule")
        manifest = build_release_manifest(
            release_root=args.release_root,
            training_source_root=args.training_source_root,
            capsule_path=args.capsule,
        )
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote Paper I release manifest: {args.manifest}")
    else:
        validate_release_manifest(
            args.manifest,
            release_root=args.release_root,
            training_source_root=args.training_source_root,
        )
        print(f"Validated Paper I release manifest: {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
