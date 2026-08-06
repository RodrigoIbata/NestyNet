#!/usr/bin/env python3
"""Compute the portable training-source identity used by Paper I artifacts.

The digest deliberately identifies executable Paper I training source rather
than a Git commit. The private development repository and filtered public
repository have different histories, while files that can affect the native
model fits must be byte-identical. Relative paths and file contents are hashed
in a fixed order, so the identity is independent of the checkout's location.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Iterable

TRAINING_SOURCE_IDENTITY_SCHEME = "nestynet-paper1-training-source-sha256-v1"
SOURCE_TREE_DIRECTORIES = ("nestynet",)
SOURCE_TREE_FILES = (
    "examples/derivatives/fit_aifeyn.py",
    "examples/derivatives/run_aifeyn_suite.py",
    "pyproject.toml",
    "requirements-paper1.txt",
    "scripts/paper1_source_identity.py",
)
IGNORED_PARTS = {
    ".DS_Store",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
}
IGNORED_SUFFIXES = {".pyc", ".pyo"}


def _eligible(path: Path) -> bool:
    return (
        path.is_file()
        and not path.is_symlink()
        and not any(part in IGNORED_PARTS for part in path.parts)
        and path.suffix not in IGNORED_SUFFIXES
    )


def paper1_source_paths(project_root: Path) -> list[Path]:
    """Return the canonical executable training-source set for Paper I."""
    root = Path(project_root).resolve()
    paths: set[Path] = set()

    for relative_directory in SOURCE_TREE_DIRECTORIES:
        directory = root / relative_directory
        if not directory.is_dir():
            raise FileNotFoundError(f"missing Paper I source directory: {directory}")
        paths.update(path for path in directory.rglob("*") if _eligible(path))

    for relative_file in SOURCE_TREE_FILES:
        path = root / relative_file
        if not path.is_file():
            raise FileNotFoundError(f"missing Paper I source file: {path}")
        if path.is_symlink():
            raise RuntimeError(
                f"Paper I training-source identity does not allow symlinks: {path}"
            )
        paths.add(path)

    if not paths:
        raise RuntimeError(f"no Paper I source files found under {root}")
    return sorted(paths, key=lambda path: path.relative_to(root).as_posix())


def combined_source_digest(project_root: Path, paths: Iterable[Path]) -> str:
    """Hash a canonical sequence of relative filenames and file digests."""
    root = Path(project_root).resolve()
    digest = hashlib.sha256()
    digest.update(TRAINING_SOURCE_IDENTITY_SCHEME.encode("ascii"))
    digest.update(b"\0")
    for path in paths:
        relative = path.resolve().relative_to(root).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def build_training_source_identity(project_root: Path) -> dict[str, object]:
    """Build the JSON-serializable Paper I training-source identity."""
    root = Path(project_root).resolve()
    paths = paper1_source_paths(root)
    return {
        "scheme": TRAINING_SOURCE_IDENTITY_SCHEME,
        "sha256": combined_source_digest(root, paths),
        "file_count": len(paths),
    }


def validate_training_source_identity(
    identity: object,
    *,
    project_root: Path,
    context: str = "Paper I training-source identity",
) -> dict[str, object]:
    """Require an identity to exactly match the selected source checkout."""
    expected = build_training_source_identity(project_root)
    if identity != expected:
        raise RuntimeError(
            f"{context} does not match the executable training tree: "
            f"recorded={identity!r}, current={expected!r}"
        )
    return expected


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="NestyNet repository or staged-submission root.",
    )
    parser.add_argument(
        "--expect",
        default=None,
        help="Fail unless the computed SHA-256 equals this value.",
    )
    parser.add_argument(
        "--digest-only",
        action="store_true",
        help="Print only the SHA-256 rather than the full JSON identity.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    identity = build_training_source_identity(args.root)
    if args.expect is not None and identity["sha256"] != args.expect:
        raise RuntimeError(
            "Paper I training-source digest mismatch: "
            f"expected={args.expect}, current={identity['sha256']}"
        )
    if args.digest_only:
        print(identity["sha256"])
    else:
        print(json.dumps(identity, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
