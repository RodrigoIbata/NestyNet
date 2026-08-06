#!/usr/bin/env python3
"""Replace developer paths in trusted Paper I text and checkpoint artifacts."""

from __future__ import annotations

import argparse
import io
import os
import pickle
import tempfile
from pathlib import Path
from typing import Any

import torch

TEXT_SUFFIXES = {".csv", ".json", ".md", ".txt"}
TORCH_SUFFIXES = {".pt", ".pth"}
PICKLE_SUFFIXES = {".pkl"}
# Keep the guard tokens split so the guard does not flag its own source file.
FORBIDDEN = (b"/" + b"Users/", b"/Data" + b"Dir/")


def replace_text(value: str, replacements: list[tuple[str, str]]) -> tuple[str, int]:
    count = 0
    for old, new in replacements:
        occurrences = value.count(old)
        if occurrences:
            value = value.replace(old, new)
            count += occurrences
    return value, count


def replace_object(
    value: Any,
    replacements: list[tuple[str, str]],
) -> tuple[Any, int]:
    if isinstance(value, str):
        return replace_text(value, replacements)
    if isinstance(value, Path):
        replaced, count = replace_text(str(value), replacements)
        return Path(replaced), count
    if isinstance(value, dict):
        total = 0
        items = []
        for key, item in value.items():
            new_key, key_count = replace_object(key, replacements)
            new_item, item_count = replace_object(item, replacements)
            items.append((new_key, new_item))
            total += key_count + item_count
        try:
            return value.__class__(items), total
        except TypeError:
            return dict(items), total
    if isinstance(value, list):
        result = []
        total = 0
        for item in value:
            new_item, count = replace_object(item, replacements)
            result.append(new_item)
            total += count
        return result, total
    if isinstance(value, tuple):
        items = []
        total = 0
        for item in value:
            new_item, count = replace_object(item, replacements)
            items.append(new_item)
            total += count
        if hasattr(value, "_fields"):
            return value.__class__(*items), total
        return tuple(items), total
    if isinstance(value, set):
        items = []
        total = 0
        for item in value:
            new_item, count = replace_object(item, replacements)
            items.append(new_item)
            total += count
        return set(items), total
    return value, 0


def atomic_torch_save(value: Any, path: Path) -> None:
    buffer = io.BytesIO()
    torch.save(value, buffer)
    with tempfile.NamedTemporaryFile(
        prefix=f".{path.name}.", dir=path.parent, delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)
        temporary.write(buffer.getbuffer())
        temporary.flush()
        os.fsync(temporary.fileno())
    try:
        os.chmod(temporary_path, path.stat().st_mode)
        os.replace(temporary_path, path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def atomic_pickle_save(value: Any, path: Path) -> None:
    with tempfile.NamedTemporaryFile(
        prefix=f".{path.name}.", dir=path.parent, delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)
        try:
            pickle.dump(value, temporary, protocol=pickle.HIGHEST_PROTOCOL)
            temporary.flush()
            os.fsync(temporary.fileno())
        except BaseException:
            temporary_path.unlink(missing_ok=True)
            raise
    try:
        os.chmod(temporary_path, path.stat().st_mode)
        os.replace(temporary_path, path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def sanitize_file(path: Path, replacements: list[tuple[str, str]]) -> int:
    suffix = path.suffix.lower()
    if suffix in TEXT_SUFFIXES:
        text = path.read_text(encoding="utf-8")
        replaced, count = replace_text(text, replacements)
        if count:
            path.write_text(replaced, encoding="utf-8")
        return count
    if suffix in TORCH_SUFFIXES:
        value = torch.load(path, map_location="cpu", weights_only=False)
        replaced, count = replace_object(value, replacements)
        if count:
            atomic_torch_save(replaced, path)
            torch.load(path, map_location="cpu", weights_only=False)
        return count
    if suffix in PICKLE_SUFFIXES:
        with path.open("rb") as stream:
            value = pickle.load(stream)
        replaced, count = replace_object(value, replacements)
        if count:
            atomic_pickle_save(replaced, path)
            with path.open("rb") as stream:
                pickle.load(stream)
        return count
    return 0


def parse_replacement(raw: str) -> tuple[str, str]:
    if "=" not in raw:
        raise argparse.ArgumentTypeError("replacement must have the form OLD=NEW")
    old, new = raw.split("=", 1)
    if not old:
        raise argparse.ArgumentTypeError("replacement OLD value cannot be empty")
    return old, new


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--replace",
        type=parse_replacement,
        action="append",
        required=True,
        metavar="OLD=NEW",
    )
    args = parser.parse_args()

    root = args.root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    files_changed = replacements_made = 0
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        count = sanitize_file(path, args.replace)
        if count:
            files_changed += 1
            replacements_made += count

    leaked = []
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        content = path.read_bytes()
        if any(marker in content for marker in FORBIDDEN):
            leaked.append(path)
    if leaked:
        preview = "\n".join(f"  {path}" for path in leaked[:20])
        raise RuntimeError(f"forbidden paths remain in {len(leaked)} file(s):\n{preview}")

    print(
        f"Sanitized {replacements_made} path occurrence(s) in "
        f"{files_changed} file(s); byte-level privacy scan passed."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
