# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Download and verify the Chure et al. replicate-level LacI dataset."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import urllib.request
from pathlib import Path

from laci_data import DATA_FILENAME, DATA_SHA256, DATA_URL

EXAMPLE_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT = EXAMPLE_DIR / "data" / DATA_FILENAME


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(output: Path, *, force: bool = False) -> Path:
    """Fetch to a temporary file, verify it, then atomically install it."""
    output = output.expanduser().resolve()
    if output.exists() and not force:
        found = sha256_file(output)
        if found == DATA_SHA256:
            print(f"already verified: {output}")
            return output
        raise RuntimeError(
            f"{output} exists with SHA-256 {found}, expected {DATA_SHA256}. "
            "Use --force to replace it."
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".part")
    try:
        request = urllib.request.Request(
            DATA_URL, headers={"User-Agent": "NestyNet-LacI-example/1.0"}
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            with temporary.open("wb") as handle:
                shutil.copyfileobj(response, handle)
        found = sha256_file(temporary)
        if found != DATA_SHA256:
            raise RuntimeError(
                f"Downloaded SHA-256 {found}, expected {DATA_SHA256}; "
                "the upstream file may have changed."
            )
        temporary.replace(output)
    finally:
        if temporary.exists():
            temporary.unlink()

    print(f"downloaded and verified: {output}")
    print(f"SHA-256: {DATA_SHA256}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"destination CSV (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="replace an existing file whose checksum does not match",
    )
    args = parser.parse_args()
    fetch(args.output, force=args.force)


if __name__ == "__main__":
    main()
