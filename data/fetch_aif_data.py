#!/usr/bin/env python3
"""Verify and install the exact AI Feynman CSVs used by NestyNet Paper I.

The large archive is hosted separately from the source repository.  This
script uses only the Python standard library, verifies the immutable archive
checksum, rejects unsafe tar members, and extracts one selected noise level.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from urllib.request import Request, urlopen

ARCHIVE_NAME = "AIF_data_zenodo.tgz"
ARCHIVE_BYTES = 2_060_232_099
ARCHIVE_SHA256 = "8c692d6db840df3ba2c3276cfc445dcfd33d6581ac00b926369533df4d1cd3a2"
NOISE_LEVELS = ("0.000", "0.001", "0.010", "0.100")
FILES_PER_LEVEL = 120
DATA_DOI = "10.5281/zenodo.21390410"
ZENODO_RECORD_URL = "https://zenodo.org/records/21390410"
ZENODO_DOWNLOAD_URL = (
    f"{ZENODO_RECORD_URL}/files/{ARCHIVE_NAME}?download=1"
)

# The environment variable allows a mirror to override the permanent record.
DEFAULT_URL = os.environ.get("NESTYNET_AIF_DATA_URL", ZENODO_DOWNLOAD_URL)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_file(path: Path) -> None:
    size = path.stat().st_size
    if size != ARCHIVE_BYTES:
        raise RuntimeError(
            f"archive size mismatch: expected {ARCHIVE_BYTES} bytes, got {size} ({path})"
        )
    actual = sha256_file(path)
    if actual != ARCHIVE_SHA256:
        raise RuntimeError(
            "archive SHA-256 mismatch:\n"
            f"  expected {ARCHIVE_SHA256}\n"
            f"  actual   {actual}\n"
            f"  file     {path}"
        )


def inspect_members(path: Path) -> dict[str, list[str]]:
    """Validate the complete archive and return member names by noise level."""
    by_level = {level: [] for level in NOISE_LEVELS}
    with tarfile.open(path, mode="r:gz") as archive:
        for member in archive.getmembers():
            pure = PurePosixPath(member.name)
            if pure.is_absolute() or ".." in pure.parts:
                raise RuntimeError(f"unsafe path in archive: {member.name!r}")
            if not member.isfile():
                raise RuntimeError(f"unexpected non-file archive member: {member.name!r}")
            if len(pure.parts) != 2:
                raise RuntimeError(f"unexpected archive layout: {member.name!r}")

            level_dir, filename = pure.parts
            if not level_dir.startswith("noise_"):
                raise RuntimeError(f"unexpected archive directory: {level_dir!r}")
            level = level_dir.removeprefix("noise_")
            if level not in by_level:
                raise RuntimeError(f"unexpected noise level: {level!r}")
            if not filename.startswith("pb") or not filename.endswith("_data.csv"):
                raise RuntimeError(f"unexpected data filename: {filename!r}")
            if member.size <= 0:
                raise RuntimeError(f"empty archive member: {member.name!r}")
            by_level[level].append(member.name)

    for level, names in by_level.items():
        if len(names) != FILES_PER_LEVEL:
            raise RuntimeError(
                f"noise_{level} has {len(names)} files; expected {FILES_PER_LEVEL}"
            )

    canonical_names = {
        PurePosixPath(name).name for name in by_level[NOISE_LEVELS[0]]
    }
    for level in NOISE_LEVELS[1:]:
        names = {PurePosixPath(name).name for name in by_level[level]}
        if names != canonical_names:
            raise RuntimeError(f"noise_{level} does not contain the canonical filename set")
    return by_level


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = Request(url, headers={"User-Agent": "NestyNet-Paper-I-data-fetcher/1"})
    print(f"Downloading {url}")
    temporary = tempfile.NamedTemporaryFile(
        prefix=f".{ARCHIVE_NAME}.", dir=destination.parent, delete=False
    )
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            with urlopen(request) as response:  # noqa: S310 - caller controls URL
                shutil.copyfileobj(response, temporary, length=8 * 1024 * 1024)
        os.replace(temporary_path, destination)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise
    print(f"Saved {destination} ({destination.stat().st_size} bytes)")


def extract_level(
    archive_path: Path,
    member_names: list[str],
    output_dir: Path,
    force: bool,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    destinations = [output_dir / PurePosixPath(name).name for name in member_names]
    existing = [path for path in destinations if path.exists()]
    if existing and not force:
        preview = "\n".join(f"  {path}" for path in existing[:5])
        raise RuntimeError(
            f"{len(existing)} destination file(s) already exist. "
            f"Use --force to replace them.\n{preview}"
        )

    with tarfile.open(archive_path, mode="r:gz") as archive:
        members = {member.name: member for member in archive.getmembers()}
        for index, member_name in enumerate(member_names, start=1):
            member = members[member_name]
            destination = output_dir / PurePosixPath(member_name).name
            source = archive.extractfile(member)
            if source is None:
                raise RuntimeError(f"could not read archive member: {member_name}")
            temporary = tempfile.NamedTemporaryFile(
                prefix=f".{destination.name}.", dir=output_dir, delete=False
            )
            temporary_path = Path(temporary.name)
            try:
                with source, temporary:
                    shutil.copyfileobj(source, temporary, length=8 * 1024 * 1024)
                    temporary.flush()
                    os.fsync(temporary.fileno())
                os.chmod(temporary_path, 0o644)
                os.replace(temporary_path, destination)
            except BaseException:
                temporary_path.unlink(missing_ok=True)
                raise
            if index == 1 or index % 20 == 0 or index == len(member_names):
                print(f"Extracted {index:3d}/{len(member_names)} files")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--archive",
        type=Path,
        help="Use an existing data archive instead of downloading it.",
    )
    source.add_argument(
        "--url",
        help=(
            "Download URL. Defaults to NESTYNET_AIF_DATA_URL when set, otherwise "
            f"the Zenodo record for DOI {DATA_DOI}."
        ),
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path(__file__).resolve().parent / ".cache" / ARCHIVE_NAME,
        help="Where a downloaded archive is cached.",
    )
    parser.add_argument(
        "--noise",
        choices=NOISE_LEVELS,
        default="0.000",
        help="Noise-level directory to extract (Paper I uses 0.000).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Destination for the 120 selected CSVs (default: this data directory).",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify checksum and archive layout without extracting CSVs.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace existing destination CSVs.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.archive is not None:
        archive_path = args.archive.expanduser().resolve()
        if not archive_path.is_file():
            raise FileNotFoundError(archive_path)
    else:
        url = args.url or DEFAULT_URL
        archive_path = args.cache.expanduser().resolve()
        if not archive_path.exists():
            download(url, archive_path)
        else:
            print(f"Using cached archive: {archive_path}")

    print(f"Verifying {archive_path}")
    verify_file(archive_path)
    members = inspect_members(archive_path)
    print(
        f"Verified SHA-256 and layout: {sum(map(len, members.values()))} files "
        f"across {len(members)} noise levels"
    )
    if args.verify_only:
        return 0

    output_dir = args.output_dir.expanduser().resolve()
    extract_level(archive_path, members[args.noise], output_dir, args.force)
    print(f"Installed noise_{args.noise} data in {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
