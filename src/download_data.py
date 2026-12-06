"""Download the Open University Learning Analytics Dataset (OULAD), store the
seven tables as immutable read-only raw files, and record/verify SHA-256 hashes.
HASHES.json is committed to git. After a fresh clone, running this script
downloads the large studentVle.csv and checks it against the committed hash,
so every team member and auditor works with byte-identical data.
"""
import argparse
import hashlib
import json
import os
import shutil
import stat
import sys
import tempfile
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_writable(path: Path) -> None:
    if path.exists():
        os.chmod(path, stat.S_IREAD | stat.S_IWRITE)


def make_read_only(path: Path) -> None:
    os.chmod(path, stat.S_IREAD)


def download(url: str, dest: Path) -> None:
    print(f"Downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "cs808-project"})
    with urllib.request.urlopen(req, timeout=300) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    print(f"  saved {dest.stat().st_size / 1e6:.1f} MB")


def find_member(zf: zipfile.ZipFile, filename: str) -> str:
    """Locate a file in the zip regardless of folder; ignore macOS '__MACOSX/._x' junk."""
    matches = [
        n for n in zf.namelist()
        if PurePosixPath(n).name == filename and "__MACOSX" not in n
    ]
    if not matches:
        raise FileNotFoundError(f"{filename} not found in zip. Contents: {zf.namelist()}")
    return matches[0]


def extract_tables(zip_path: Path) -> None:
    """Stream each table out of the zip (studentVle is ~433 MB, so no full read into RAM)."""
    with zipfile.ZipFile(zip_path) as zf:
        for name, dest in config.RAW_TABLES.items():
            member = find_member(zf, dest.name)
            make_writable(dest)
            with zf.open(member) as src, open(dest, "wb") as out:
                shutil.copyfileobj(src, out, length=1 << 20)
            print(f"  {name:<20} {dest.stat().st_size / 1e6:8.1f} MB -> "
                  f"{dest.relative_to(config.ROOT)}")


def write_hashes() -> None:
    record = {
        "source_url": config.DATA_URL,
        "doi": config.DATA_DOI,
        "license": config.DATA_LICENSE,
        "citation": config.DATA_CITATION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": {p.name: sha256(p) for p in config.RAW_TABLES.values()},
    }
    make_writable(config.HASH_FILE)
    config.HASH_FILE.write_text(json.dumps(record, indent=2))
    print(f"  hashes -> {config.HASH_FILE.relative_to(config.ROOT)}")


def verify() -> bool:
    if not config.HASH_FILE.exists():
        print("No HASHES.json yet - run the download first.")
        return False
    expected = json.loads(config.HASH_FILE.read_text())["files"]
    ok = True
    for name, h in expected.items():
        p = config.DATA_RAW / name
        if not p.exists():
            print(f"  MISSING  {name}")
            ok = False
        elif sha256(p) != h:
            print(f"  CHANGED  {name}")
            ok = False
        else:
            print(f"  OK       {name}")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true", help="only verify hashes")
    ap.add_argument("--force", action="store_true", help="re-download even if files exist")
    ap.add_argument("--from-zip", type=Path, help="use a manually downloaded zip")
    args = ap.parse_args()

    if args.verify:
        sys.exit(0 if verify() else 1)

    config.DATA_RAW.mkdir(parents=True, exist_ok=True)
    all_present = all(p.exists() for p in config.RAW_TABLES.values())
    if all_present and not args.force and not args.from_zip:
        print("Raw files already present - verifying (use --force to re-download).")
        sys.exit(0 if verify() else 1)

    had_hashes = config.HASH_FILE.exists()
    with tempfile.TemporaryDirectory() as tmp:
        zip_path = args.from_zip or Path(tmp) / "oulad.zip"
        if not args.from_zip:
            download(config.DATA_URL, zip_path)
        extract_tables(zip_path)

    for p in config.RAW_TABLES.values():
        make_read_only(p)

    if had_hashes and not args.force:
        # A teammate already recorded hashes: check our copy matches theirs.
        print("Checking against committed HASHES.json ...")
        sys.exit(0 if verify() else 1)
    write_hashes()
    make_read_only(config.HASH_FILE)
    print("Done. Raw files are read-only. Commit data/raw/HASHES.json.")


if __name__ == "__main__":
    main()
