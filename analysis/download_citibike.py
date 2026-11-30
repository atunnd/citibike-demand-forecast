"""Download Citi Bike NYC trip data from the official source and record provenance.

Source : https://s3.amazonaws.com/tripdata/index.html  (Citi Bike System Data)
Terms  : https://citibikenyc.com/data-sharing-policy

Only the Python standard library is used, so this runs on any Python >= 3.9
(Windows, macOS, Linux) with no installs.

Examples
--------
    python analysis/download_citibike.py --list                         # show every file the source offers
    python analysis/download_citibike.py                                # default: 2025-01 .. 2026-10
    python analysis/download_citibike.py --start 2026-06 --end 2026-08  # a custom range
    python analysis/download_citibike.py --start 2025-01 --end 2026-10 --out data_raw --extract

What it does
------------
1. Lists the S3 bucket and picks the NYC files covering --start..--end
   (monthly files from 2024 on; yearly ZIPs for 2013-2023; Jersey City files are skipped).
2. Downloads each ZIP into --out (default data_raw/), with retries. A file that is
   already there with the same size as the source is not downloaded again.
3. Checks each ZIP opens and lists its CSV parts (and their header row).
4. Writes --out/manifest.json: URL, access time (UTC), bytes, SHA-256, S3 ETag and
   Last-Modified, CSV parts and columns. Cite this file in the report's data section.
5. With --extract, unzips the CSV parts into --out/<YYYYMM>/.

Notes
-----
* Each recent month is roughly 0.2-1.1 GB zipped; 2025-01..2026-10 is about 15 GB.
* Trip files changed format in Feb 2021. Files from 2021-02 on have 13 columns:
  ride_id, rideable_type, started_at, ended_at, start/end station name + id,
  start/end lat/lng, member_casual. Older files use a different schema.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

BUCKET = "https://s3.amazonaws.com/tripdata"
USER_AGENT = "citibike-course-project/1.0"


# --------------------------------------------------------------------------- listing
def list_source_files() -> list[dict]:
    """Every object in the public bucket: key, bytes, last_modified."""
    files, token = [], None
    while True:
        url = f"{BUCKET}?list-type=2"
        if token:
            url += "&continuation-token=" + urllib.parse.quote(token)
        xml = _get(url).decode()
        for key, modified, size in re.findall(
                r"<Key>([^<]+)</Key><LastModified>([^<]+)</LastModified>.*?<Size>(\d+)</Size>", xml):
            files.append({"key": key, "bytes": int(size), "last_modified": modified})
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", xml)
        if not m:
            return files
        token = m.group(1)


def nyc_period(key: str) -> tuple[str, str] | None:
    """('month', 'YYYYMM') or ('year', 'YYYY') for NYC trip files, else None."""
    if key.startswith("JC-") or not key.endswith(".zip"):
        return None
    m = re.match(r"^(\d{6})-citibike-tripdata", key)
    if m:
        return "month", m.group(1)
    m = re.match(r"^(\d{4})-citibike-tripdata", key)
    if m:
        return "year", m.group(1)
    return None


def select_files(files: list[dict], start: str, end: str) -> list[dict]:
    """NYC files overlapping start..end (YYYY-MM). A yearly ZIP is used only for
    years that have no monthly files."""
    s, e = start.replace("-", ""), end.replace("-", "")
    monthly_years = {nyc_period(f["key"])[1][:4] for f in files
                     if nyc_period(f["key"]) and nyc_period(f["key"])[0] == "month"}
    chosen = []
    for f in files:
        p = nyc_period(f["key"])
        if not p:
            continue
        kind, period = p
        if kind == "month" and s <= period <= e:
            chosen.append(f)
        elif kind == "year" and period not in monthly_years and s[:4] <= period <= e[:4]:
            chosen.append(f)
    return sorted(chosen, key=lambda f: f["key"])


# --------------------------------------------------------------------------- download
def _get(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _head(url: str) -> dict:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as r:
        return {"bytes": int(r.headers["Content-Length"]),
                "etag": r.headers.get("ETag", "").strip('"'),
                "last_modified": r.headers.get("Last-Modified")}


def _download(url: str, dest: Path, expected: int, retries: int = 4) -> None:
    tmp = dest.with_name(dest.name + ".part")
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as out:
                done, t0 = 0, time.time()
                while chunk := r.read(1 << 20):
                    out.write(chunk)
                    done += len(chunk)
                    rate = done / max(time.time() - t0, 1e-6) / 1e6
                    print(f"\r    {done / 1e6:8.0f} / {expected / 1e6:.0f} MB  ({rate:.1f} MB/s)",
                          end="", flush=True)
            print()
            if tmp.stat().st_size != expected:
                raise IOError(f"size {tmp.stat().st_size} != expected {expected}")
            tmp.replace(dest)
            return
        except Exception as exc:  # network hiccup: back off and retry
            print(f"\n    attempt {attempt} failed: {exc}")
            if attempt == retries:
                raise
            time.sleep(2 ** attempt)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _inspect_zip(path: Path) -> list[dict]:
    """CSV parts inside the ZIP (nested ZIPs in old yearly files are listed too)."""
    parts = []
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            name = info.filename
            if name.startswith("__MACOSX") or name.endswith("/"):
                continue
            entry = {"name": name, "bytes": info.file_size}
            if name.lower().endswith(".csv"):
                with z.open(info) as f:
                    entry["columns"] = io.TextIOWrapper(f, encoding="utf-8-sig").readline().strip().split(",")
            parts.append(entry)
    return parts


def _extract(path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            if info.filename.lower().endswith(".csv") and not info.filename.startswith("__MACOSX"):
                target = out_dir / Path(info.filename).name  # flatten, no path traversal
                if not (target.exists() and target.stat().st_size == info.file_size):
                    with z.open(info) as src, open(target, "wb") as dst:
                        while chunk := src.read(1 << 20):
                            dst.write(chunk)


# --------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="2025-01", help="first month, YYYY-MM (default 2025-01)")
    ap.add_argument("--end", default="2026-10", help="last month, YYYY-MM (default 2026-10)")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "data_raw"),
                    help="output folder (default: data_raw/ in the project folder)")
    ap.add_argument("--list", action="store_true", help="only list the NYC files the source offers")
    ap.add_argument("--extract", action="store_true", help="also unzip CSVs into <out>/<period>/")
    args = ap.parse_args(argv)

    for v in (args.start, args.end):
        if not re.fullmatch(r"\d{4}-\d{2}", v):
            ap.error(f"dates must look like 2025-01, got {v!r}")

    print(f"Listing {BUCKET} ...")
    files = list_source_files()

    if args.list:
        nyc = [f for f in files if nyc_period(f["key"])]
        for f in sorted(nyc, key=lambda f: f["key"]):
            print(f"  {f['key']:40s} {f['bytes'] / 1e6:8.0f} MB   uploaded {f['last_modified'][:10]}")
        print(f"{len(nyc)} NYC files.")
        return 0

    chosen = select_files(files, args.start, args.end)
    if not chosen:
        print("No files match that range. Run with --list to see what exists.")
        return 1
    total = sum(f["bytes"] for f in chosen)
    print(f"{len(chosen)} files for {args.start}..{args.end}, {total / 1e9:.1f} GB in total.")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    old = {}
    if manifest_path.exists():
        old = {e["file"]: e for e in json.loads(manifest_path.read_text()).get("files", [])}

    entries = []
    for i, f in enumerate(chosen, 1):
        url = f"{BUCKET}/{f['key']}"
        dest = out / f["key"]
        meta = _head(url)
        print(f"[{i}/{len(chosen)}] {f['key']}")
        if dest.exists() and dest.stat().st_size == meta["bytes"]:
            print("    already downloaded, skipping")
        else:
            _download(url, dest, meta["bytes"])
        prev = old.get(dest.name)
        same = prev and prev.get("s3_etag") == meta["etag"] and prev.get("bytes") == meta["bytes"]
        entry = {
            "file": dest.name,
            "period": nyc_period(f["key"])[1],
            "url": url,
            "accessed_utc": prev["accessed_utc"] if same else
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "bytes": meta["bytes"],
            "sha256": prev["sha256"] if same else _sha256(dest),
            "s3_etag": meta["etag"],
            "s3_last_modified": meta["last_modified"],
            "parts": _inspect_zip(dest),
        }
        entries.append(entry)
        if args.extract:
            _extract(dest, out / entry["period"])
            print(f"    extracted to {out / entry['period']}")

    kept = [e for name, e in old.items() if name not in {x["file"] for x in entries}]
    manifest = {
        "source": "Citi Bike System Data, https://citibikenyc.com/system-data",
        "bucket": BUCKET,
        "terms": "https://citibikenyc.com/data-sharing-policy",
        "files": sorted(kept + entries, key=lambda e: e["file"]),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"Done. Provenance written to {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
