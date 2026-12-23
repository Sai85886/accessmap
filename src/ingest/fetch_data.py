"""Download and cache public datasets with provenance tracking.

Sources:
1. US Census Bureau Cartographic Boundary Tracts (TIGER/Line 2023, Massachusetts)
2. US Census Bureau ACS 5-Year 2023 Table-Based Summary Files (Western MA tracts)
3. IMLS Public Libraries Survey (PLS) FY2023 CSV Archive
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from src.config import load_config, resolve_path

USER_AGENT = "AccessMap-DS4CG/1.0 (+https://github.com/Sai85886/accessmap)"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_binary(url: str, dest: Path, force: bool = False) -> dict[str, Any]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists() or force:
        resp = requests.get(
            url,
            headers={"User-Agent": USER_AGENT},
            stream=True,
            timeout=120,
        )
        resp.raise_for_status()
        with dest.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)
        downloaded_at = datetime.now(timezone.utc).isoformat()
    else:
        downloaded_at = datetime.fromtimestamp(
            dest.stat().st_mtime, tz=timezone.utc
        ).isoformat()

    return {
        "url": url,
        "local_path": str(dest.name),
        "bytes": dest.stat().st_size,
        "sha256": sha256_file(dest),
        "downloaded_at_utc": downloaded_at,
    }


def stream_filter_acs_table(
    url: str,
    dest_csv: Path,
    keep_columns: list[str],
    county_fips_list: list[str],
    force: bool = False,
) -> dict[str, Any]:
    """Stream national ACS 5-year .dat file and extract only Western MA tracts."""
    dest_csv.parent.mkdir(parents=True, exist_ok=True)
    prefixes = tuple(f"1400000US{fips}".encode("ascii") for fips in county_fips_list)

    if not dest_csv.exists() or force:
        resp = requests.get(
            url,
            headers={"User-Agent": USER_AGENT},
            stream=True,
            timeout=180,
        )
        resp.raise_for_status()
        lines_iter = resp.iter_lines(chunk_size=1 << 20)

        header_raw = next(lines_iter)
        header_line = header_raw.decode("utf-8", errors="replace").lstrip("\ufeff")
        header = header_line.split("|")
        col_indices = [0]  # GEO_ID
        missing_cols = [c for c in keep_columns if c not in header]
        if missing_cols:
            raise ValueError(
                f"Schema mismatch for {url}: missing expected columns {missing_cols}"
            )
        for c in keep_columns:
            col_indices.append(header.index(c))

        rows_written = 0
        with dest_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["GEO_ID", *keep_columns])
            for raw_line in lines_iter:
                if raw_line.startswith(prefixes):
                    parts = raw_line.decode("utf-8", errors="replace").split("|")
                    writer.writerow([parts[i] for i in col_indices])
                    rows_written += 1

        downloaded_at = datetime.now(timezone.utc).isoformat()
    else:
        with dest_csv.open("r", encoding="utf-8") as f:
            rows_written = sum(1 for _ in f) - 1
        downloaded_at = datetime.fromtimestamp(
            dest_csv.stat().st_mtime, tz=timezone.utc
        ).isoformat()

    return {
        "url": url,
        "local_path": str(dest_csv.name),
        "bytes": dest_csv.stat().st_size,
        "sha256": sha256_file(dest_csv),
        "rows_extracted": rows_written,
        "columns": ["GEO_ID", *keep_columns],
        "downloaded_at_utc": downloaded_at,
    }


def extract_zip(zip_path: Path, extract_dir: Path) -> list[str]:
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
        return sorted(zf.namelist())


def fetch_all(config_path: str | None = None, force: bool = False) -> dict[str, Any]:
    cfg = load_config(config_path)
    raw_dir = resolve_path(cfg["paths"]["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)

    county_fips_list = list(cfg["counties"].keys())
    ds = cfg["data_sources"]

    manifest: dict[str, Any] = {
        "project": cfg["project"]["name"],
        "geography": cfg["project"]["geography"],
        "counties": cfg["counties"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "sources": {},
    }

    # 1. TIGER/Line MA Tracts
    print("[1/3] Fetching US Census TIGER/Line 2023 MA tract boundaries...")
    tiger_zip = raw_dir / f"cb_{ds['tiger_year']}_25_tract_500k.zip"
    tiger_meta = download_binary(ds["tiger_tract_url"], tiger_zip, force=force)
    tiger_meta.update(
        {
            "vintage": str(ds["tiger_year"]),
            "license": "Public Domain (US Census Bureau)",
            "description": "Cartographic boundary shapefile for Massachusetts census tracts (1:500k).",
            "extracted_files": extract_zip(tiger_zip, raw_dir / "tiger_tracts"),
        }
    )
    manifest["sources"]["tiger_tracts"] = tiger_meta

    # 2. IMLS Public Libraries Survey (PLS)
    print(f"[2/3] Fetching IMLS Public Libraries Survey ({ds['imls_pls_year']})...")
    imls_zip = raw_dir / f"pls_{ds['imls_pls_year'].lower()}_csv.zip"
    imls_meta = download_binary(ds["imls_pls_url"], imls_zip, force=force)
    imls_meta.update(
        {
            "vintage": ds["imls_pls_year"],
            "license": "Public Domain (Institute of Museum and Library Services)",
            "description": "IMLS Public Libraries Survey outlet and administrative entity CSVs.",
            "extracted_files": extract_zip(imls_zip, raw_dir / "imls_pls"),
        }
    )
    manifest["sources"]["imls_pls"] = imls_meta

    # 3. Census ACS 5-Year Table-Based Summary Files
    print(f"[3/3] Streaming US Census ACS 5-Year {ds['acs_year']} tables for Western MA...")
    acs_manifest: dict[str, Any] = {
        "vintage": f"{ds['acs_year']} ACS 5-Year (2019-2023)",
        "license": "Public Domain (US Census Bureau)",
        "tables": {},
    }
    for table_id, spec in ds["acs_tables"].items():
        url = f"{ds['acs_sf_base_url']}/{spec['filename']}"
        dest_csv = raw_dir / f"acs_{ds['acs_year']}_{table_id}_western_ma.csv"
        print(f"      -> {table_id} ({spec['filename']})")
        acs_manifest["tables"][table_id] = stream_filter_acs_table(
            url=url,
            dest_csv=dest_csv,
            keep_columns=spec["columns"],
            county_fips_list=county_fips_list,
            force=force,
        )
    manifest["sources"]["acs_5yr"] = acs_manifest

    manifest_path = raw_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Saved provenance manifest to {manifest_path}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch raw public datasets for AccessMap.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    parser.add_argument("--force", action="store_true", help="Re-download cached files.")
    args = parser.parse_args()
    fetch_all(config_path=args.config, force=args.force)


if __name__ == "__main__":
    main()
