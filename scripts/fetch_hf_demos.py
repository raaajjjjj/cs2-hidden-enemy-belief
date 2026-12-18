"""Download pro CS2 .dem files from blanchon/opencs2_dataset_demo (catalog-backed)."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import urllib.request
from pathlib import Path

HF_TREE_URL = "https://huggingface.co/api/datasets/blanchon/opencs2_dataset_demo/tree/main/demos"
HF_RAW_BASE = "https://huggingface.co/datasets/blanchon/opencs2_dataset_demo/resolve/main"


def _get_json(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "cs2-belief-research"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def discover_from_catalog(catalog_path: Path, min_rounds: int) -> list[str]:
    paths: list[str] = []
    with open(catalog_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if int(row.get("rounds_played", 0) or 0) < min_rounds:
                continue
            fn = row.get("file_name", "").strip()
            if fn.endswith(".dem"):
                paths.append(fn)
    return paths


def discover_from_api(maps: set[str], limit: int) -> list[str]:
    shards = _get_json(HF_TREE_URL)
    found: list[str] = []
    for shard in shards:
        if shard.get("type") != "directory":
            continue
        matches = _get_json(
            f"https://huggingface.co/api/datasets/blanchon/opencs2_dataset_demo/tree/main/{shard['path']}"
        )
        for match_dir in matches:
            if match_dir.get("type") != "directory":
                continue
            files = _get_json(
                f"https://huggingface.co/api/datasets/blanchon/opencs2_dataset_demo/tree/main/{match_dir['path']}"
            )
            for f in files:
                path = f.get("path", "")
                if not path.endswith(".dem"):
                    continue
                if any(m.replace("de_", "") in path.lower() for m in maps):
                    found.append(path)
                    if len(found) >= limit * 2:
                        return found
    return found


def download_file(remote_path: str, out_dir: Path) -> bool:
    filename = Path(remote_path).name
    dest = out_dir / filename
    if dest.exists() and dest.stat().st_size > 1024 * 1024:
        print(f"[skip]  {filename} ({dest.stat().st_size / (1024 * 1024):.1f} MB)", flush=True)
        return True

    tmp_dest = out_dir / f"{filename}.part"
    url = f"{HF_RAW_BASE}/{remote_path}"
    print(f"[start] {filename}", flush=True)
    curl_bin = shutil.which("curl") or shutil.which("curl.exe")
    if curl_bin is not None:
        cmd = [
            curl_bin,
            "-sSL",
            "-C",
            "-",
            "--fail",
            "--retry",
            "2",
            "--retry-delay",
            "3",
            "--retry-all-errors",
            "--connect-timeout",
            "15",
            "--max-time",
            "240",
            "--speed-limit",
            "25000",
            "--speed-time",
            "20",
            "-o",
            str(tmp_dest),
            url,
        ]
        res = subprocess.run(cmd)
        if res.returncode != 0:
            print(f"[fail]  {filename} (curl exit {res.returncode})", flush=True)
            if tmp_dest.exists():
                tmp_dest.unlink()
            return False
    else:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "cs2-belief-research"})
            with urllib.request.urlopen(req, timeout=240) as resp, open(tmp_dest, "wb") as out_f:
                shutil.copyfileobj(resp, out_f, length=1024 * 1024)
        except Exception as exc:
            print(f"[fail]  {filename} (urllib error: {exc})", flush=True)
            if tmp_dest.exists():
                tmp_dest.unlink()
            return False
    tmp_dest.replace(dest)
    print(f"[done]  {filename} ({dest.stat().st_size / (1024 * 1024):.1f} MB)", flush=True)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch ungated pro CS2 .dem files from Hugging Face.")
    parser.add_argument("--maps", nargs="+", default=["de_mirage"], help="Maps to filter if no catalog given")
    parser.add_argument("--catalog", type=Path, default=Path("data/metadata/mirage_catalog.csv"))
    parser.add_argument("--min-rounds", type=int, default=16)
    parser.add_argument("--limit", type=int, default=30, help="Target total number of .dem files")
    parser.add_argument("--out-dir", type=Path, default=Path("data/demos"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.catalog.exists():
        candidates = discover_from_catalog(args.catalog, args.min_rounds)
        print(f"Loaded {len(candidates)} catalog candidates (rounds >= {args.min_rounds}).", flush=True)
    else:
        candidates = discover_from_api({m.lower() for m in args.maps}, args.limit)
        print(f"Discovered {len(candidates)} API candidates.", flush=True)

    done_count = len([p for p in args.out_dir.glob("*.dem") if p.stat().st_size > 1024 * 1024])
    for rp in candidates:
        if done_count >= args.limit:
            break
        if (args.out_dir / Path(rp).name).exists():
            continue
        if download_file(rp, args.out_dir):
            done_count += 1
    print(f"Finished with {done_count} demos in {args.out_dir}.", flush=True)


if __name__ == "__main__":
    main()
