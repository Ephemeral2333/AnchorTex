#!/usr/bin/env python3
"""
Download Google Scanned Objects from Gazebo Fuel without using `gz fuel`.

The script uses the public Fuel REST API:
  https://fuel.gazebosim.org/1.0/<owner>/models
and downloads each model as a zip by appending `.zip` to the model URL.

Example:
  python scripts/download_gso_rest.py --query "Clock|Lunch|Lion" --limit 5
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory


DEFAULT_SERVER = "https://fuel.gazebosim.org"
DEFAULT_OWNER = "GoogleResearch"
DEFAULT_OUT = "datasets/google_scanned_objects/meshes/google_scanned_objects"


def quote_name(name: str) -> str:
    return urllib.parse.quote(name, safe="")


def request_json(url: str, timeout: int) -> list[dict] | None:
    req = urllib.request.Request(url, headers={"User-Agent": "PointDreamer-GSO-REST/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise


def request_json_with_retries(url: str, timeout: int, retries: int) -> list[dict] | None:
    for attempt in range(1, retries + 1):
        try:
            return request_json(url, timeout=timeout)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            print(f"  list request attempt {attempt}/{retries} failed: {exc}", file=sys.stderr)
            if attempt == retries:
                raise
            time.sleep(min(2 * attempt, 10))
    return None


def list_models(server: str, owner: str, timeout: int, page_size: int, retries: int) -> list[dict]:
    """Return all models for owner. Fuel paginates, so stop at the first empty page."""
    all_models: list[dict] = []
    seen_names: set[str] = set()

    for page in range(1, 10000):
        url = (
            f"{server.rstrip('/')}/1.0/{quote_name(owner)}/models"
            f"?page={page}&per_page={page_size}"
        )
        print(f"fetching page {page}...", flush=True)
        models = request_json_with_retries(url, timeout=timeout, retries=retries)
        if models is None:
            print(f"listed page {page}: end of list")
            break
        if not models:
            break

        new_count = 0
        for model in models:
            name = model.get("name")
            if not name or name in seen_names:
                continue
            seen_names.add(name)
            all_models.append(model)
            new_count += 1

        print(f"listed page {page}: {len(models)} models ({len(all_models)} total)", flush=True)
        if new_count == 0:
            break

    return all_models


def choose_models(
    models: list[dict],
    names: list[str],
    names_file: str | None,
    query: str | None,
    limit: int | None,
    download_all: bool,
) -> list[dict]:
    requested_names = list(names)
    if names_file:
        with open(names_file, "r", encoding="utf-8") as f:
            requested_names.extend(
                line.strip() for line in f if line.strip() and not line.strip().startswith("#")
            )

    by_name = {model["name"]: model for model in models if "name" in model}

    if requested_names:
        missing = [name for name in requested_names if name not in by_name]
        if missing:
            print("warning: these names were not found:", file=sys.stderr)
            for name in missing:
                print(f"  {name}", file=sys.stderr)
        selected = [by_name[name] for name in requested_names if name in by_name]
    elif query:
        pattern = re.compile(query, re.IGNORECASE)
        selected = [model for model in models if pattern.search(model.get("name", ""))]
    elif download_all:
        selected = models
    else:
        selected = models[: limit or 5]

    if limit is not None and not download_all:
        selected = selected[:limit]

    return selected


def download_file(url: str, dst: Path, timeout: int, retries: int) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")

    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "PointDreamer-GSO-REST/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as out:
                total = int(resp.headers.get("Content-Length") or 0)
                done = 0
                last_print = 0.0
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    done += len(chunk)
                    now = time.time()
                    if now - last_print > 1.0:
                        if total:
                            pct = done * 100.0 / total
                            print(f"  {done / 1e6:.1f}/{total / 1e6:.1f} MB ({pct:.1f}%)")
                        else:
                            print(f"  {done / 1e6:.1f} MB")
                        last_print = now
            tmp.replace(dst)
            return
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            print(f"  attempt {attempt}/{retries} failed: {exc}", file=sys.stderr)
            if attempt == retries:
                raise
            time.sleep(min(2 * attempt, 10))


def extract_zip(zip_path: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="gso_extract_") as tmp_name:
        tmp_dir = Path(tmp_name)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(tmp_dir)

        entries = [p for p in tmp_dir.iterdir() if p.name != "__MACOSX"]
        src = entries[0] if len(entries) == 1 and entries[0].is_dir() else tmp_dir

        for item in src.iterdir():
            target = dst_dir / item.name
            if target.exists():
                if target.is_dir():
                    shutil.rmtree(target)
                else:
                    target.unlink()
            shutil.move(str(item), str(target))


def fix_gso_texture_paths(model_dir: Path) -> None:
    """GSO OBJ files often reference texture.png next to model.mtl."""
    texture = model_dir / "materials" / "textures" / "texture.png"
    meshes_dir = model_dir / "meshes"
    if texture.exists() and meshes_dir.is_dir():
        target = meshes_dir / "texture.png"
        if not target.exists():
            shutil.copy2(texture, target)


def has_model_payload(path: Path) -> bool:
    return (
        (path / "model.sdf").exists()
        or (path / "model.config").exists()
        or any(path.glob("**/*.obj"))
        or any(path.glob("**/*.dae"))
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Download Google Scanned Objects via Fuel REST.")
    parser.add_argument("--server", default=DEFAULT_SERVER)
    parser.add_argument("--owner", default=DEFAULT_OWNER)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--zip-dir", default=None, help="Where to cache zip files. Default: <out>/.zips")
    parser.add_argument("--name", action="append", default=[], help="Exact model name. Can be repeated.")
    parser.add_argument("--names-file", default=None, help="One exact model name per line.")
    parser.add_argument("--query", default=None, help="Regex filter over model names, e.g. 'Clock|Lunch|Lion'.")
    parser.add_argument("--limit", type=int, default=5, help="Max downloads unless --all is set.")
    parser.add_argument("--all", action="store_true", help="Download every matching model.")
    parser.add_argument("--list-only", action="store_true")
    parser.add_argument("--page-size", type=int, default=100)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--force", action="store_true", help="Redownload even if extracted data exists.")
    parser.add_argument("--keep-zips", action="store_true")
    args = parser.parse_args()

    out = Path(args.out)
    zip_dir = Path(args.zip_dir) if args.zip_dir else out / ".zips"

    print(f"listing models from {args.server}/1.0/{args.owner}/models")
    models = list_models(args.server, args.owner, args.timeout, args.page_size, args.retries)
    selected = choose_models(models, args.name, args.names_file, args.query, args.limit, args.all)

    print(f"selected {len(selected)} model(s)")
    for model in selected:
        print(f"  {model['name']} ({model.get('filesize', 'unknown')} bytes)")

    if args.list_only:
        return 0

    out.mkdir(parents=True, exist_ok=True)
    zip_dir.mkdir(parents=True, exist_ok=True)

    for index, model in enumerate(selected, 1):
        name = model["name"]
        model_dir = out / name
        zip_path = zip_dir / f"{name}.zip"
        url = f"{args.server.rstrip('/')}/1.0/{quote_name(args.owner)}/models/{quote_name(name)}.zip"

        print(f"[{index}/{len(selected)}] {name}")
        if model_dir.exists() and has_model_payload(model_dir) and not args.force:
            print(f"  skip existing {model_dir}")
            continue

        print(f"  downloading {url}")
        download_file(url, zip_path, args.timeout, args.retries)
        print(f"  extracting to {model_dir}")
        extract_zip(zip_path, model_dir)
        fix_gso_texture_paths(model_dir)

        if not args.keep_zips:
            zip_path.unlink(missing_ok=True)

    print("done")
    print(f"models saved under: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
