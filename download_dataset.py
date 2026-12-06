#!/usr/bin/env python3
"""Download, extract and verify the RealSign Indian Sign Language alphabet dataset.

The dataset lives in a GitHub repository and is stored there with Git LFS
(a 657 MB ``Dataset.zip``).  GitHub's raw endpoint returns only the 134-byte LFS
pointer, so the actual object is fetched from the LFS media endpoint.

Usage
-----
    python download_dataset.py            # download (if needed), extract, verify
    python download_dataset.py --verify   # only verify an existing extraction

The script never fabricates labels or images: it only unpacks what the authors
published and reports what it finds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
CACHE_DIR = PROJECT_ROOT / ".cache"
ZIP_PATH = CACHE_DIR / "Dataset.zip"
DATASET_DIR = PROJECT_ROOT / "dataset"

# Git LFS media endpoint (the raw endpoint only serves the LFS pointer).
DATASET_URL = (
    "https://media.githubusercontent.com/media/RealSign62/"
    "RealSign-Indian-Sign-Language-Dataset/main/Dataset.zip"
)
# sha256 of the LFS object, taken from the pointer file in the repository.
EXPECTED_SHA256 = "008cae248e346b8c31fbbea057fcc3f69c6909d29a88e6bb1fb0369f528de2b5"
EXPECTED_BYTES = 656_689_688

CLASSES = [chr(c) for c in range(ord("A"), ord("Z") + 1)]

# Folder names used inside Dataset.zip -> canonical split names we use locally.
SPLIT_ALIASES = {
    "training": "train",
    "train": "train",
    "validation": "val",
    "valid": "val",
    "val": "val",
    "testing": "test",
    "test": "test",
}


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def download() -> Path:
    """Download Dataset.zip from the LFS media endpoint, with integrity check."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    if ZIP_PATH.exists():
        size = ZIP_PATH.stat().st_size
        if size == EXPECTED_BYTES and sha256_of(ZIP_PATH) == EXPECTED_SHA256:
            print(f"[download] reuse verified archive ({size/1e6:.0f} MB)")
            return ZIP_PATH
        print(f"[download] existing archive is not the expected object, re-downloading")
        ZIP_PATH.unlink()

    print(f"[download] fetching {EXPECTED_BYTES/1e6:.0f} MB from GitHub LFS ...")
    import urllib.request

    tmp = ZIP_PATH.with_suffix(".part")
    with urllib.request.urlopen(DATASET_URL, timeout=120) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1 << 20)
    tmp.replace(ZIP_PATH)

    size = ZIP_PATH.stat().st_size
    digest = sha256_of(ZIP_PATH)
    if size != EXPECTED_BYTES or digest != EXPECTED_SHA256:
        raise RuntimeError(
            f"downloaded archive failed integrity check (bytes={size}, sha256={digest})"
        )
    print("[download] integrity OK (sha256 matches the LFS pointer)")
    return ZIP_PATH


def extract(zip_path: Path) -> Path:
    """Extract the archive into dataset/ and flatten the top-level wrapper dir."""
    if (DATASET_DIR / "train").exists() and (DATASET_DIR / "test").exists():
        print("[extract] dataset/ already extracted, skipping")
        return DATASET_DIR

    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    staging = DATASET_DIR / "_extracted"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir()

    print("[extract] unpacking archive ...")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(staging)

    # The zip contains a single wrapper directory; look one or two levels deep.
    roots = [p for p in staging.iterdir() if p.is_dir()]
    source = staging
    for candidate in (roots[0] if len(roots) == 1 else staging, *roots):
        names = {p.name.lower() for p in candidate.iterdir() if p.is_dir()}
        if names & set(SPLIT_ALIASES):
            source = candidate
            break

    for entry in sorted(source.iterdir()):
        if not entry.is_dir():
            continue
        target_name = SPLIT_ALIASES.get(entry.name.lower())
        if target_name is None:
            # e.g. the "Letters" visualisation folder -- keep it separate.
            target_name = f"extra_{entry.name.lower()}"
        target = DATASET_DIR / target_name
        if target.exists():
            shutil.rmtree(target)
        shutil.move(str(entry), str(target))

    shutil.rmtree(staging, ignore_errors=True)
    print("[extract] done ->", DATASET_DIR)
    return DATASET_DIR


def list_images(directory: Path) -> list[Path]:
    """Real image files only (macOS writes ``._*`` AppleDouble stubs on exFAT)."""
    return sorted(
        p for p in directory.rglob("*")
        if p.is_file() and not p.name.startswith(".")
        and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )


def check_split(split_dir: Path) -> dict:
    """Count files, detect unreadable images and inter-split duplicates."""
    import cv2
    import numpy as np

    counts: dict[str, int] = {}
    dims: dict[str, int] = {}
    corrupt: list[str] = []
    # Cheap perceptual fingerprint: 16x16 grey thumbnail -> hash. Catches
    # re-encoded duplicates that an md5 of the file would miss.
    fingerprints: dict[str, list[str]] = {}

    def inspect(item):
        path = item
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            return path, None, None, None
        h, w = img.shape[:2]
        small = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (16, 16))
        fp = hashlib.md5(small.tobytes()).hexdigest()
        return path, (w, h), fp, path.parent.name

    files = list_images(split_dir)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for path, size, fp, label in pool.map(inspect, files):
            if size is None:
                corrupt.append(str(path.relative_to(split_dir)))
                continue
            counts[label] = counts.get(label, 0) + 1
            dims[f"{size[0]}x{size[1]}"] = dims.get(f"{size[0]}x{size[1]}", 0) + 1
            fingerprints.setdefault(fp, []).append(label)

    duplicates = {
        fp: labels for fp, labels in fingerprints.items() if len(labels) > 1
    }
    return {
        "files": len(files),
        "counts": counts,
        "dimensions": dims,
        "corrupt": corrupt,
        "duplicate_fingerprints": duplicates,
        "fingerprints": fingerprints,
    }


def verify() -> dict:
    report: dict = {"root": str(DATASET_DIR), "splits": {}}
    print("\n=== dataset verification ===")

    stats = {}
    for split in ("train", "val", "test"):
        split_dir = DATASET_DIR / split
        if not split_dir.is_dir():
            raise SystemExit(f"[verify] missing split directory: {split_dir}")
        info = check_split(split_dir)
        stats[split] = info
        labels = sorted(info["counts"])
        print(f"\n[{split}] {info['files']} images in {len(labels)} class folders")
        print(f"        classes: {', '.join(labels)}")
        print(f"        per-class counts: min={min(info['counts'].values())} "
              f"max={max(info['counts'].values())}")
        top_sizes = sorted(info["dimensions"].items(), key=lambda kv: -kv[1])[:4]
        print(f"        {len(info['dimensions'])} distinct image sizes, most common: "
              + ", ".join(f"{wh} ({n})" for wh, n in top_sizes))
        if info["corrupt"]:
            print(f"        !! {len(info['corrupt'])} unreadable files")
        print(f"        duplicate images inside split: {len(info['duplicate_fingerprints'])}")
        report["splits"][split] = {
            "files": info["files"],
            "num_classes": len(labels),
            "classes": labels,
            "counts": info["counts"],
            "dimensions": info["dimensions"],
            "corrupt": info["corrupt"],
            "duplicates_within_split": len(info["duplicate_fingerprints"]),
        }

        missing = [c for c in CLASSES if c not in info["counts"]]
        if missing:
            raise SystemExit(f"[verify] {split} is missing classes: {missing}")

    # Cross-split fingerprint overlap == potential data leakage.
    leakage = {}
    train_fp = stats["train"]["fingerprints"]
    for other in ("val", "test"):
        shared = set(train_fp) & set(stats[other]["fingerprints"])
        leakage[f"train_vs_{other}"] = len(shared)
        print(f"\n[leakage] identical image fingerprints shared by train and {other}: {len(shared)}")
    shared = set(stats["val"]["fingerprints"]) & set(stats["test"]["fingerprints"])
    leakage["val_vs_test"] = len(shared)
    print(f"[leakage] identical image fingerprints shared by val and test: {len(shared)}")
    report["leakage"] = leakage

    extra = sorted(p.name for p in DATASET_DIR.iterdir() if p.is_dir() and p.name.startswith("extra_"))
    if extra:
        report["extra_folders"] = extra

    report_path = DATASET_DIR / "dataset_summary.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(f"\n[verify] summary written to {report_path.relative_to(PROJECT_ROOT)}")

    total = sum(s["files"] for s in report["splits"].values())
    print(f"[verify] total images: {total} across 26 classes and 3 splits")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="skip download/extract, just verify")
    args = parser.parse_args()

    if not args.verify:
        try:
            zip_path = download()
        except Exception as exc:  # noqa: BLE001 - surface the real reason to the user
            print(f"[download] FAILED: {exc}", file=sys.stderr)
            print(
                "[download] The RealSign archive could not be fetched. "
                "Check your network/proxy, or download Dataset.zip manually from\n"
                "  https://github.com/RealSign62/RealSign-Indian-Sign-Language-Dataset\n"
                f"and place it at {ZIP_PATH}, then re-run this script.",
                file=sys.stderr,
            )
            return 1
        extract(zip_path)

    verify()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
