from __future__ import annotations

import argparse
import json
import time
from multiprocessing import cpu_count
from pathlib import Path

import numpy as np
from PIL import Image

from hog_core import HOGConfig, hog_from_image
from hog_parallel import hog_parallel


def load_image(path: Path) -> np.ndarray:
    return np.array(Image.open(path))


def iter_images(path: Path):
    if path.is_file():
        yield path
        return

    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    for p in sorted(path.rglob("*")):
        if p.suffix.lower() in exts:
            yield p


def parse_workers_csv(csv: str) -> list[int]:
    values: list[int] = []
    for raw in csv.split(","):
        s = raw.strip()
        if not s:
            continue
        w = int(s)
        if w <= 0:
            raise ValueError(f"Workers value must be > 0, got {w}")
        values.append(w)
    if not values:
        raise ValueError("Workers list is empty")
    return values


def run_seq(images: list[np.ndarray], cfg: HOGConfig, repeats: int) -> float:
    total = 0.0
    for _ in range(repeats):
        t0 = time.perf_counter()
        for img in images:
            hog_from_image(img, cfg)
        total += time.perf_counter() - t0
    return total / repeats


def run_par(images: list[np.ndarray], cfg: HOGConfig, repeats: int, workers: int) -> float:
    total = 0.0
    for _ in range(repeats):
        t0 = time.perf_counter()
        for img in images:
            hog_parallel(img, cfg, workers=workers)
        total += time.perf_counter() - t0
    return total / repeats


def main():
    ap = argparse.ArgumentParser(description="Strong/weak scaling experiments for Python HOG")
    ap.add_argument("--input", required=True, help="Image file or folder")
    ap.add_argument("--output", required=True, help="Output JSON report path")
    ap.add_argument("--cell", type=int, default=8)
    ap.add_argument("--block", type=int, default=2)
    ap.add_argument("--bins", type=int, default=9)
    ap.add_argument("--strong-workers", default="1,2,4,8")
    ap.add_argument("--weak-workers", default="1,2,4,8")
    ap.add_argument("--weak-base-images", type=int, default=10, help="Images per worker in weak scaling")
    ap.add_argument("--strong-images", type=int, default=0, help="0 => all input images")
    ap.add_argument("--repeats", type=int, default=1)
    args = ap.parse_args()

    if args.repeats < 1:
        raise ValueError("--repeats must be >= 1")
    if args.weak_base_images < 1:
        raise ValueError("--weak-base-images must be >= 1")

    cfg = HOGConfig(cell_size=args.cell, block_size=args.block, num_bins=args.bins)
    strong_workers = parse_workers_csv(args.strong_workers)
    weak_workers = parse_workers_csv(args.weak_workers)

    input_path = Path(args.input)
    paths = list(iter_images(input_path))
    if not paths:
        raise ValueError(f"No images found in {input_path}")

    strong_count = len(paths) if args.strong_images == 0 else min(args.strong_images, len(paths))
    max_weak_needed = max(weak_workers) * args.weak_base_images
    if len(paths) < max_weak_needed:
        raise ValueError(
            f"Not enough images for weak scaling. Need {max_weak_needed}, found {len(paths)}"
        )

    images = [load_image(p) for p in paths]

    strong_images = images[:strong_count]
    seq_strong = run_seq(strong_images, cfg, args.repeats)

    strong_results = []
    for workers in strong_workers:
        par_t = run_par(strong_images, cfg, args.repeats, workers)
        speedup = seq_strong / par_t
        strong_results.append(
            {
                "workers": workers,
                "images": strong_count,
                "t_seq_s": seq_strong,
                "t_par_s": par_t,
                "speedup": speedup,
                "efficiency": speedup / workers,
            }
        )

    weak_results = []
    for workers in weak_workers:
        n_images = args.weak_base_images * workers
        subset = images[:n_images]
        seq_t = run_seq(subset, cfg, args.repeats)
        par_t = run_par(subset, cfg, args.repeats, workers)
        speedup = seq_t / par_t
        weak_results.append(
            {
                "workers": workers,
                "images": n_images,
                "t_seq_s": seq_t,
                "t_par_s": par_t,
                "speedup": speedup,
                "efficiency": speedup / workers,
            }
        )

    report = {
        "meta": {
            "input": str(input_path),
            "total_images_loaded": len(images),
            "repeats": args.repeats,
            "cpu_logical": cpu_count(),
        },
        "config": {
            "cell_size": cfg.cell_size,
            "block_size": cfg.block_size,
            "num_bins": cfg.num_bins,
            "eps": cfg.eps,
        },
        "strong_scaling": {
            "fixed_images": strong_count,
            "results": strong_results,
        },
        "weak_scaling": {
            "base_images_per_worker": args.weak_base_images,
            "results": weak_results,
        },
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"Saved scaling report to {output_path}")


if __name__ == "__main__":
    main()
