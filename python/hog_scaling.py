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


def run_seq_samples(images: list[np.ndarray], cfg: HOGConfig, repeats: int) -> list[float]:
    samples: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for img in images:
            hog_from_image(img, cfg)
        samples.append(time.perf_counter() - t0)
    return samples


def run_par_samples(images: list[np.ndarray], cfg: HOGConfig, repeats: int, workers: int) -> list[float]:
    samples: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for img in images:
            hog_parallel(img, cfg, workers=workers)
        samples.append(time.perf_counter() - t0)
    return samples


def _percentile(sorted_values: list[float], p: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (len(sorted_values) - 1) * p
    lower = int(np.floor(pos))
    upper = int(np.ceil(pos))
    if lower == upper:
        return sorted_values[lower]
    frac = pos - lower
    return sorted_values[lower] * (1.0 - frac) + sorted_values[upper] * frac


def timing_stats(samples: list[float]) -> dict:
    mean = float(np.mean(samples)) if samples else 0.0
    std = float(np.std(samples)) if samples else 0.0
    min_v = float(np.min(samples)) if samples else 0.0
    max_v = float(np.max(samples)) if samples else 0.0

    sorted_samples = sorted(samples)
    q1 = _percentile(sorted_samples, 0.25)
    q3 = _percentile(sorted_samples, 0.75)
    iqr = q3 - q1
    low = q1 - 1.5 * iqr
    high = q3 + 1.5 * iqr
    outliers = [v for v in samples if v < low or v > high]

    return {
        "mean_s": mean,
        "std_s": std,
        "min_s": min_v,
        "max_s": max_v,
        "samples_s": samples,
        "outlier_low_s": low,
        "outlier_high_s": high,
        "outliers_s": outliers,
        "outlier_count": len(outliers),
    }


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
    seq_strong_samples = run_seq_samples(strong_images, cfg, args.repeats)
    seq_strong_stats = timing_stats(seq_strong_samples)
    seq_strong_mean = seq_strong_stats["mean_s"]

    strong_results = []
    for workers in strong_workers:
        par_samples = run_par_samples(strong_images, cfg, args.repeats, workers)
        par_stats = timing_stats(par_samples)
        par_mean = par_stats["mean_s"]
        speedup = seq_strong_mean / par_mean
        strong_results.append(
            {
                "workers": workers,
                "images": strong_count,
                "t_seq_s": seq_strong_mean,
                "t_par_s": par_mean,
                "speedup": speedup,
                "efficiency": speedup / workers,
                "seq_stats": seq_strong_stats,
                "par_stats": par_stats,
            }
        )

    weak_results = []
    for workers in weak_workers:
        n_images = args.weak_base_images * workers
        subset = images[:n_images]
        seq_samples = run_seq_samples(subset, cfg, args.repeats)
        par_samples = run_par_samples(subset, cfg, args.repeats, workers)
        seq_stats = timing_stats(seq_samples)
        par_stats = timing_stats(par_samples)
        seq_mean = seq_stats["mean_s"]
        par_mean = par_stats["mean_s"]
        speedup = seq_mean / par_mean
        weak_results.append(
            {
                "workers": workers,
                "images": n_images,
                "t_seq_s": seq_mean,
                "t_par_s": par_mean,
                "speedup": speedup,
                "efficiency": speedup / workers,
                "seq_stats": seq_stats,
                "par_stats": par_stats,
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
