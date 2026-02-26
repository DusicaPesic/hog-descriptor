from __future__ import annotations

import argparse
import time
from pathlib import Path
from multiprocessing import cpu_count

import numpy as np
from PIL import Image
from hog_core import (
    HOGConfig,
    hog_from_image_parallel,
    save_outputs,
)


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

def hog_parallel(image: np.ndarray, cfg: HOGConfig, workers: int):
    return hog_from_image_parallel(image, cfg, workers=workers)


def main():
    ap = argparse.ArgumentParser(description="Parallel HOG (multiprocessing)")
    ap.add_argument("--input", required=True, help="Image file or folder")
    ap.add_argument("--output", required=True, help="Output folder")
    ap.add_argument("--cell", type=int, default=8)
    ap.add_argument("--block", type=int, default=2)
    ap.add_argument("--bins", type=int, default=9)
    ap.add_argument("--workers", type=int, default=0, help="0 => cpu_count()")
    args = ap.parse_args()

    cfg = HOGConfig(cell_size=args.cell, block_size=args.block, num_bins=args.bins)

    input_path = Path(args.input)
    output_dir = Path(args.output)

    for img_path in iter_images(input_path):
        image = load_image(img_path)

        t0 = time.perf_counter()
        descriptor, state = hog_parallel(image, cfg, workers=args.workers)
        t1 = time.perf_counter()

        state["timing_seconds"] = {"total": float(t1 - t0)}
        save_outputs(output_dir, img_path.stem, descriptor, state)

        workers_used = args.workers or cpu_count()
        print(f"[PAR] {img_path.name} | descriptor_len={descriptor.size} | workers={workers_used} | time={t1 - t0:.4f}s")


if __name__ == "__main__":
    main()
