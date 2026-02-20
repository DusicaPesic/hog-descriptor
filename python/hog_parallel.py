from __future__ import annotations

import argparse
import time
from pathlib import Path
from multiprocessing import Pool, cpu_count

import numpy as np
from PIL import Image
from matplotlib import pyplot as plt
from hog_core import (
    HOGConfig,
    to_grayscale,
    compute_gradients,
    compute_cell_histogram_range,
    normalize_blocks,
    save_outputs,
    asdict,
    visualize_cell_histograms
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

# Splits the total number of cell rows into nearly equal ranges to ensure balanced workload between workers.
def split_ranges(total_rows: int, chunks: int):

    chunks = max(1, min(chunks, total_rows))
    chunk_size = total_rows // chunks
    extra = total_rows % chunks

    ranges = []
    start = 0
    for i in range(chunks):
        size = chunk_size + (1 if i < extra else 0)
        end = start + size
        if start != end:
            ranges.append((start, end))
        start = end
    return ranges

# Worker function that computes cell histograms for a dedicated row range.
# Returns the starting row index and the corresponding partial histogram block.
def _worker_process_range(args):

    magnitude, angle, cfg_dict, start_row, end_row = args
    cfg = HOGConfig(**cfg_dict)
    partial_hist = compute_cell_histogram_range(magnitude, angle, cfg, start_row, end_row)
    return start_row, partial_hist


def hog_parallel(image: np.ndarray, cfg: HOGConfig, workers: int):

    #convert image to grayscale
    gray = to_grayscale(image)

    # compute gradient magnitudes and orientations
    _, _, magnitude, angle = compute_gradients(gray)

    # calculate size of cells grid
    num_cell_rows = magnitude.shape[0] // cfg.cell_size
    num_cell_cols = magnitude.shape[1] // cfg.cell_size

    workers = workers or cpu_count()
    workers = max(1, min(workers, num_cell_rows))

    # divide the cell grid into row ranges to distribute work between processes
    ranges = split_ranges(num_cell_rows, workers)

    cfg_dict = {
        "cell_size": cfg.cell_size,
        "block_size": cfg.block_size,
        "num_bins": cfg.num_bins,
        "eps": cfg.eps,
    }

    # prepare arguments for tasks
    tasks = [(magnitude, angle, cfg_dict, s, e) for (s, e) in ranges]

    # assign tasks to worker processes for parallel execution
    with Pool(processes=workers) as pool:
        parts = pool.map(_worker_process_range, tasks)

    # merge all partial histograms into the full 3D histogram grid
    parts.sort(key=lambda x: x[0])
    cell_hist = np.zeros((num_cell_rows, num_cell_cols, cfg.num_bins), dtype=np.float32)
    for start_row, partial in parts:
        cell_hist[start_row:start_row + partial.shape[0], :, :] = partial

    # visualize
    # vis = visualize_cell_histograms(cell_hist)
    # plt.imshow(vis, cmap='gray')
    # plt.title("HOG Cell Histograms")
    # plt.axis("off")
    # plt.show()

    # normalize blocks into final HOG descriptor
    descriptor = normalize_blocks(cell_hist, cfg)

    state = {
        "phases": {
            "cells_parallel": {
                "workers": int(workers),
                "ranges": [list(r) for r in ranges],
                "cell_hist_shape": list(cell_hist.shape),
                "hist_sum": float(np.sum(cell_hist)),
            },
            "blocks": {
                "descriptor_length": int(descriptor.size),
                "descriptor_l2": float(np.linalg.norm(descriptor)),
            },
        },
        "config": asdict(cfg),
    }

    return descriptor, state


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
