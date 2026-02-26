from __future__ import annotations
import numpy as np
import json
from multiprocessing import Pool, cpu_count
from dataclasses import dataclass, asdict
from typing import Dict, Any
from pathlib import Path


# HOG Configuration
@dataclass
class HOGConfig:
    cell_size: int = 8           # size of one cell in pixels (e.g., 8x8)
    block_size: int = 2          # number of cells per block (e.g., 2x2)
    num_bins: int = 9            # number of orientation bins
    eps: float = 1e-6            # small constant to avoid division by zero


# Convert image to grayscale uint8
def to_grayscale(image: np.ndarray) -> np.ndarray:

    if image.ndim == 2:
        return image.astype(np.uint8)

    rgb = image[:, :, :3].astype(np.float32)
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    return gray.astype(np.uint8)


# Compute image gradients (magnitude + angle)
def compute_gradients(gray: np.ndarray):

    padded = np.pad(gray.astype(np.float32), ((1, 1), (1, 1)), mode="edge")

    # gradient across x-axis
    grad_x = padded[1:-1, 2:] - padded[1:-1, :-2]

    # gradient across y-axis
    grad_y = padded[2:, 1:-1] - padded[:-2, 1:-1]

    # gradient magnitude
    magnitude = np.sqrt(grad_x**2 + grad_y**2)

    # direction in degrees
    angle = np.degrees(np.arctan2(grad_y, grad_x)) % 360

    return grad_x, grad_y, magnitude, angle


# Add a pixel contribution to a cell histogram (with linear interpolation)
def add_pixel_to_histogram(
    cell_hist: np.ndarray,
    mag_value: float,
    ang_value: float,
    num_bins: int,
    bin_width: float,
):

    # e.g., angle=25°, bin_width=20°, 25/20 = 1.25, 75% magnitude adds to lower and 25% to upper bin
    bin_float = ang_value / bin_width

    lower_bin = int(np.floor(bin_float))
    fraction = bin_float - lower_bin
    upper_bin = (lower_bin + 1) % num_bins

    # weight assinged to lower and upper bins
    lower_weight = 1.0 - fraction
    upper_weight = fraction

    # add weighted magnitude to bins
    cell_hist[lower_bin] += mag_value * lower_weight
    cell_hist[upper_bin] += mag_value * upper_weight


# Compute histogram for a single cell
def compute_cell_histogram(
    pixel_magnitudes: np.ndarray,
    pixel_angles: np.ndarray,
    cfg: HOGConfig
) -> np.ndarray:

    num_bins = cfg.num_bins
    bin_width = 180.0 / num_bins

    cell_hist = np.zeros(num_bins, dtype=np.float32)

    for mag_value, ang_value in zip(pixel_magnitudes, pixel_angles):
        ang_value = ang_value % 180.0
        add_pixel_to_histogram(cell_hist, float(mag_value), float(ang_value), num_bins, bin_width)

    return cell_hist


# Compute histograms for a range of cell rows
# Returns a 3D array shaped: (num_rows, num_columns, num_bins)
def compute_cell_histogram_range(
    magnitude, angle, cfg: HOGConfig, row_start: int, row_end: int
):

    cell_w = magnitude.shape[1] // cfg.cell_size

    # histogram grid: height × width × bins
    hist = np.zeros((row_end - row_start, cell_w, cfg.num_bins), dtype=np.float32)

    for cell_y in range(row_start, row_end):
        for cell_x in range(cell_w):

            # get pixel boundaries for the current cell
            cell_start_y = cell_y * cfg.cell_size
            cell_end_y   = cell_start_y + cfg.cell_size
            cell_start_x = cell_x * cfg.cell_size
            cell_end_x   = cell_start_x + cfg.cell_size

            # take magnitudes and angles of the cell's pixels
            magnitudes = magnitude[cell_start_y:cell_end_y, cell_start_x:cell_end_x].flatten()
            angles     = angle[cell_start_y:cell_end_y, cell_start_x:cell_end_x].flatten()

            # compute histogram for this cell
            cell_hist = compute_cell_histogram(magnitudes, angles, cfg)

            # store result
            hist[cell_y - row_start, cell_x] = cell_hist

    return hist


def split_ranges(total_rows: int, chunks: int) -> list[tuple[int, int]]:
    if total_rows <= 0:
        return []

    chunks = max(1, min(chunks, total_rows))
    chunk_size = total_rows // chunks
    extra = total_rows % chunks

    ranges: list[tuple[int, int]] = []
    start = 0
    for i in range(chunks):
        size = chunk_size + (1 if i < extra else 0)
        end = start + size
        if start != end:
            ranges.append((start, end))
        start = end
    return ranges


def _compute_gradients_range(
    gray_f32: np.ndarray, row_start: int, row_end: int
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    padded = np.pad(gray_f32, ((1, 1), (1, 1)), mode="edge")
    local_start = row_start
    local_end = row_end
    grad_x = padded[local_start + 1 : local_end + 1, 2:] - padded[local_start + 1 : local_end + 1, :-2]
    grad_y = padded[local_start + 2 : local_end + 2, 1:-1] - padded[local_start : local_end, 1:-1]
    magnitude = np.sqrt(grad_x**2 + grad_y**2)
    angle = np.degrees(np.arctan2(grad_y, grad_x)) % 360
    return row_start, grad_x.astype(np.float32), grad_y.astype(np.float32), magnitude.astype(np.float32), angle.astype(np.float32)


def _worker_gradients(args):
    gray_f32, row_start, row_end = args
    return _compute_gradients_range(gray_f32, row_start, row_end)


def _worker_cells(args):
    magnitude, angle, cfg_dict, row_start, row_end = args
    cfg = HOGConfig(**cfg_dict)
    partial_hist = compute_cell_histogram_range(magnitude, angle, cfg, row_start, row_end)
    return row_start, partial_hist


def normalize_blocks_range(cell_hist: np.ndarray, cfg: HOGConfig, row_start: int, row_end: int) -> np.ndarray:
    num_cells_y, num_cells_x, num_bins = cell_hist.shape
    bs = cfg.block_size
    blocks_x = num_cells_x - bs + 1
    if blocks_x <= 0 or row_end <= row_start:
        return np.zeros((0,), dtype=np.float32)

    descriptor_parts = []
    for by in range(row_start, row_end):
        for bx in range(blocks_x):
            block = cell_hist[by : by + bs, bx : bx + bs].reshape(-1).astype(np.float32)
            norm = np.sqrt(np.sum(block * block) + cfg.eps)
            descriptor_parts.append(block / norm)

    if not descriptor_parts:
        return np.zeros((0,), dtype=np.float32)
    return np.concatenate(descriptor_parts).astype(np.float32)


def _worker_blocks(args):
    cell_hist, cfg_dict, row_start, row_end = args
    cfg = HOGConfig(**cfg_dict)
    partial_desc = normalize_blocks_range(cell_hist, cfg, row_start, row_end)
    return row_start, partial_desc


# Block normalization
def normalize_blocks(cell_hist, cfg: HOGConfig):

    num_cells_y, num_cells_x, num_bins = cell_hist.shape
    block_size = cfg.block_size

    descriptor_parts = []

    for by in range(num_cells_y - block_size + 1):
        for bx in range(num_cells_x - block_size + 1):

            # extract block of cells
            block = cell_hist[
                by : by + block_size,
                bx : bx + block_size
            ].reshape(-1).astype(np.float32)

            # normalization
            norm = np.sqrt(np.sum(block * block) + cfg.eps)
            block_normalized = block / norm

            descriptor_parts.append(block_normalized)

    # concatenate all normalized blocks into final HOG descriptor (1D)
    if not descriptor_parts:
        return np.zeros((0,), dtype=np.float32)
    return np.concatenate(descriptor_parts).astype(np.float32)


# Helpers
def hog_from_image(image: np.ndarray, cfg: HOGConfig) -> tuple[np.ndarray, dict]:

    # convert image to grayscale
    gray = to_grayscale(image)

    # compute gradient magnitudes and orientations
    _, _, magnitude, angle = compute_gradients(gray)

    # compute histograms for all cells in the image
    num_cell_rows = magnitude.shape[0] // cfg.cell_size
    cell_hist = compute_cell_histogram_range(magnitude, angle, cfg, 0, num_cell_rows)

    # normalize blocks into final HOG descriptor
    descriptor = normalize_blocks(cell_hist, cfg)

    state = {
        "phases": {
            "gradients": {
                "mean_magnitude": float(np.mean(magnitude)),
                "max_magnitude": float(np.max(magnitude)),
            },
            "cells": {
                "cell_hist_shape": list(cell_hist.shape),
                "hist_sum": float(np.sum(cell_hist)),
                "hist_max": float(np.max(cell_hist)),
            },
            "blocks": {
                "descriptor_length": int(descriptor.size),
                "descriptor_l2": float(np.linalg.norm(descriptor)),
            },
        },
        "config": asdict(cfg),
    }
    return descriptor, state


def hog_from_image_parallel(image: np.ndarray, cfg: HOGConfig, workers: int = 0) -> tuple[np.ndarray, dict]:
    gray = to_grayscale(image)
    gray_f32 = gray.astype(np.float32)
    h, w = gray_f32.shape

    workers_used = workers or cpu_count()
    workers_used = max(1, min(workers_used, h))

    cfg_dict = {
        "cell_size": cfg.cell_size,
        "block_size": cfg.block_size,
        "num_bins": cfg.num_bins,
        "eps": cfg.eps,
    }

    grad_ranges = split_ranges(h, workers_used)

    with Pool(processes=workers_used) as pool:
        grad_tasks = [(gray_f32, s, e) for (s, e) in grad_ranges]
        grad_parts = pool.map(_worker_gradients, grad_tasks)
        grad_parts.sort(key=lambda x: x[0])

        gx = np.zeros((h, w), dtype=np.float32)
        gy = np.zeros((h, w), dtype=np.float32)
        magnitude = np.zeros((h, w), dtype=np.float32)
        angle = np.zeros((h, w), dtype=np.float32)

        for start_row, gx_part, gy_part, mag_part, ang_part in grad_parts:
            rows = gx_part.shape[0]
            end_row = start_row + rows
            gx[start_row:end_row, :] = gx_part
            gy[start_row:end_row, :] = gy_part
            magnitude[start_row:end_row, :] = mag_part
            angle[start_row:end_row, :] = ang_part

        num_cell_rows = magnitude.shape[0] // cfg.cell_size
        num_cell_cols = magnitude.shape[1] // cfg.cell_size

        cell_workers = max(1, min(workers_used, max(1, num_cell_rows)))
        cell_ranges = split_ranges(num_cell_rows, cell_workers)

        if cell_ranges:
            cell_tasks = [(magnitude, angle, cfg_dict, s, e) for (s, e) in cell_ranges]
            cell_parts = pool.map(_worker_cells, cell_tasks)
            cell_parts.sort(key=lambda x: x[0])

            cell_hist = np.zeros((num_cell_rows, num_cell_cols, cfg.num_bins), dtype=np.float32)
            for start_row, partial in cell_parts:
                cell_hist[start_row : start_row + partial.shape[0], :, :] = partial
        else:
            cell_hist = np.zeros((num_cell_rows, num_cell_cols, cfg.num_bins), dtype=np.float32)

        blocks_y = num_cell_rows - cfg.block_size + 1
        if blocks_y > 0:
            block_workers = max(1, min(workers_used, blocks_y))
            block_ranges = split_ranges(blocks_y, block_workers)
            block_tasks = [(cell_hist, cfg_dict, s, e) for (s, e) in block_ranges]
            block_parts = pool.map(_worker_blocks, block_tasks)
            block_parts.sort(key=lambda x: x[0])
            descriptor = np.concatenate([p for _, p in block_parts]).astype(np.float32)
        else:
            block_ranges = []
            descriptor = np.zeros((0,), dtype=np.float32)

    state = {
        "phases": {
            "gradients_parallel": {
                "workers": int(workers_used),
                "ranges": [list(r) for r in grad_ranges],
                "mean_magnitude": float(np.mean(magnitude)) if magnitude.size else 0.0,
                "max_magnitude": float(np.max(magnitude)) if magnitude.size else 0.0,
            },
            "cells_parallel": {
                "workers": int(cell_workers),
                "ranges": [list(r) for r in cell_ranges],
                "cell_hist_shape": list(cell_hist.shape),
                "hist_sum": float(np.sum(cell_hist)),
                "hist_max": float(np.max(cell_hist)) if cell_hist.size else 0.0,
            },
            "blocks_parallel": {
                "workers": int(max(1, min(workers_used, max(1, blocks_y)))) if blocks_y > 0 else 0,
                "ranges": [list(r) for r in block_ranges],
                "descriptor_length": int(descriptor.size),
                "descriptor_l2": float(np.linalg.norm(descriptor)) if descriptor.size else 0.0,
            },
        },
        "config": asdict(cfg),
    }

    return descriptor, state


def save_outputs(output_dir: Path, stem: str, descriptor: np.ndarray, state: Dict[str, Any]) -> None:
    """
    Saves:
      - <stem>_descriptor.npy : final HOG descriptor vector
      - <stem>_state.json     : state/timing/config info
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    np.save(output_dir / f"{stem}_descriptor.npy", descriptor)

    with (output_dir / f"{stem}_state.json").open("w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)

