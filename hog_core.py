from __future__ import annotations
import numpy as np
import json
from dataclasses import dataclass, asdict
from typing import Dict, Any
from pathlib import Path
import matplotlib.pyplot as plt
import math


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


# Add a pixel contribution to a histogram bin (with linear interpolation)
def add_pixel_to_histogram(
    cell_hist: np.ndarray,
    mag_value: float,
    ang_value: float,
    num_bins: int,
    bin_width: float,
):
    """
    Adds a single pixel to a cell histogram using linear interpolation.
    A portion of the magnitude goes to the lower bin, and the rest goes to the upper bin.
    """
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


# Compute histogram of one cell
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
def compute_cell_histogram_range(
    magnitude, angle, cfg: HOGConfig, row_start: int, row_end: int
):
    """
    Computes cell histograms for all cells in a range of rows: [row_start, row_end).
    Returns a 3D array shaped: (num_rows, num_columns, num_bins)
    """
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
    descriptor = np.concatenate(descriptor_parts)

    return descriptor


# Helpers
def hog_from_image(image: np.ndarray, cfg: HOGConfig) -> tuple[np.ndarray, dict]:
    """
    Full sequential HOG pipeline for a single image:
    grayscale, gradients, cell histograms, block normalization.
    Returns (descriptor, state_dict).
    """
    gray = to_grayscale(image)
    _, _, magnitude, angle = compute_gradients(gray)

    num_cell_rows = magnitude.shape[0] // cfg.cell_size
    cell_hist = compute_cell_histogram_range(magnitude, angle, cfg, 0, num_cell_rows)

    # Visualize
    # vis = visualize_cell_histograms(cell_hist)
    # plt.imshow(vis, cmap='gray')
    # plt.title("HOG Cell Histograms")
    # plt.axis("off")
    # plt.show()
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


import numpy as np
import matplotlib.pyplot as plt


def visualize_cell_histograms(cell_hist: np.ndarray):

    num_cells_y, num_cells_x, num_bins = cell_hist.shape

    h = int(np.ceil(np.sqrt(num_bins)))
    w = h

    out = np.zeros((num_cells_y * h, num_cells_x * w), dtype=np.float32)

    for cy in range(num_cells_y):
        for cx in range(num_cells_x):
            hist = cell_hist[cy, cx]

            hist_norm = hist / (hist.max() + 1e-6)

            padded = np.zeros(h * w)
            padded[:num_bins] = hist_norm

            patch = padded.reshape(h, w)

            out[cy*h:(cy+1)*h, cx*w:(cx+1)*w] = patch

    return out
