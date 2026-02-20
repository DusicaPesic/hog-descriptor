from __future__ import annotations
import argparse
import time
from pathlib import Path
import numpy as np
from PIL import Image
from hog_core import HOGConfig, hog_from_image, save_outputs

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


def main():
    ap = argparse.ArgumentParser(description="Sequential HOG (Python)")
    ap.add_argument("--input", required=True, help="Image file or folder")
    ap.add_argument("--output", required=True, help="Output folder")
    ap.add_argument("--cell", type=int, default=8)
    ap.add_argument("--block", type=int, default=2)
    ap.add_argument("--bins", type=int, default=9)
    args = ap.parse_args()

    cfg = HOGConfig(cell_size=args.cell, block_size=args.block, num_bins=args.bins)

    input_path = Path(args.input)
    output_dir = Path(args.output)

    for img_path in iter_images(input_path):
        image = load_image(img_path)

        t0 = time.perf_counter()
        descriptor, state = hog_from_image(image, cfg)
        t1 = time.perf_counter()

        state["timing_seconds"] = {"total": float(t1 - t0)}
        save_outputs(output_dir, img_path.stem, descriptor, state)

        print(f"[SEQ] {img_path.name} | descriptor_len={descriptor.size} | time={t1 - t0:.4f}s")


if __name__ == "__main__":
    main()
