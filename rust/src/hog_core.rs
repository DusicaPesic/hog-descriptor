use ndarray::{Array2, Array3, Axis};
use std::f32::consts::PI;
use std::sync::mpsc;
use std::thread;

#[derive(Clone, Debug)]
pub struct HOGConfig {
    pub cell_size: usize,
    pub block_size: usize,
    pub num_bins: usize,
    pub eps: f32,
}

impl Default for HOGConfig {
    fn default() -> Self {
        Self {
            cell_size: 8,
            block_size: 2,
            num_bins: 9,
            eps: 1e-6,
        }
    }
}

// Convert image (H x W x C) to grayscale u8:
pub fn to_grayscale(image: &Array3<u8>) -> Array2<u8> {
    let (h, w, c) = (image.shape()[0], image.shape()[1], image.shape()[2]);

    if c == 1 {
        return image.index_axis(Axis(2), 0).to_owned();
    }

    let mut gray = Array2::<u8>::zeros((h, w));
    for y in 0..h {
        for x in 0..w {
            let r = image[[y, x, 0]] as f32;
            let g = image[[y, x, 1]] as f32;
            let b = image[[y, x, 2]] as f32;
            let v = 0.299 * r + 0.587 * g + 0.114 * b;
            gray[[y, x]] = v.round().clamp(0.0, 255.0) as u8;
        }
    }
    gray
}

/// Edge padding
fn get_edge(gray: &Array2<f32>, y: isize, x: isize) -> f32 {
    let h = gray.shape()[0] as isize;
    let w = gray.shape()[1] as isize;
    let yy = y.clamp(0, h - 1) as usize;
    let xx = x.clamp(0, w - 1) as usize;
    gray[[yy, xx]]
}

// Compute gradients:
// magnitude = sqrt(gx^2 + gy^2)
// angle = degrees(atan2(gy, gx)) % 360
pub fn compute_gradients(gray_u8: &Array2<u8>) -> (Array2<f32>, Array2<f32>, Array2<f32>, Array2<f32>) {
    let h = gray_u8.shape()[0];
    let w = gray_u8.shape()[1];

    let gray = gray_u8.mapv(|v| v as f32);

    let mut gx = Array2::<f32>::zeros((h, w));
    let mut gy = Array2::<f32>::zeros((h, w));
    let mut mag = Array2::<f32>::zeros((h, w));
    let mut ang = Array2::<f32>::zeros((h, w));

    for y in 0..h {
        for x in 0..w {
            let y_i = y as isize;
            let x_i = x as isize;

            let left = get_edge(&gray, y_i, x_i - 1);
            let right = get_edge(&gray, y_i, x_i + 1);
            let up = get_edge(&gray, y_i - 1, x_i);
            let down = get_edge(&gray, y_i + 1, x_i);

            let dx = right - left;
            let dy = down - up;

            gx[[y, x]] = dx;
            gy[[y, x]] = dy;

            let m = (dx * dx + dy * dy).sqrt();
            mag[[y, x]] = m;

            let mut a = (dy.atan2(dx) * 180.0 / PI) % 360.0;
            if a < 0.0 {
                a += 360.0;
            }
            ang[[y, x]] = a;
        }
    }

    (gx, gy, mag, ang)
}

// Compute gradients for row range [row_start, row_end).
// Returns (start_row, gx_part, gy_part, mag_part, ang_part).
fn compute_gradients_range(
    gray: &Array2<f32>,
    row_start: usize,
    row_end: usize,
) -> (usize, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let w = gray.shape()[1];
    let rows = row_end - row_start;

    let mut gx = vec![0.0f32; rows * w];
    let mut gy = vec![0.0f32; rows * w];
    let mut mag = vec![0.0f32; rows * w];
    let mut ang = vec![0.0f32; rows * w];

    for y in row_start..row_end {
        for x in 0..w {
            let y_i = y as isize;
            let x_i = x as isize;

            let left = get_edge(gray, y_i, x_i - 1);
            let right = get_edge(gray, y_i, x_i + 1);
            let up = get_edge(gray, y_i - 1, x_i);
            let down = get_edge(gray, y_i + 1, x_i);

            let dx = right - left;
            let dy = down - up;

            let local_y = y - row_start;
            let idx = local_y * w + x;
            gx[idx] = dx;
            gy[idx] = dy;

            let m = (dx * dx + dy * dy).sqrt();
            mag[idx] = m;

            let mut a = (dy.atan2(dx) * 180.0 / PI) % 360.0;
            if a < 0.0 {
                a += 360.0;
            }
            ang[idx] = a;
        }
    }

    (row_start, gx, gy, mag, ang)
}

/// Parallel: compute gradients across row ranges.
pub fn compute_gradients_parallel(
    gray_u8: &Array2<u8>,
    workers: usize,
) -> (Array2<f32>, Array2<f32>, Array2<f32>, Array2<f32>) {
    let h = gray_u8.shape()[0];
    let w = gray_u8.shape()[1];

    let gray = gray_u8.mapv(|v| v as f32);

    if h == 0 || w == 0 {
        return (
            Array2::<f32>::zeros((h, w)),
            Array2::<f32>::zeros((h, w)),
            Array2::<f32>::zeros((h, w)),
            Array2::<f32>::zeros((h, w)),
        );
    }

    let workers = workers.clamp(1, h);
    let ranges = split_ranges(h, workers);
    let (tx, rx) = mpsc::channel::<(usize, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)>();

    thread::scope(|scope| {
        let gray_ref = &gray;
        for (s, e) in ranges.iter().copied() {
            let tx = tx.clone();
            scope.spawn(move || {
                let part = compute_gradients_range(gray_ref, s, e);
                let _ = tx.send(part);
            });
        }
        drop(tx);
    });

    let mut parts: Vec<(usize, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> =
        Vec::with_capacity(ranges.len());
    for msg in rx {
        parts.push(msg);
    }
    parts.sort_by_key(|(start, _, _, _, _)| *start);

    let mut gx = Array2::<f32>::zeros((h, w));
    let mut gy = Array2::<f32>::zeros((h, w));
    let mut mag = Array2::<f32>::zeros((h, w));
    let mut ang = Array2::<f32>::zeros((h, w));

    for (start_row, gx_part, gy_part, mag_part, ang_part) in parts {
        let rows = gx_part.len() / w;
        for local_y in 0..rows {
            let yy = start_row + local_y;
            let src_start = local_y * w;
            for x in 0..w {
                gx[[yy, x]] = gx_part[src_start + x];
                gy[[yy, x]] = gy_part[src_start + x];
                mag[[yy, x]] = mag_part[src_start + x];
                ang[[yy, x]] = ang_part[src_start + x];
            }
        }
    }

    (gx, gy, mag, ang)
}

fn add_pixel_to_histogram(cell_hist: &mut [f32], mag_value: f32, ang_value_deg_0_180: f32, num_bins: usize) {
    let bin_width = 180.0 / num_bins as f32;

    let bin_float = ang_value_deg_0_180 / bin_width;
    let lower_bin = bin_float.floor() as usize;
    let fraction = bin_float - lower_bin as f32;
    let upper_bin = (lower_bin + 1) % num_bins;

    let lower_w = 1.0 - fraction;
    let upper_w = fraction;

    cell_hist[lower_bin] += mag_value * lower_w;
    cell_hist[upper_bin] += mag_value * upper_w;
}

/// Sequential: Compute histograms for all cells.
/// Returns (flat_hist, cells_y, cells_x).
pub fn compute_cell_histograms(magnitude: &Array2<f32>, angle: &Array2<f32>, cfg: &HOGConfig) -> (Vec<f32>, usize, usize) {
    let h = magnitude.shape()[0];
    let w = magnitude.shape()[1];

    let cells_y = h / cfg.cell_size;
    let cells_x = w / cfg.cell_size;
    let bins = cfg.num_bins;

    let mut hist = vec![0.0f32; cells_y * cells_x * bins];

    for cy in 0..cells_y {
        for cx in 0..cells_x {
            let mut cell_hist = vec![0.0f32; bins];

            let y0 = cy * cfg.cell_size;
            let x0 = cx * cfg.cell_size;

            for py in 0..cfg.cell_size {
                for px in 0..cfg.cell_size {
                    let yy = y0 + py;
                    let xx = x0 + px;

                    let m = magnitude[[yy, xx]];
                    let mut a = angle[[yy, xx]] % 180.0;
                    if a < 0.0 {
                        a += 180.0;
                    }

                    add_pixel_to_histogram(&mut cell_hist, m, a, bins);
                }
            }

            let base = (cy * cells_x + cx) * bins;
            hist[base..base + bins].copy_from_slice(&cell_hist);
        }
    }

    (hist, cells_y, cells_x)
}

// Compute cell histograms for a row range [row_start, row_end)
// Returns flat vec (rows_in_range * cells_x * bins)
pub fn compute_cell_histograms_range(
    magnitude: &Array2<f32>,
    angle: &Array2<f32>,
    cfg: &HOGConfig,
    row_start: usize,
    row_end: usize,
) -> Vec<f32> {
    let w = magnitude.shape()[1];
    let cells_x = w / cfg.cell_size;
    let bins = cfg.num_bins;

    let rows = row_end - row_start;
    let mut out = vec![0.0f32; rows * cells_x * bins];

    for cy in row_start..row_end {
        for cx in 0..cells_x {
            let mut cell_hist = vec![0.0f32; bins];

            let y0 = cy * cfg.cell_size;
            let x0 = cx * cfg.cell_size;

            for py in 0..cfg.cell_size {
                for px in 0..cfg.cell_size {
                    let yy = y0 + py;
                    let xx = x0 + px;

                    let m = magnitude[[yy, xx]];
                    let mut a = angle[[yy, xx]] % 180.0;
                    if a < 0.0 {
                        a += 180.0;
                    }

                    add_pixel_to_histogram(&mut cell_hist, m, a, bins);
                }
            }

            let local_row = cy - row_start;
            let base = (local_row * cells_x + cx) * bins;
            out[base..base + bins].copy_from_slice(&cell_hist);
        }
    }

    out
}

/// Split total_rows into nearly equal row ranges
pub fn split_ranges(total_rows: usize, chunks: usize) -> Vec<(usize, usize)> {
    if total_rows == 0 {
        return vec![];
    }
    let chunks = chunks.clamp(1, total_rows);
    let chunk_size = total_rows / chunks;
    let extra = total_rows % chunks;

    let mut ranges = Vec::with_capacity(chunks);
    let mut start = 0usize;

    for i in 0..chunks {
        let size = chunk_size + if i < extra { 1 } else { 0 };
        let end = start + size;
        if start != end {
            ranges.push((start, end));
        }
        start = end;
    }
    ranges
}

/// Parallel : compute cell histograms in parallel across row ranges.
/// Returns (full_hist_flat, cells_y, cells_x, ranges)
pub fn compute_cell_histograms_parallel(
    magnitude: &Array2<f32>,
    angle: &Array2<f32>,
    cfg: &HOGConfig,
    workers: usize,
) -> (Vec<f32>, usize, usize, Vec<(usize, usize)>) {
    let h = magnitude.shape()[0];
    let w = magnitude.shape()[1];

    let cells_y = h / cfg.cell_size;
    let cells_x = w / cfg.cell_size;
    let bins = cfg.num_bins;

    if cells_y == 0 || cells_x == 0 {
        return (vec![], cells_y, cells_x, vec![]);
    }

    let workers = workers.clamp(1, cells_y);
    let ranges = split_ranges(cells_y, workers);

    // each thread computes histogram for given row range and sends (start_row, partial_hist) back to main thread
    let (tx, rx) = mpsc::channel::<(usize, Vec<f32>)>();

    thread::scope(|scope| {
        for (s, e) in ranges.iter().copied() {
            let tx = tx.clone();
            scope.spawn(move || {
                let partial = compute_cell_histograms_range(magnitude, angle, cfg, s, e);
                let _ = tx.send((s, partial));
            });
        }
        drop(tx);
    });

    let mut parts: Vec<(usize, Vec<f32>)> = Vec::with_capacity(ranges.len());
    for msg in rx {
        parts.push(msg);
    }
    parts.sort_by_key(|(start, _)| *start);

    let mut full = vec![0.0f32; cells_y * cells_x * bins];
    for (start_row, partial) in parts {
        let rows = partial.len() / (cells_x * bins);
        let dst_start = start_row * cells_x * bins;
        let dst_end = dst_start + rows * cells_x * bins;
        full[dst_start..dst_end].copy_from_slice(&partial);
    }

    (full, cells_y, cells_x, ranges)
}

/// Block normalization (L2)
pub fn normalize_blocks(cell_hist: &[f32], cells_y: usize, cells_x: usize, cfg: &HOGConfig) -> Vec<f32> {
    let bins = cfg.num_bins;
    let bs = cfg.block_size;
    if cells_y < bs || cells_x < bs {
        return vec![];
    }

    let mut descriptor: Vec<f32> = Vec::new();

    for by in 0..=(cells_y.saturating_sub(bs)) {
        for bx in 0..=(cells_x.saturating_sub(bs)) {
            let mut block: Vec<f32> = Vec::with_capacity(bs * bs * bins);

            for dy in 0..bs {
                for dx in 0..bs {
                    let cy = by + dy;
                    let cx = bx + dx;
                    let base = (cy * cells_x + cx) * bins;
                    block.extend_from_slice(&cell_hist[base..base + bins]);
                }
            }

            let mut sum_sq = 0.0f32;
            for &v in &block {
                sum_sq += v * v;
            }
            let norm = (sum_sq + cfg.eps).sqrt();

            for v in block.iter_mut() {
                *v /= norm;
            }

            descriptor.extend_from_slice(&block);
        }
    }

    descriptor
}

// Normalize block rows for by in [by_start, by_end).
fn normalize_blocks_range(
    cell_hist: &[f32],
    cells_x: usize,
    cfg: &HOGConfig,
    by_start: usize,
    by_end: usize,
) -> Vec<f32> {
    let bins = cfg.num_bins;
    let bs = cfg.block_size;
    let blocks_x = cells_x - bs + 1;
    let block_len = bs * bs * bins;

    let mut out = Vec::with_capacity((by_end - by_start) * blocks_x * block_len);

    for by in by_start..by_end {
        for bx in 0..blocks_x {
            let mut block: Vec<f32> = Vec::with_capacity(block_len);

            for dy in 0..bs {
                for dx in 0..bs {
                    let cy = by + dy;
                    let cx = bx + dx;
                    let base = (cy * cells_x + cx) * bins;
                    block.extend_from_slice(&cell_hist[base..base + bins]);
                }
            }

            let mut sum_sq = 0.0f32;
            for &v in &block {
                sum_sq += v * v;
            }
            let norm = (sum_sq + cfg.eps).sqrt();
            for v in block.iter_mut() {
                *v /= norm;
            }
            out.extend_from_slice(&block);
        }
    }

    out
}

/// Parallel: block normalization across block-row ranges.
pub fn normalize_blocks_parallel(
    cell_hist: &[f32],
    cells_y: usize,
    cells_x: usize,
    cfg: &HOGConfig,
    workers: usize,
) -> Vec<f32> {
    let bins = cfg.num_bins;
    let bs = cfg.block_size;
    if cells_y < bs || cells_x < bs {
        return vec![];
    }

    let blocks_y = cells_y - bs + 1;
    let blocks_x = cells_x - bs + 1;
    let block_len = bs * bs * bins;

    let workers = workers.clamp(1, blocks_y);
    let ranges = split_ranges(blocks_y, workers);
    let (tx, rx) = mpsc::channel::<(usize, Vec<f32>)>();

    thread::scope(|scope| {
        for (s, e) in ranges.iter().copied() {
            let tx = tx.clone();
            scope.spawn(move || {
                let part = normalize_blocks_range(cell_hist, cells_x, cfg, s, e);
                let _ = tx.send((s, part));
            });
        }
        drop(tx);
    });

    let mut parts: Vec<(usize, Vec<f32>)> = Vec::with_capacity(ranges.len());
    for msg in rx {
        parts.push(msg);
    }
    parts.sort_by_key(|(start, _)| *start);

    let mut descriptor = Vec::with_capacity(blocks_y * blocks_x * block_len);
    for (_, part) in parts {
        descriptor.extend_from_slice(&part);
    }
    descriptor
}

/// Full HOG pipeline (sequential)
pub fn hog_from_image(image: &Array3<u8>, cfg: &HOGConfig) -> (Vec<f32>, Vec<f32>, usize, usize) {
    let gray = to_grayscale(image);
    let (_gx, _gy, mag, ang) = compute_gradients(&gray);
    let (cell_hist, cells_y, cells_x) = compute_cell_histograms(&mag, &ang, cfg);
    let descriptor = normalize_blocks(&cell_hist, cells_y, cells_x, cfg);
    (descriptor, cell_hist, cells_y, cells_x)
}

/// Full HOG pipeline (parallel)
/// Returns (descriptor, cell_hist, cells_y, cells_x, ranges).
pub fn hog_from_image_parallel(
    image: &Array3<u8>,
    cfg: &HOGConfig,
    workers: usize,
) -> (Vec<f32>, Vec<f32>, usize, usize, Vec<(usize, usize)>) {
    let gray = to_grayscale(image);
    let (_gx, _gy, mag, ang) = compute_gradients_parallel(&gray, workers);
    let (cell_hist, cells_y, cells_x, ranges) =
        compute_cell_histograms_parallel(&mag, &ang, cfg, workers);
    let descriptor = normalize_blocks_parallel(&cell_hist, cells_y, cells_x, cfg, workers);
    (descriptor, cell_hist, cells_y, cells_x, ranges)
}

