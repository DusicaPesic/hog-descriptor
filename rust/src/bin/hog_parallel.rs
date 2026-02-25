use anyhow::{Context, Result};
use clap::Parser;
use image::ImageReader;
use ndarray::Array3;
use ndarray_npy::write_npy;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;
use walkdir::WalkDir;

use hog_rust::hog_core::{
    hog_from_image_parallel, visualize_cell_histograms, HOGConfig,
};

#[derive(Parser, Debug)]
#[command(name = "hog_parallel", about = "Parallel HOG (Rust)")]
struct Args {
    #[arg(long)]
    input: String,

    #[arg(long)]
    output: String,

    #[arg(long, default_value_t = 8)]
    cell: usize,

    #[arg(long, default_value_t = 2)]
    block: usize,

    #[arg(long, default_value_t = 9)]
    bins: usize,

    #[arg(long, default_value_t = 0, help = "0 => std::thread::available_parallelism()")]
    workers: usize,

    #[arg(long, default_value_t = false)]
    vis: bool,
}

fn load_image_rgb(path: &Path) -> Result<Array3<u8>> {
    let img = ImageReader::open(path)
        .with_context(|| format!("Failed to open image: {:?}", path))?
        .decode()
        .with_context(|| format!("Failed to decode image: {:?}", path))?
        .to_rgb8();

    let (w, h) = img.dimensions();
    Ok(Array3::from_shape_vec((h as usize, w as usize, 3), img.into_raw())?)
}

fn is_image_file(path: &Path) -> bool {
    matches!(
        path.extension().and_then(|e| e.to_str()).map(|s| s.to_lowercase()).as_deref(),
        Some("png" | "jpg" | "jpeg" | "bmp" | "tif" | "tiff")
    )
}

fn iter_images(input: &Path) -> Vec<PathBuf> {
    if input.is_file() {
        return vec![input.to_path_buf()];
    }
    let mut files = vec![];
    for e in WalkDir::new(input).into_iter().filter_map(|e| e.ok()) {
        let p = e.path();
        if p.is_file() && is_image_file(p) {
            files.push(p.to_path_buf());
        }
    }
    files.sort();
    files
}

fn save_outputs(output_dir: &Path, stem: &str, descriptor: &[f32], state_json: &serde_json::Value) -> Result<()> {
    fs::create_dir_all(output_dir)?;

    let desc_path = output_dir.join(format!("{stem}_descriptor.npy"));
    write_npy(desc_path, &ndarray::Array1::from_vec(descriptor.to_vec()))?;

    let state_path = output_dir.join(format!("{stem}_state.json"));
    fs::write(state_path, serde_json::to_string_pretty(state_json)?)?;

    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();

    let cfg = HOGConfig {
        cell_size: args.cell,
        block_size: args.block,
        num_bins: args.bins,
        eps: 1e-6,
    };

    let workers_used = if args.workers == 0 {
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
    } else {
        args.workers
    };

    let input_path = PathBuf::from(&args.input);
    let output_dir = PathBuf::from(&args.output);

    for img_path in iter_images(&input_path) {
        let img = load_image_rgb(&img_path)?;

        let t0 = Instant::now();
        let (descriptor, cell_hist, cells_y, cells_x, ranges) =
            hog_from_image_parallel(&img, &cfg, workers_used);

        let elapsed = t0.elapsed().as_secs_f64();

        let hist_sum: f32 = cell_hist.iter().sum();
        let desc_l2 = descriptor.iter().map(|v| v * v).sum::<f32>().sqrt();

        let state = serde_json::json!({
            "phases": {
                "cells_parallel": {
                    "workers": workers_used,
                    "ranges": ranges.iter().map(|(s,e)| vec![*s,*e]).collect::<Vec<_>>(),
                    "cell_hist_shape": [cells_y, cells_x, cfg.num_bins],
                    "hist_sum": hist_sum
                },
                "blocks": {
                    "descriptor_length": descriptor.len(),
                    "descriptor_l2": desc_l2
                }
            },
            "config": {
                "cell_size": cfg.cell_size,
                "block_size": cfg.block_size,
                "num_bins": cfg.num_bins,
                "eps": cfg.eps
            },
            "timing_seconds": { "total": elapsed }
        });

        let stem = img_path.file_stem().and_then(|s| s.to_str()).unwrap_or("image");
        save_outputs(&output_dir, stem, &descriptor, &state)?;


                if args.vis {
            let (vis_bytes, vis_w, vis_h) =
                visualize_cell_histograms(&cell_hist, cells_y, cells_x, cfg.num_bins);

            let mut gray_img = image::GrayImage::new(vis_w as u32, vis_h as u32);
            for y in 0..vis_h {
                for x in 0..vis_w {
                    let p = vis_bytes[y * vis_w + x];
                    gray_img.put_pixel(x as u32, y as u32, image::Luma([p]));
                }
            }

            let vis_path = output_dir.join(format!("{stem}_cells.png"));
            gray_img
                .save(&vis_path)
                .with_context(|| format!("Failed to save visualization to {:?}", vis_path))?;
        }

        println!(
            "[PAR] {} | descriptor_len={} | workers={} | time={:.4}s",
            img_path.file_name().and_then(|s| s.to_str()).unwrap_or("?"),
            descriptor.len(),
            workers_used,
            elapsed
        );
    }

    Ok(())
}
