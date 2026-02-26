use anyhow::{Context, Result, bail};
use clap::Parser;
use image::ImageReader;
use ndarray::Array3;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;
use walkdir::WalkDir;

use hog_rust::hog_core::{HOGConfig, hog_from_image, hog_from_image_parallel};

#[derive(Parser, Debug)]
#[command(name = "hog_scaling", about = "Strong/weak scaling experiments for Rust HOG")]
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

    #[arg(long, default_value = "1,2,4,8")]
    strong_workers: String,

    #[arg(long, default_value = "1,2,4,8")]
    weak_workers: String,

    #[arg(long, default_value_t = 10)]
    weak_base_images: usize,

    #[arg(long, default_value_t = 0, help = "0 => all images from input")]
    strong_images: usize,

    #[arg(long, default_value_t = 1)]
    repeats: usize,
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

fn parse_workers_csv(csv: &str) -> Result<Vec<usize>> {
    let mut out = Vec::new();
    for raw in csv.split(',') {
        let s = raw.trim();
        if s.is_empty() {
            continue;
        }
        let w: usize = s
            .parse()
            .with_context(|| format!("Invalid workers value: {s}"))?;
        if w == 0 {
            bail!("Workers value cannot be 0 in list: {csv}");
        }
        out.push(w);
    }
    if out.is_empty() {
        bail!("Workers list is empty: {csv}");
    }
    Ok(out)
}

fn run_seq_samples(images: &[Array3<u8>], cfg: &HOGConfig, repeats: usize) -> Vec<f64> {
    let mut samples = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        let t0 = Instant::now();
        for img in images {
            let _ = hog_from_image(img, cfg);
        }
        samples.push(t0.elapsed().as_secs_f64());
    }
    samples
}

fn run_par_samples(images: &[Array3<u8>], cfg: &HOGConfig, repeats: usize, workers: usize) -> Vec<f64> {
    let mut samples = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        let t0 = Instant::now();
        for img in images {
            let _ = hog_from_image_parallel(img, cfg, workers);
        }
        samples.push(t0.elapsed().as_secs_f64());
    }
    samples
}

fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.iter().sum::<f64>() / values.len() as f64
}

fn stddev(values: &[f64], mu: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let var = values
        .iter()
        .map(|v| {
            let d = *v - mu;
            d * d
        })
        .sum::<f64>()
        / values.len() as f64;
    var.sqrt()
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = (sorted.len() - 1) as f64 * p;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        return sorted[lo];
    }
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

fn timing_stats_json(samples: &[f64]) -> serde_json::Value {
    let mu = mean(samples);
    let sigma = stddev(samples, mu);
    let min_v = samples
        .iter()
        .copied()
        .reduce(f64::min)
        .unwrap_or(0.0);
    let max_v = samples
        .iter()
        .copied()
        .reduce(f64::max)
        .unwrap_or(0.0);

    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let q1 = percentile(&sorted, 0.25);
    let q3 = percentile(&sorted, 0.75);
    let iqr = q3 - q1;
    let low = q1 - 1.5 * iqr;
    let high = q3 + 1.5 * iqr;
    let outliers: Vec<f64> = samples
        .iter()
        .copied()
        .filter(|v| *v < low || *v > high)
        .collect();

    serde_json::json!({
        "mean_s": mu,
        "std_s": sigma,
        "min_s": min_v,
        "max_s": max_v,
        "samples_s": samples,
        "outlier_low_s": low,
        "outlier_high_s": high,
        "outliers_s": outliers,
        "outlier_count": outliers.len()
    })
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.repeats == 0 {
        bail!("--repeats must be >= 1");
    }
    if args.weak_base_images == 0 {
        bail!("--weak-base-images must be >= 1");
    }

    let cfg = HOGConfig {
        cell_size: args.cell,
        block_size: args.block,
        num_bins: args.bins,
        eps: 1e-6,
    };

    let strong_workers = parse_workers_csv(&args.strong_workers)?;
    let weak_workers = parse_workers_csv(&args.weak_workers)?;

    let input_path = PathBuf::from(&args.input);
    let image_paths = iter_images(&input_path);
    if image_paths.is_empty() {
        bail!("No images found in {:?}", input_path);
    }

    let strong_count = if args.strong_images == 0 {
        image_paths.len()
    } else {
        args.strong_images.min(image_paths.len())
    };

    let max_weak_needed = weak_workers.iter().copied().max().unwrap_or(1) * args.weak_base_images;
    if image_paths.len() < max_weak_needed {
        bail!(
            "Not enough images for weak scaling: need {}, found {}",
            max_weak_needed,
            image_paths.len()
        );
    }

    let mut loaded: Vec<Array3<u8>> = Vec::with_capacity(image_paths.len());
    for p in &image_paths {
        loaded.push(load_image_rgb(p)?);
    }

    let strong_imgs = &loaded[..strong_count];
    let seq_strong_samples = run_seq_samples(strong_imgs, &cfg, args.repeats);
    let seq_strong_stats = timing_stats_json(&seq_strong_samples);
    let seq_strong = mean(&seq_strong_samples);

    let mut strong_results = Vec::new();
    for &w in &strong_workers {
        let par_samples = run_par_samples(strong_imgs, &cfg, args.repeats, w);
        let par_stats = timing_stats_json(&par_samples);
        let par = mean(&par_samples);
        let speedup = seq_strong / par;
        strong_results.push(serde_json::json!({
            "workers": w,
            "images": strong_count,
            "t_seq_s": seq_strong,
            "t_par_s": par,
            "speedup": speedup,
            "efficiency": speedup / w as f64,
            "seq_stats": seq_strong_stats.clone(),
            "par_stats": par_stats
        }));
    }

    let mut weak_results = Vec::new();
    for &w in &weak_workers {
        let n = args.weak_base_images * w;
        let subset = &loaded[..n];
        let seq_samples = run_seq_samples(subset, &cfg, args.repeats);
        let par_samples = run_par_samples(subset, &cfg, args.repeats, w);
        let seq_stats = timing_stats_json(&seq_samples);
        let par_stats = timing_stats_json(&par_samples);
        let seq = mean(&seq_samples);
        let par = mean(&par_samples);
        let speedup = seq / par;
        weak_results.push(serde_json::json!({
            "workers": w,
            "images": n,
            "t_seq_s": seq,
            "t_par_s": par,
            "speedup": speedup,
            "efficiency": speedup / w as f64,
            "seq_stats": seq_stats,
            "par_stats": par_stats
        }));
    }

    let output = serde_json::json!({
        "meta": {
            "input": input_path,
            "total_images_loaded": loaded.len(),
            "repeats": args.repeats,
            "cpu_logical": std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
        },
        "config": {
            "cell_size": cfg.cell_size,
            "block_size": cfg.block_size,
            "num_bins": cfg.num_bins,
            "eps": cfg.eps
        },
        "strong_scaling": {
            "fixed_images": strong_count,
            "results": strong_results
        },
        "weak_scaling": {
            "base_images_per_worker": args.weak_base_images,
            "results": weak_results
        }
    });

    let output_path = PathBuf::from(&args.output);
    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(&output_path, serde_json::to_string_pretty(&output)?)?;

    println!("Saved scaling report to {:?}", output_path);
    Ok(())
}
