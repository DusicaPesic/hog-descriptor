use anyhow::{Context, Result, bail};
use clap::Parser;
use plotters::prelude::*;
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Parser, Debug)]
#[command(name = "hog_visualize", about = "Generate scaling charts and summary CSV from scaling reports")]
struct Args {
    #[arg(long)]
    rust_report: String,

    #[arg(long)]
    python_report: String,

    #[arg(long, default_value = "./result/plots")]
    out: String,

    #[arg(long, default_value_t = 1000)]
    width: u32,

    #[arg(long, default_value_t = 700)]
    height: u32,
}

#[derive(Debug, Clone)]
struct Row {
    workers: u32,
    images: u32,
    t_seq_s: f64,
    t_par_s: f64,
    speedup: f64,
    efficiency: f64,
    seq_std_s: f64,
    par_std_s: f64,
    seq_outliers: u32,
    par_outliers: u32,
}

#[derive(Debug, Clone, Copy)]
enum ModelKind {
    Amdahl,
    Gustafson,
}

fn read_json(path: &Path) -> Result<Value> {
    let text = fs::read_to_string(path).with_context(|| format!("Failed to read {:?}", path))?;
    let v: Value = serde_json::from_str(&text).with_context(|| format!("Invalid JSON in {:?}", path))?;
    Ok(v)
}

fn get_results<'a>(report: &'a Value, section: &str) -> Result<&'a Vec<Value>> {
    report
        .get(section)
        .and_then(|v| v.get("results"))
        .and_then(|v| v.as_array())
        .ok_or_else(|| anyhow::anyhow!("Missing {}.results", section))
}

fn row_from_value(v: &Value) -> Row {
    Row {
        workers: v.get("workers").and_then(Value::as_u64).unwrap_or(0) as u32,
        images: v.get("images").and_then(Value::as_u64).unwrap_or(0) as u32,
        t_seq_s: v.get("t_seq_s").and_then(Value::as_f64).unwrap_or(0.0),
        t_par_s: v.get("t_par_s").and_then(Value::as_f64).unwrap_or(0.0),
        speedup: v.get("speedup").and_then(Value::as_f64).unwrap_or(0.0),
        efficiency: v.get("efficiency").and_then(Value::as_f64).unwrap_or(0.0),
        seq_std_s: v
            .get("seq_stats")
            .and_then(|s| s.get("std_s"))
            .and_then(Value::as_f64)
            .unwrap_or(0.0),
        par_std_s: v
            .get("par_stats")
            .and_then(|s| s.get("std_s"))
            .and_then(Value::as_f64)
            .unwrap_or(0.0),
        seq_outliers: v
            .get("seq_stats")
            .and_then(|s| s.get("outlier_count"))
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32,
        par_outliers: v
            .get("par_stats")
            .and_then(|s| s.get("outlier_count"))
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32,
    }
}

fn extract_rows(report: &Value, section: &str) -> Result<Vec<Row>> {
    let results = get_results(report, section)?;
    let mut rows = Vec::with_capacity(results.len());
    for r in results {
        rows.push(row_from_value(r));
    }
    rows.sort_by_key(|r| r.workers);
    Ok(rows)
}

fn draw_speedup_chart(
    out_path: &Path,
    title: &str,
    rows: &[Row],
    model_kind: ModelKind,
    width: u32,
    height: u32,
) -> Result<()> {
    if rows.is_empty() {
        bail!("No rows for chart {}", title);
    }

    let x_max = rows.iter().map(|r| r.workers).max().unwrap_or(1).max(1);
    let max_speedup = rows
        .iter()
        .map(|r| r.speedup)
        .fold(0.0f64, f64::max)
        .max(1.0);
    let y_max = (max_speedup.max(x_max as f64) * 1.1).max(1.5);

    let root = BitMapBackend::new(out_path, (width, height)).into_drawing_area();
    root.fill(&WHITE)?;

    let mut chart = ChartBuilder::on(&root)
        .caption(title, ("sans-serif", 30))
        .margin(20)
        .x_label_area_size(40)
        .y_label_area_size(60)
        .build_cartesian_2d(1u32..(x_max + 1), 0f64..y_max)?;

    chart
        .configure_mesh()
        .x_desc("Broj jezgara (workers)")
        .y_desc("Ubrzanje")
        .draw()?;

    let real_points: Vec<(u32, f64)> = rows.iter().map(|r| (r.workers, r.speedup)).collect();
    let ideal_points: Vec<(u32, f64)> = (1..=x_max).map(|x| (x, x as f64)).collect();
    let (model_points, model_label) = model_line(rows, x_max, model_kind);

    chart
        .draw_series(LineSeries::new(ideal_points.clone(), &RGBColor(180, 180, 180)))?
        .label("Idealno (y=x)")
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 24, y)], RGBColor(180, 180, 180)));

    chart
        .draw_series(LineSeries::new(model_points.clone(), &RED))?
        .label(model_label)
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 24, y)], RED));

    chart
        .draw_series(LineSeries::new(real_points.clone(), &BLUE))?
        .label("Ostvareno")
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 24, y)], BLUE));

    chart.draw_series(real_points.iter().map(|(x, y)| Circle::new((*x, *y), 4, BLUE.filled())))?;

    chart
        .configure_series_labels()
        .background_style(WHITE.mix(0.9))
        .border_style(BLACK)
        .draw()?;

    root.present()?;
    Ok(())
}

fn fit_amdahl_p(rows: &[Row]) -> f64 {
    // Least-squares fit of 1/S = a + b*(1/p), where a=(1-P), b=P.
    let mut n = 0.0f64;
    let mut sum_x = 0.0f64;
    let mut sum_y = 0.0f64;
    let mut sum_xx = 0.0f64;
    let mut sum_xy = 0.0f64;

    for r in rows {
        if r.workers == 0 || r.speedup <= 0.0 {
            continue;
        }
        let x = 1.0 / r.workers as f64;
        let y = 1.0 / r.speedup;
        n += 1.0;
        sum_x += x;
        sum_y += y;
        sum_xx += x * x;
        sum_xy += x * y;
    }

    if n < 2.0 {
        return 0.0;
    }
    let denom = n * sum_xx - sum_x * sum_x;
    if denom.abs() < 1e-12 {
        return 0.0;
    }
    let b = (n * sum_xy - sum_x * sum_y) / denom;
    b.clamp(0.0, 1.0)
}

fn fit_gustafson_alpha(rows: &[Row]) -> f64 {
    // Least-squares fit of S = p - alpha*(p-1).
    // Let y = p-S, x = p-1 => y = alpha*x.
    let mut sum_xx = 0.0f64;
    let mut sum_xy = 0.0f64;
    for r in rows {
        if r.workers <= 1 {
            continue;
        }
        let p = r.workers as f64;
        let x = p - 1.0;
        let y = p - r.speedup;
        sum_xx += x * x;
        sum_xy += x * y;
    }
    if sum_xx <= 1e-12 {
        return 1.0;
    }
    (sum_xy / sum_xx).clamp(0.0, 1.0)
}

fn model_line(rows: &[Row], x_max: u32, kind: ModelKind) -> (Vec<(u32, f64)>, &'static str) {
    match kind {
        ModelKind::Amdahl => {
            let p = fit_amdahl_p(rows);
            let pts = (1..=x_max)
                .map(|x| {
                    let xf = x as f64;
                    let s = 1.0 / ((1.0 - p) + p / xf);
                    (x, s)
                })
                .collect();
            (pts, "Amdahl model")
        }
        ModelKind::Gustafson => {
            let alpha = fit_gustafson_alpha(rows);
            let pts = (1..=x_max)
                .map(|x| {
                    let xf = x as f64;
                    let s = xf - alpha * (xf - 1.0);
                    (x, s)
                })
                .collect();
            (pts, "Gustafson model")
        }
    }
}

fn write_csv(
    out_path: &Path,
    rust_strong: &[Row],
    rust_weak: &[Row],
    py_strong: &[Row],
    py_weak: &[Row],
) -> Result<()> {
    let mut csv = String::from(
        "impl,scaling,workers,images,t_seq_s,t_par_s,speedup,efficiency,seq_std_s,par_std_s,seq_outliers,par_outliers\n",
    );

    let mut append = |impl_name: &str, scaling: &str, rows: &[Row]| {
        for r in rows {
            csv.push_str(&format!(
                "{},{},{},{},{:.9},{:.9},{:.9},{:.9},{:.9},{:.9},{},{}\n",
                impl_name,
                scaling,
                r.workers,
                r.images,
                r.t_seq_s,
                r.t_par_s,
                r.speedup,
                r.efficiency,
                r.seq_std_s,
                r.par_std_s,
                r.seq_outliers,
                r.par_outliers
            ));
        }
    };

    append("rust", "strong", rust_strong);
    append("rust", "weak", rust_weak);
    append("python", "strong", py_strong);
    append("python", "weak", py_weak);

    fs::write(out_path, csv).with_context(|| format!("Failed to write {:?}", out_path))?;
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();

    let rust_report_path = PathBuf::from(&args.rust_report);
    let py_report_path = PathBuf::from(&args.python_report);
    let out_dir = PathBuf::from(&args.out);
    fs::create_dir_all(&out_dir).with_context(|| format!("Failed to create {:?}", out_dir))?;

    let rust_report = read_json(&rust_report_path)?;
    let py_report = read_json(&py_report_path)?;

    let rust_strong = extract_rows(&rust_report, "strong_scaling")?;
    let rust_weak = extract_rows(&rust_report, "weak_scaling")?;
    let py_strong = extract_rows(&py_report, "strong_scaling")?;
    let py_weak = extract_rows(&py_report, "weak_scaling")?;

    draw_speedup_chart(
        &out_dir.join("rust_strong_amdahl.png"),
        "Rust jako skaliranje (Amdahl)",
        &rust_strong,
        ModelKind::Amdahl,
        args.width,
        args.height,
    )?;
    draw_speedup_chart(
        &out_dir.join("rust_weak_gustafson.png"),
        "Rust slabo skaliranje (Gustafson)",
        &rust_weak,
        ModelKind::Gustafson,
        args.width,
        args.height,
    )?;
    draw_speedup_chart(
        &out_dir.join("python_strong_amdahl.png"),
        "Python jako skaliranje (Amdahl)",
        &py_strong,
        ModelKind::Amdahl,
        args.width,
        args.height,
    )?;
    draw_speedup_chart(
        &out_dir.join("python_weak_gustafson.png"),
        "Python slabo skaliranje (Gustafson)",
        &py_weak,
        ModelKind::Gustafson,
        args.width,
        args.height,
    )?;

    write_csv(
        &out_dir.join("scaling_summary.csv"),
        &rust_strong,
        &rust_weak,
        &py_strong,
        &py_weak,
    )?;

    println!("Saved charts and CSV to {:?}", out_dir);
    Ok(())
}
