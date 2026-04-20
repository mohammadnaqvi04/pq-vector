mod bench_util;

use mimalloc::MiMalloc;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use pq_vector::{FederatedSearchBuilder, IndexBuilder};

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

const K: usize = 10;
const NPROBE: usize = 8;

// Selectivity levels
const SELECTIVITIES: &[f64] = &[0.01, 0.05, 0.10, 0.20, 0.50, 1.00];

// File counts to test
const FILE_COUNTS: &[usize] = &[10, 20, 50, 100];

#[derive(Serialize, Deserialize)]
struct BenchmarkResult {
    num_files: usize,
    selectivity: f64,
    avg_latency_ms: f64,
    p50_latency_ms: f64,
    p99_latency_ms: f64,
    files_searched_avg: f64,
    files_pruned_pct: f64,
    speedup_vs_baseline: f64,
}

#[derive(Serialize, Deserialize)]
struct ExperimentResults {
    experiment: String,
    parameters: ExperimentParams,
    results: Vec<BenchmarkResult>,
}

#[derive(Serialize, Deserialize)]
struct ExperimentParams {
    k: usize,
    nprobe: usize,
    num_queries: usize,
    vector_dim: usize,
    total_vectors: usize,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let data_dir = Path::new("data/scalability");

    if !data_dir.exists() {
        eprintln!("Scalability data not found at {:?}", data_dir);
        eprintln!("Please run: python scripts/generate_scalability_datasets.py");
        return Ok(());
    }

    println!("╔═══════════════════════════════════════════════════════════════════════╗");
    println!("║           Scalability Experiment: File Count vs Latency               ║");
    println!("╚═══════════════════════════════════════════════════════════════════════╝");
    println!();

    let mut all_results: Vec<BenchmarkResult> = Vec::new();

    for &num_files in FILE_COUNTS {
        let dataset_dir = data_dir.join(format!("files_{:03}", num_files));
        if !dataset_dir.exists() {
            println!("Skipping {} files - dataset not found", num_files);
            continue;
        }

        println!("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
        println!("  Testing with {} files", num_files);
        println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");

        let parquet_dir = dataset_dir.join("parquet");
        let queries_dir = dataset_dir.join("queries");

        // Load files
        let mut file_paths: Vec<PathBuf> = fs::read_dir(&parquet_dir)?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.extension().map_or(false, |e| e == "parquet"))
            .collect();
        file_paths.sort();

        // Load queries
        let queries = load_npy_f32(&queries_dir.join("query_vectors.npy"))?;
        println!("  Loaded {} queries", queries.len());

        // Build indexes
        print!("  Building indexes... ");
        let build_start = Instant::now();
        let mut built = 0;
        for path in &file_paths {
            if !pq_vector::has_pq_vector_index(path)? {
                IndexBuilder::new(path, "embedding").build_inplace()?;
                built += 1;
            }
        }
        if built > 0 {
            println!("built {} in {:?}", built, build_start.elapsed());
        } else {
            println!("already indexed");
        }

        // Run baseline (100% selectivity)
        let baseline = run_benchmark(&file_paths, &queries, K, NPROBE, None).await?;
        println!("  Baseline (100%): {:?}", baseline.avg_latency);

        // Test each selectivity
        println!();
        println!("  {:>12} {:>12} {:>12} {:>12} {:>10}",
                 "Selectivity", "Latency", "P99", "Files/Q", "Speedup");
        println!("  {:->12} {:->12} {:->12} {:->12} {:->10}", "", "", "", "", "");

        for &selectivity in SELECTIVITIES {
            let time_range = if selectivity < 1.0 {
                Some((1.0 - selectivity, 1.0))
            } else {
                None
            };

            let result = run_benchmark(&file_paths, &queries, K, NPROBE, time_range).await?;
            let speedup = baseline.avg_latency.as_secs_f64() / result.avg_latency.as_secs_f64();

            println!(
                "  {:>11.0}% {:>10.2?} {:>10.2?} {:>12.1} {:>9.2}x",
                selectivity * 100.0,
                result.avg_latency,
                result.p99_latency,
                result.files_searched as f64,
                speedup
            );

            all_results.push(BenchmarkResult {
                num_files,
                selectivity,
                avg_latency_ms: result.avg_latency.as_secs_f64() * 1000.0,
                p50_latency_ms: result.p50_latency.as_secs_f64() * 1000.0,
                p99_latency_ms: result.p99_latency.as_secs_f64() * 1000.0,
                files_searched_avg: result.files_searched as f64,
                files_pruned_pct: result.files_pruned_pct,
                speedup_vs_baseline: speedup,
            });
        }
    }

    // Save results as JSON
    let output = ExperimentResults {
        experiment: "scalability".to_string(),
        parameters: ExperimentParams {
            k: K,
            nprobe: NPROBE,
            num_queries: 100,
            vector_dim: 128,
            total_vectors: 1_000_000,
        },
        results: all_results,
    };

    let json_path = data_dir.join("scalability_results.json");
    fs::write(&json_path, serde_json::to_string_pretty(&output)?)?;
    println!("\n\nResults saved to {:?}", json_path);

    Ok(())
}

struct DetailedResult {
    avg_latency: Duration,
    p50_latency: Duration,
    p99_latency: Duration,
    files_searched: usize,
    files_pruned_pct: f64,
}

async fn run_benchmark(
    file_paths: &[PathBuf],
    queries: &[Vec<f32>],
    k: usize,
    nprobe: usize,
    time_range: Option<(f64, f64)>,
) -> Result<DetailedResult, Box<dyn std::error::Error>> {
    let mut latencies: Vec<Duration> = Vec::with_capacity(queries.len());
    let mut total_files_searched = 0usize;
    let mut total_files_pruned = 0usize;
    let num_files = file_paths.len();

    for query in queries {
        let start = Instant::now();

        let builder = FederatedSearchBuilder::new(file_paths, query)
            .k(k)?
            .nprobe(nprobe)?;

        let (_, stats) = if let Some((min_ts, max_ts)) = time_range {
            builder.time_range(min_ts, max_ts).search_with_stats().await?
        } else {
            builder.search_with_stats().await?
        };

        latencies.push(start.elapsed());
        total_files_searched += stats.files_searched;
        total_files_pruned += stats.files_pruned_by_time;
    }

    latencies.sort();
    let n = latencies.len();

    let avg_latency = latencies.iter().sum::<Duration>() / n as u32;
    let p50_latency = latencies[n / 2];
    let p99_latency = latencies[(n * 99) / 100];

    let files_searched = total_files_searched / n;
    let files_pruned_pct = 100.0 * total_files_pruned as f64 / (n * num_files) as f64;

    Ok(DetailedResult {
        avg_latency,
        p50_latency,
        p99_latency,
        files_searched,
        files_pruned_pct,
    })
}

fn load_npy_f32(path: &Path) -> Result<Vec<Vec<f32>>, Box<dyn std::error::Error>> {
    let data = fs::read(path)?;

    if &data[..6] != b"\x93NUMPY" {
        return Err("Invalid numpy file".into());
    }

    let major = data[6];
    let header_len = if major == 1 {
        u16::from_le_bytes([data[8], data[9]]) as usize
    } else {
        u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize
    };

    let header_start = if major == 1 { 10 } else { 12 };
    let data_start = header_start + header_len;
    let header = std::str::from_utf8(&data[header_start..data_start])?;

    let shape_start = header.find("'shape': (").unwrap() + 10;
    let shape_end = header[shape_start..].find(')').unwrap() + shape_start;
    let shape_str = &header[shape_start..shape_end];
    let shape: Vec<usize> = shape_str
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();

    let n_vectors = shape[0];
    let dim = shape[1];

    let mut vectors = Vec::with_capacity(n_vectors);
    for i in 0..n_vectors {
        let mut vec = Vec::with_capacity(dim);
        for j in 0..dim {
            let offset = data_start + (i * dim + j) * 4;
            let val = f32::from_le_bytes([
                data[offset],
                data[offset + 1],
                data[offset + 2],
                data[offset + 3],
            ]);
            vec.push(val);
        }
        vectors.push(vec);
    }

    Ok(vectors)
}
