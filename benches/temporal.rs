mod bench_util;

use mimalloc::MiMalloc;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use pq_vector::{FederatedSearchBuilder, IndexBuilder};

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

const K: usize = 10;
const NPROBE: usize = 8;

// Selectivity levels to test (as fractions of the timeline)
// These represent "search the last X% of the timeline"
const SELECTIVITIES: &[(f64, &str)] = &[
    (0.01, "1%"),
    (0.05, "5%"),
    (0.10, "10%"),
    (0.20, "20%"),
    (0.50, "50%"),
    (1.00, "100%"),
];

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let data_dir = Path::new("data/sift_temporal");
    let parquet_dir = data_dir.join("parquet");
    let queries_dir = data_dir.join("queries");

    if !parquet_dir.exists() {
        eprintln!("Temporal SIFT data not found at {:?}", parquet_dir);
        eprintln!("Please run: python scripts/generate_temporal_sift.py");
        return Ok(());
    }

    // Load parquet files
    let mut file_paths: Vec<PathBuf> = fs::read_dir(&parquet_dir)?
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .filter(|path| {
            path.extension().map_or(false, |ext| ext == "parquet")
                && path.file_name().map_or(false, |n| {
                    n.to_string_lossy().starts_with("sift_temporal_")
                })
        })
        .collect();
    file_paths.sort();

    let num_files = file_paths.len();

    println!("╔══════════════════════════════════════════════════════════════════╗");
    println!("║     Temporal File-Pruning Benchmark: Latency vs Selectivity      ║");
    println!("╚══════════════════════════════════════════════════════════════════╝");
    println!();
    println!("Workload: 'Find k-NN from the last X% of the timeline'");
    println!("Data: SIFT1M vectors partitioned into {} time-ordered parquet files", num_files);
    println!("Each file covers ~{:.0}% of the timeline", 100.0 / num_files as f64);
    println!();
    println!("Parameters: k={}, nprobe={}", K, NPROBE);
    println!();

    // Load query vectors
    let query_vectors = load_npy_f32(&queries_dir.join("query_vectors.npy"))?;
    let num_queries = query_vectors.len();
    println!("Queries: {}", num_queries);

    // Build indexes if needed
    println!("\n=== Building indexes ===");
    let build_start = Instant::now();
    for path in &file_paths {
        if !pq_vector::has_pq_vector_index(path)? {
            IndexBuilder::new(path, "embedding").build_inplace()?;
            println!("  Built index for {:?}", path.file_name().unwrap());
        }
    }
    let build_time = build_start.elapsed();
    if build_time.as_millis() > 100 {
        println!("Index build time: {:?}", build_time);
    } else {
        println!("Indexes already built.");
    }

    // Run baseline (100% selectivity = no time filter)
    println!("\n=== Running benchmark ===");
    let baseline = run_benchmark(&file_paths, &query_vectors, K, NPROBE, None).await?;

    println!();
    println!("┌────────────┬─────────────┬──────────────┬─────────────┬──────────┐");
    println!("│ Time Range │ Avg Latency │ Files Pruned │ Files/Query │  Speedup │");
    println!("├────────────┼─────────────┼──────────────┼─────────────┼──────────┤");

    // Baseline row
    println!(
        "│ {:>10} │ {:>9.2?} │ {:>12} │ {:>11.1} │ {:>8} │",
        "100% (all)",
        baseline.avg_time,
        format!("{}/{}", 0, num_files * num_queries),
        baseline.files_searched as f64,
        "baseline"
    );

    // Test each selectivity level (simulating "last X%" queries)
    for &(selectivity, label) in SELECTIVITIES.iter() {
        if selectivity >= 1.0 {
            continue; // Skip 100%, already done as baseline
        }

        // "Last X%" means time range [1.0 - selectivity, 1.0]
        let min_ts = 1.0 - selectivity;
        let max_ts = 1.0;

        let result = run_benchmark(
            &file_paths,
            &query_vectors,
            K,
            NPROBE,
            Some((min_ts, max_ts)),
        )
        .await?;

        let speedup = baseline.avg_time.as_secs_f64() / result.avg_time.as_secs_f64();
        let expected_files = (selectivity * num_files as f64).ceil() as usize;

        println!(
            "│ {:>10} │ {:>9.2?} │ {:>12} │ {:>11.1} │ {:>7.2}x │",
            format!("last {}", label),
            result.avg_time,
            format!("{}/{}", result.files_pruned_by_time, num_files * num_queries),
            result.files_searched as f64,
            speedup
        );
    }

    println!("└────────────┴─────────────┴──────────────┴─────────────┴──────────┘");

    println!();
    println!("Key insight: Queries targeting recent data skip older files entirely,");
    println!("achieving latency proportional to the time window size.");
    println!();
    println!("This is valuable for:");
    println!("  - Log/event similarity search ('errors like this in last hour')");
    println!("  - Time-series anomaly detection ('patterns like this recently')");
    println!("  - RAG over temporal data ('discussions about X last week')");

    Ok(())
}

struct BenchmarkResult {
    avg_time: Duration,
    files_searched: usize,
    files_pruned_by_time: usize,
}

async fn run_benchmark(
    file_paths: &[PathBuf],
    queries: &[Vec<f32>],
    k: usize,
    nprobe: usize,
    time_range: Option<(f64, f64)>,
) -> Result<BenchmarkResult, Box<dyn std::error::Error>> {
    let mut total_time = Duration::ZERO;
    let mut total_files_searched = 0;
    let mut total_files_pruned_by_time = 0;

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

        total_time += start.elapsed();
        total_files_searched += stats.files_searched;
        total_files_pruned_by_time += stats.files_pruned_by_time;
    }

    let num_queries = queries.len();
    Ok(BenchmarkResult {
        avg_time: total_time / num_queries as u32,
        files_searched: total_files_searched / num_queries,
        files_pruned_by_time: total_files_pruned_by_time,
    })
}

// NPY file reader
fn load_npy_f32(path: &Path) -> Result<Vec<Vec<f32>>, Box<dyn std::error::Error>> {
    let data = fs::read(path)?;
    let (header_len, shape, _dtype) = parse_npy_header(&data)?;

    let data_start = header_len;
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

fn parse_npy_header(data: &[u8]) -> Result<(usize, Vec<usize>, String), Box<dyn std::error::Error>> {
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

    // Parse shape
    let shape_start = header.find("'shape': (").unwrap() + 10;
    let shape_end = header[shape_start..].find(')').unwrap() + shape_start;
    let shape_str = &header[shape_start..shape_end];
    let shape: Vec<usize> = shape_str
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();

    // Parse dtype
    let dtype = if header.contains("'<f4'") || header.contains("float32") {
        "f32"
    } else if header.contains("'<f8'") || header.contains("float64") {
        "f64"
    } else if header.contains("'<i4'") || header.contains("int32") {
        "i32"
    } else {
        "unknown"
    };

    Ok((data_start, shape, dtype.to_string()))
}
