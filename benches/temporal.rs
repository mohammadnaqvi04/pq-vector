mod bench_util;

use mimalloc::MiMalloc;
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use pq_vector::{FederatedSearchBuilder, IndexBuilder};

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

use arrow::array::{Array, Int64Array};

const K: usize = 10;
const NPROBE: usize = 8;

// Selectivity levels to test (powers of 2)
const FILTER_POWERS: &[i32] = &[-10, -8, -6, -4, -3, -2, -1, 0];

/// Maps (file_idx, row_idx) -> original_id
struct IdMapping {
    // For each file, maps row_idx -> original_id
    file_mappings: Vec<Vec<i64>>,
}

impl IdMapping {
    fn load(file_paths: &[PathBuf]) -> Result<Self, Box<dyn std::error::Error>> {
        let mut file_mappings = Vec::with_capacity(file_paths.len());

        for path in file_paths {
            let file = fs::File::open(path)?;
            let builder = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)?;
            let reader = builder.build()?;

            let mut ids = Vec::new();
            for batch in reader {
                let batch = batch?;
                let id_col = batch.column_by_name("id").unwrap();
                let id_array = id_col.as_any().downcast_ref::<Int64Array>().unwrap();
                for i in 0..id_array.len() {
                    ids.push(id_array.value(i));
                }
            }
            file_mappings.push(ids);
        }

        Ok(Self { file_mappings })
    }

    fn get_original_id(&self, file_idx: usize, row_idx: u32) -> i64 {
        self.file_mappings[file_idx][row_idx as usize]
    }
}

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

    println!("=== Temporal Vector Search Benchmark ===");
    println!("Data directory: {:?}", data_dir);
    println!("Number of files: {}", num_files);
    println!("k: {}, nprobe: {}", K, NPROBE);
    println!();

    // Load query vectors
    let query_vectors = load_npy_f32(&queries_dir.join("query_vectors.npy"))?;
    let num_queries = query_vectors.len();
    println!("Loaded {} queries", num_queries);

    // Load ID mapping for recall computation
    println!("Loading ID mappings...");
    let id_mapping = IdMapping::load(&file_paths)?;
    println!("Loaded ID mappings for {} files", file_paths.len());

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
    println!("Index build time: {:?}", build_time);

    // Print table header
    println!("\n=== Results ===");
    println!(
        "| {:>12} | {:>10} | {:>12} | {:>12} | {:>10} | {:>10} |",
        "Selectivity", "Files Used", "Avg Time", "Files Pruned", "Recall@10", "Speedup"
    );
    println!("|{:-^14}|{:-^12}|{:-^14}|{:-^14}|{:-^12}|{:-^12}|", "", "", "", "", "", "");

    // Baseline: no temporal filtering (selectivity = 100%)
    let baseline_results = run_benchmark_no_filter(&file_paths, &query_vectors, K, NPROBE, &id_mapping).await?;
    let baseline_avg_time = baseline_results.avg_time;

    println!(
        "| {:>12} | {:>10} | {:>12.2?} | {:>12} | {:>9.2}% | {:>10} |",
        "100% (base)",
        format!("{}/{}", baseline_results.files_searched, num_files),
        baseline_avg_time,
        baseline_results.files_pruned,
        100.0, // baseline recall is 100% by definition
        "1.00x"
    );

    // Test each selectivity level
    for &power in FILTER_POWERS {
        if power == 0 {
            continue; // Skip 100%, already done as baseline
        }

        let selectivity = 2.0_f64.powi(power);
        let selectivity_pct = selectivity * 100.0;

        // Load query ranges and ground truth for this selectivity
        let ranges_path = queries_dir.join(format!("ranges_2pow{}.npy", power));
        let gt_path = queries_dir.join(format!("ground_truth_2pow{}.npy", power));

        if !ranges_path.exists() || !gt_path.exists() {
            println!("| {:>11.4}% | Skipped - no data |", selectivity_pct);
            continue;
        }

        let query_ranges = load_npy_f64_2d(&ranges_path)?;
        let ground_truth = load_npy_i32_2d(&gt_path)?;

        let bench_results = run_benchmark_with_filter(
            &file_paths,
            &query_vectors,
            &query_ranges,
            K,
            NPROBE,
            &id_mapping,
        )
        .await?;

        let recall = compute_recall(&bench_results.results, &ground_truth);
        let speedup = baseline_avg_time.as_secs_f64() / bench_results.avg_time.as_secs_f64();

        println!(
            "| {:>11.4}% | {:>10} | {:>12.2?} | {:>12} | {:>9.2}% | {:>9.2}x |",
            selectivity_pct,
            format!("{}/{}", bench_results.files_searched, num_files),
            bench_results.avg_time,
            bench_results.files_pruned_by_time,
            recall * 100.0,
            speedup
        );
    }

    println!();
    println!("Legend:");
    println!("  Selectivity: % of data matching the time filter");
    println!("  Files Used: avg files searched per query / total files");
    println!("  Files Pruned: files skipped due to time range (total across all queries)");
    println!("  Recall@10: % of true top-10 found");
    println!("  Speedup: vs baseline (no time filter)");

    Ok(())
}

struct BenchmarkResults {
    results: Vec<Vec<i32>>, // row indices for recall computation
    avg_time: Duration,
    files_searched: usize,
    files_pruned: usize,
    files_pruned_by_time: usize,
}

async fn run_benchmark_no_filter(
    file_paths: &[PathBuf],
    queries: &[Vec<f32>],
    k: usize,
    nprobe: usize,
    id_mapping: &IdMapping,
) -> Result<BenchmarkResults, Box<dyn std::error::Error>> {
    let mut all_results = Vec::with_capacity(queries.len());
    let mut total_time = Duration::ZERO;
    let mut total_files_searched = 0;
    let mut total_files_pruned = 0;

    for query in queries {
        let start = Instant::now();
        let (results, stats) = FederatedSearchBuilder::new(file_paths, query)
            .k(k)?
            .nprobe(nprobe)?
            .search_with_stats()
            .await?;
        total_time += start.elapsed();

        // Convert (file_idx, row_idx) to original index using id_mapping
        let row_indices: Vec<i32> = results
            .iter()
            .map(|r| id_mapping.get_original_id(r.file_idx, r.row_idx) as i32)
            .collect();
        all_results.push(row_indices);

        total_files_searched += stats.files_searched;
        total_files_pruned += stats.files_pruned;
    }

    Ok(BenchmarkResults {
        results: all_results,
        avg_time: total_time / queries.len() as u32,
        files_searched: total_files_searched / queries.len(),
        files_pruned: total_files_pruned,
        files_pruned_by_time: 0,
    })
}

async fn run_benchmark_with_filter(
    file_paths: &[PathBuf],
    queries: &[Vec<f32>],
    query_ranges: &[(f64, f64)],
    k: usize,
    nprobe: usize,
    id_mapping: &IdMapping,
) -> Result<BenchmarkResults, Box<dyn std::error::Error>> {
    let mut all_results = Vec::with_capacity(queries.len());
    let mut total_time = Duration::ZERO;
    let mut total_files_searched = 0;
    let mut total_files_pruned = 0;
    let mut total_files_pruned_by_time = 0;

    for (query, &(min_ts, max_ts)) in queries.iter().zip(query_ranges.iter()) {
        let start = Instant::now();
        let (results, stats) = FederatedSearchBuilder::new(file_paths, query)
            .k(k)?
            .nprobe(nprobe)?
            .time_range(min_ts, max_ts)
            .search_with_stats()
            .await?;
        total_time += start.elapsed();

        // Convert (file_idx, row_idx) to original index using id_mapping
        let row_indices: Vec<i32> = results
            .iter()
            .map(|r| id_mapping.get_original_id(r.file_idx, r.row_idx) as i32)
            .collect();
        all_results.push(row_indices);

        total_files_searched += stats.files_searched;
        total_files_pruned += stats.files_pruned;
        total_files_pruned_by_time += stats.files_pruned_by_time;
    }

    let num_queries = queries.len();
    Ok(BenchmarkResults {
        results: all_results,
        avg_time: total_time / num_queries as u32,
        files_searched: total_files_searched / num_queries,
        files_pruned: total_files_pruned,
        files_pruned_by_time: total_files_pruned_by_time,
    })
}

fn compute_recall(results: &[Vec<i32>], ground_truth: &[Vec<i32>]) -> f64 {
    let mut total_hits = 0;
    let mut total_expected = 0;

    for (result, truth) in results.iter().zip(ground_truth.iter()) {
        let result_set: HashSet<_> = result.iter().collect();
        let k = result.len().min(truth.len());

        for gt_idx in truth.iter().take(k) {
            if *gt_idx >= 0 && result_set.contains(gt_idx) {
                total_hits += 1;
            }
        }
        total_expected += k;
    }

    if total_expected == 0 {
        return 0.0;
    }

    total_hits as f64 / total_expected as f64
}

// NPY file readers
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

fn load_npy_f64_2d(path: &Path) -> Result<Vec<(f64, f64)>, Box<dyn std::error::Error>> {
    let data = fs::read(path)?;
    let (header_len, shape, _dtype) = parse_npy_header(&data)?;

    let data_start = header_len;
    let n_rows = shape[0];

    let mut result = Vec::with_capacity(n_rows);
    for i in 0..n_rows {
        let offset1 = data_start + i * 16;
        let offset2 = data_start + i * 16 + 8;
        let val1 = f64::from_le_bytes([
            data[offset1],
            data[offset1 + 1],
            data[offset1 + 2],
            data[offset1 + 3],
            data[offset1 + 4],
            data[offset1 + 5],
            data[offset1 + 6],
            data[offset1 + 7],
        ]);
        let val2 = f64::from_le_bytes([
            data[offset2],
            data[offset2 + 1],
            data[offset2 + 2],
            data[offset2 + 3],
            data[offset2 + 4],
            data[offset2 + 5],
            data[offset2 + 6],
            data[offset2 + 7],
        ]);
        result.push((val1, val2));
    }

    Ok(result)
}

fn load_npy_i32_2d(path: &Path) -> Result<Vec<Vec<i32>>, Box<dyn std::error::Error>> {
    let data = fs::read(path)?;
    let (header_len, shape, _dtype) = parse_npy_header(&data)?;

    let data_start = header_len;
    let n_rows = shape[0];
    let n_cols = shape[1];

    let mut result = Vec::with_capacity(n_rows);
    for i in 0..n_rows {
        let mut row = Vec::with_capacity(n_cols);
        for j in 0..n_cols {
            let offset = data_start + (i * n_cols + j) * 4;
            let val = i32::from_le_bytes([
                data[offset],
                data[offset + 1],
                data[offset + 2],
                data[offset + 3],
            ]);
            row.push(val);
        }
        result.push(row);
    }

    Ok(result)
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
