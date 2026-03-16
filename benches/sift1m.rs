mod bench_util;

use mimalloc::MiMalloc;
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use arrow::array::{Array, Float32Array, ListArray};
use pq_vector::{FederatedSearchBuilder, GlobalIndex, GlobalIndexBuilder, IndexBuilder};

use bench_util::to_mb;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

const DIM: usize = 128;
const K: usize = 10;
const NPROBE: usize = 8;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = BenchArgs::from_env();
    let data_dir = Path::new("data/sift1m/parquet");

    if !data_dir.exists() {
        eprintln!("SIFT1M data not found at {:?}", data_dir);
        eprintln!("Please run: python scripts/download_sift1m.py --output data/sift1m --num-files 10");
        return Ok(());
    }

    let mut file_paths: Vec<PathBuf> = fs::read_dir(data_dir)?
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .filter(|path| {
            path.extension().map_or(false, |ext| ext == "parquet")
                && !path.file_name().map_or(false, |n| n == "queries.parquet")
        })
        .collect();
    file_paths.sort();

    if file_paths.is_empty() {
        eprintln!("No parquet files found in {:?}", data_dir);
        return Ok(());
    }

    let num_files = file_paths.len();
    let num_queries = args.num_queries.unwrap_or(100);

    println!("=== SIFT1M Multi-File Vector Search Benchmark ===");
    println!("Data directory: {:?}", data_dir);
    println!("Number of files: {}", num_files);
    println!("k: {}, nprobe: {}", K, NPROBE);
    println!("Number of queries: {}", num_queries);
    println!();

    println!("=== Loading queries and ground truth ===");
    let (queries, ground_truth) = load_queries_and_ground_truth(data_dir, num_queries).await?;
    println!("Loaded {} queries with ground truth", queries.len());

    println!("\n=== Building per-file indexes ===");
    let build_start = Instant::now();
    for path in &file_paths {
        if !has_index(path)? {
            IndexBuilder::new(path, "embedding").build_inplace()?;
        }
    }
    let federated_build_time = build_start.elapsed();
    println!("Per-file index build time: {:?}", federated_build_time);

    println!("\n=== Building global index ===");
    let global_index_path = data_dir.join("global_index.bin");
    let (global_index, global_build_time) = if global_index_path.exists() {
        println!("Loading existing global index...");
        let load_start = Instant::now();
        let index = GlobalIndex::load(&global_index_path)?;
        (index, load_start.elapsed())
    } else {
        let build_start = Instant::now();
        let index = GlobalIndexBuilder::new(&file_paths, "embedding").build()?;
        let build_time = build_start.elapsed();
        index.save(&global_index_path)?;
        (index, build_time)
    };
    println!("Global index time: {:?}", global_build_time);

    let global_index_size = fs::metadata(&global_index_path)?.len();
    println!("Global index size: {:.2} MB", to_mb(global_index_size));

    println!("\n=== Federated Search Benchmark ===");
    let federated_bench = run_federated_benchmark(&file_paths, &queries, K, NPROBE).await?;

    let federated_avg_time =
        federated_bench.times.iter().sum::<Duration>() / federated_bench.times.len() as u32;
    let federated_recall = compute_recall(&federated_bench.results, &ground_truth, num_files);

    println!("Average query time: {:?}", federated_avg_time);
    println!("Recall@{}: {:.2}%", K, federated_recall * 100.0);
    println!(
        "Files searched: {} ({:.1}%)",
        federated_bench.total_files_searched,
        100.0 * federated_bench.total_files_searched as f64 / (queries.len() * num_files) as f64
    );
    println!(
        "Files pruned: {} ({:.1}%)",
        federated_bench.total_files_pruned,
        100.0 * federated_bench.total_files_pruned as f64 / (queries.len() * num_files) as f64
    );

    let global_nprobe = NPROBE * num_files;
    println!("\n=== Global Index Search Benchmark ===");
    println!("Using nprobe={} (scaled by {} files)", global_nprobe, num_files);
    let global_bench = run_global_benchmark(&global_index, &queries, K, global_nprobe).await?;

    let global_avg_time =
        global_bench.times.iter().sum::<Duration>() / global_bench.times.len() as u32;
    let global_recall = compute_recall_global(&global_bench.results, &ground_truth);

    println!("Average query time: {:?}", global_avg_time);
    println!("Recall@{}: {:.2}%", K, global_recall * 100.0);
    println!(
        "Candidates: {}, Pruned: {} ({:.1}%), Full: {}",
        global_bench.total_candidates,
        global_bench.total_pruned,
        100.0 * global_bench.total_pruned as f64 / global_bench.total_candidates as f64,
        global_bench.total_full_computations
    );

    println!("\n=== Summary (SIFT1M) ===");
    println!(
        "| Approach  | nprobe | Build Time | Avg Query | Recall@{} |",
        K
    );
    println!("|-----------|--------|------------|-----------|----------|");
    println!(
        "| Federated | {:>6} | {:>10.2?} | {:>9.2?} | {:>7.2}% |",
        NPROBE,
        federated_build_time,
        federated_avg_time,
        federated_recall * 100.0
    );
    println!(
        "| Global    | {:>6} | {:>10.2?} | {:>9.2?} | {:>7.2}% |",
        global_nprobe, global_build_time, global_avg_time, global_recall * 100.0
    );

    println!(
        "\nSpeedup (Global vs Federated): {:.2}x",
        federated_avg_time.as_secs_f64() / global_avg_time.as_secs_f64()
    );

    Ok(())
}

fn has_index(path: &Path) -> Result<bool, Box<dyn std::error::Error>> {
    Ok(pq_vector::has_pq_vector_index(path)?)
}

async fn load_queries_and_ground_truth(
    data_dir: &Path,
    num_queries: usize,
) -> Result<(Vec<Vec<f32>>, Vec<Vec<i32>>), Box<dyn std::error::Error>> {
    let query_path = data_dir.join("queries.parquet");
    let file = fs::File::open(&query_path)?;
    let builder = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)?;
    let reader = builder.build()?;

    let mut queries: Vec<Vec<f32>> = Vec::new();
    for batch in reader {
        let batch = batch?;
        let embedding_col = batch.column_by_name("embedding").unwrap();
        let list_array = embedding_col.as_any().downcast_ref::<ListArray>().unwrap();
        let values = list_array.values();
        let float_array = values.as_any().downcast_ref::<Float32Array>().unwrap();

        for row in 0..list_array.len() {
            if queries.len() >= num_queries {
                break;
            }
            let start = list_array.value_offsets()[row] as usize;
            let end = list_array.value_offsets()[row + 1] as usize;
            let vec: Vec<f32> = (start..end).map(|i| float_array.value(i)).collect();
            queries.push(vec);
        }
    }

    let gt_path = data_dir.join("ground_truth.npy");
    let ground_truth = load_npy_i32(&gt_path, num_queries)?;

    Ok((queries, ground_truth))
}

fn load_npy_i32(path: &Path, num_queries: usize) -> Result<Vec<Vec<i32>>, Box<dyn std::error::Error>> {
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
    let dims: Vec<usize> = shape_str
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();

    let n_queries = dims[0].min(num_queries);
    let k_gt = dims[1];

    let mut result = Vec::with_capacity(n_queries);
    for i in 0..n_queries {
        let row_start = data_start + i * k_gt * 4;
        let row: Vec<i32> = (0..k_gt)
            .map(|j| {
                let offset = row_start + j * 4;
                i32::from_le_bytes([data[offset], data[offset + 1], data[offset + 2], data[offset + 3]])
            })
            .collect();
        result.push(row);
    }

    Ok(result)
}

struct FederatedBenchResult {
    results: Vec<Vec<(usize, u32)>>,
    times: Vec<Duration>,
    total_files_searched: usize,
    total_files_pruned: usize,
}

async fn run_federated_benchmark(
    file_paths: &[PathBuf],
    queries: &[Vec<f32>],
    k: usize,
    nprobe: usize,
) -> Result<FederatedBenchResult, Box<dyn std::error::Error>> {
    let mut results = Vec::with_capacity(queries.len());
    let mut times = Vec::with_capacity(queries.len());
    let mut total_files_searched = 0usize;
    let mut total_files_pruned = 0usize;

    for query in queries {
        let start = Instant::now();
        let (search_results, stats) = FederatedSearchBuilder::new(file_paths, query)
            .k(k)?
            .nprobe(nprobe)?
            .search_with_stats()
            .await?;
        let elapsed = start.elapsed();

        let result: Vec<(usize, u32)> = search_results
            .iter()
            .map(|r| (r.file_idx, r.row_idx))
            .collect();

        results.push(result);
        times.push(elapsed);
        total_files_searched += stats.files_searched;
        total_files_pruned += stats.files_pruned;
    }

    Ok(FederatedBenchResult {
        results,
        times,
        total_files_searched,
        total_files_pruned,
    })
}

struct GlobalBenchResult {
    results: Vec<Vec<(usize, u32)>>,
    times: Vec<Duration>,
    total_candidates: usize,
    total_pruned: usize,
    total_full_computations: usize,
}

async fn run_global_benchmark(
    index: &GlobalIndex,
    queries: &[Vec<f32>],
    k: usize,
    nprobe: usize,
) -> Result<GlobalBenchResult, Box<dyn std::error::Error>> {
    let mut results = Vec::with_capacity(queries.len());
    let mut times = Vec::with_capacity(queries.len());
    let mut total_candidates = 0usize;
    let mut total_pruned = 0usize;
    let mut total_full_computations = 0usize;

    for query in queries {
        let start = Instant::now();
        let (search_results, stats) = index.search_with_stats(query, k, nprobe).await?;
        let elapsed = start.elapsed();

        let result: Vec<(usize, u32)> = search_results
            .iter()
            .map(|r| (r.vector_ref.file_idx as usize, r.vector_ref.row_idx))
            .collect();

        results.push(result);
        times.push(elapsed);
        total_candidates += stats.candidates;
        total_pruned += stats.pruned_by_partial;
        total_full_computations += stats.full_computations;
    }

    Ok(GlobalBenchResult {
        results,
        times,
        total_candidates,
        total_pruned,
        total_full_computations,
    })
}

fn compute_recall(
    results: &[Vec<(usize, u32)>],
    ground_truth: &[Vec<i32>],
    num_files: usize,
) -> f64 {
    let mut total_hits = 0usize;
    let mut total_expected = 0usize;

    let vectors_per_file = 1_000_000 / num_files;

    for (result, truth) in results.iter().zip(ground_truth.iter()) {
        let result_set: HashSet<_> = result.iter().collect();

        let k = result.len().min(truth.len());
        for gt_idx in truth.iter().take(k) {
            let file_idx = (*gt_idx as usize) / vectors_per_file;
            let row_idx = (*gt_idx as usize) % vectors_per_file;
            if result_set.contains(&(file_idx, row_idx as u32)) {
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

fn compute_recall_global(
    results: &[Vec<(usize, u32)>],
    ground_truth: &[Vec<i32>],
) -> f64 {
    compute_recall(results, ground_truth, 10)
}

#[derive(Debug, Default)]
struct BenchArgs {
    num_queries: Option<usize>,
}

impl BenchArgs {
    fn from_env() -> Self {
        let mut args = std::env::args().skip(1);
        let mut parsed = Self::default();

        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--num-queries" | "-q" => {
                    if let Some(value) = args.next() {
                        parsed.num_queries = value.parse().ok();
                    }
                }
                _ => {}
            }
        }
        parsed
    }
}
