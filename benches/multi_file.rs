mod bench_util;

use mimalloc::MiMalloc;
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use arrow::array::{Array, Float32Array, Int64Builder, ListArray, ListBuilder, Float32Builder};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use parquet::arrow::ArrowWriter;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use pq_vector::{IndexBuilder, FederatedSearchBuilder, GlobalIndex, GlobalIndexBuilder};

use bench_util::to_mb;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

const TOTAL_VECTORS: usize = 100_000;
const DIM: usize = 128;
const BATCH_SIZE: usize = 10_000;
const K: usize = 10;
const NPROBE: usize = 8;
const NUM_QUERIES: usize = 100;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = BenchArgs::from_env();
    let data_dir = Path::new("data/multi_file_bench");
    fs::create_dir_all(data_dir)?;

    let num_files = args.num_files.unwrap_or(10);
    let vectors_per_file = TOTAL_VECTORS / num_files;

    println!("=== Multi-File Vector Search Benchmark ===");
    println!("Total vectors: {}", TOTAL_VECTORS);
    println!("Dimension: {}", DIM);
    println!("Number of files: {}", num_files);
    println!("Vectors per file: {}", vectors_per_file);
    println!("k: {}, nprobe: {}", K, NPROBE);
    println!();

    println!("=== Generating test data ===");
    let file_paths = generate_multi_file_data(data_dir, num_files, vectors_per_file, DIM)?;
    println!("Generated {} files", file_paths.len());

    println!("\n=== Generating queries and ground truth ===");
    let (queries, ground_truth) = generate_queries_with_ground_truth(
        &file_paths,
        NUM_QUERIES,
        K,
    ).await?;
    println!("Generated {} queries with ground truth", queries.len());

    println!("\n=== Building per-file indexes ===");
    let build_start = Instant::now();
    for path in &file_paths {
        IndexBuilder::new(path, "embedding")
            .build_inplace()?;
    }
    let federated_build_time = build_start.elapsed();
    println!("Per-file index build time: {:?}", federated_build_time);

    println!("\n=== Building global index ===");
    let build_start = Instant::now();
    let global_index = GlobalIndexBuilder::new(&file_paths, "embedding")
        .build()?;
    let global_build_time = build_start.elapsed();
    println!("Global index build time: {:?}", global_build_time);

    let global_index_path = data_dir.join("global_index.bin");
    global_index.save(&global_index_path)?;
    let global_index_size = fs::metadata(&global_index_path)?.len();
    println!("Global index size: {:.2} MB", to_mb(global_index_size));

    println!("\n=== Federated Search Benchmark ===");
    let federated_bench = run_federated_benchmark(
        &file_paths,
        &queries,
        K,
        NPROBE,
    ).await?;

    let federated_avg_time = federated_bench.times.iter().sum::<Duration>() / federated_bench.times.len() as u32;
    let federated_recall = compute_recall(&federated_bench.results, &ground_truth);

    println!("Average query time: {:?}", federated_avg_time);
    println!("Recall@{}: {:.2}%", K, federated_recall * 100.0);
    println!("Files searched: {} ({:.1}%)",
        federated_bench.total_files_searched,
        100.0 * federated_bench.total_files_searched as f64 / (NUM_QUERIES * num_files) as f64
    );
    println!("Files pruned: {} ({:.1}%)",
        federated_bench.total_files_pruned,
        100.0 * federated_bench.total_files_pruned as f64 / (NUM_QUERIES * num_files) as f64
    );

    let global_nprobe = NPROBE * num_files;
    println!("\n=== Global Index Search Benchmark ===");
    println!("Using nprobe={} (scaled by {} files)", global_nprobe, num_files);
    let global_bench = run_global_benchmark(
        &global_index,
        &queries,
        K,
        global_nprobe,
    ).await?;

    let global_avg_time = global_bench.times.iter().sum::<Duration>() / global_bench.times.len() as u32;
    let global_recall = compute_recall(&global_bench.results, &ground_truth);

    println!("Average query time: {:?}", global_avg_time);
    println!("Recall@{}: {:.2}%", K, global_recall * 100.0);
    println!("Candidates: {}, Pruned by partial dist: {} ({:.1}%), Full computations: {}",
        global_bench.total_candidates,
        global_bench.total_pruned,
        100.0 * global_bench.total_pruned as f64 / global_bench.total_candidates as f64,
        global_bench.total_full_computations
    );

    println!("\n=== Summary ===");
    println!("| Approach  | nprobe | Build Time | Avg Query | Recall@{} |", K);
    println!("|-----------|--------|------------|-----------|----------|");
    println!(
        "| Federated | {:>6} | {:>10.2?} | {:>9.2?} | {:>7.2}% |",
        NPROBE, federated_build_time, federated_avg_time, federated_recall * 100.0
    );
    println!(
        "| Global    | {:>6} | {:>10.2?} | {:>9.2?} | {:>7.2}% |",
        global_nprobe, global_build_time, global_avg_time, global_recall * 100.0
    );

    println!("\nSpeedup (Global vs Federated): {:.2}x",
        federated_avg_time.as_secs_f64() / global_avg_time.as_secs_f64());

    Ok(())
}

fn generate_multi_file_data(
    output_dir: &Path,
    num_files: usize,
    vectors_per_file: usize,
    dim: usize,
) -> Result<Vec<PathBuf>, Box<dyn std::error::Error>> {
    let mut rng = StdRng::seed_from_u64(42);
    let mut paths = Vec::with_capacity(num_files);

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new(
            "embedding",
            DataType::List(Arc::new(Field::new("item", DataType::Float32, true))),
            false,
        ),
    ]));

    for file_idx in 0..num_files {
        let path = output_dir.join(format!("file_{:03}.parquet", file_idx));

        let file = fs::File::create(&path)?;
        let mut writer = ArrowWriter::try_new(file, schema.clone(), None)?;

        let mut row = 0usize;
        let start_id = file_idx * vectors_per_file;

        while row < vectors_per_file {
            let count = (vectors_per_file - row).min(BATCH_SIZE);

            let mut id_builder = Int64Builder::with_capacity(count);
            let mut list_builder = ListBuilder::new(Float32Builder::with_capacity(count * dim));

            for i in 0..count {
                id_builder.append_value((start_id + row + i) as i64);
                for _ in 0..dim {
                    list_builder.values().append_value(rng.r#gen::<f32>());
                }
                list_builder.append(true);
            }

            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(id_builder.finish()),
                    Arc::new(list_builder.finish()),
                ],
            )?;
            writer.write(&batch)?;
            row += count;
        }

        writer.close()?;
        paths.push(path);
    }

    Ok(paths)
}

async fn generate_queries_with_ground_truth(
    file_paths: &[PathBuf],
    num_queries: usize,
    k: usize,
) -> Result<(Vec<Vec<f32>>, Vec<Vec<(usize, u32)>>), Box<dyn std::error::Error>> {
    let mut rng = StdRng::seed_from_u64(123);
    let queries: Vec<Vec<f32>> = (0..num_queries)
        .map(|_| (0..DIM).map(|_| rng.r#gen::<f32>()).collect())
        .collect();

    let mut all_vectors: Vec<(usize, u32, Vec<f32>)> = Vec::new();

    for (file_idx, path) in file_paths.iter().enumerate() {
        let file = fs::File::open(path)?;
        let builder = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)?;
        let reader = builder.build()?;

        let mut row_idx = 0u32;
        for batch in reader {
            let batch = batch?;
            let embedding_col = batch.column_by_name("embedding").unwrap();
            let list_array = embedding_col.as_any().downcast_ref::<ListArray>().unwrap();
            let values = list_array.values();
            let float_array = values.as_any().downcast_ref::<Float32Array>().unwrap();

            for row in 0..list_array.len() {
                let start = list_array.value_offsets()[row] as usize;
                let end = list_array.value_offsets()[row + 1] as usize;
                let vec: Vec<f32> = (start..end).map(|i| float_array.value(i)).collect();
                all_vectors.push((file_idx, row_idx, vec));
                row_idx += 1;
            }
        }
    }

    let mut ground_truth: Vec<Vec<(usize, u32)>> = Vec::with_capacity(num_queries);

    for query in &queries {
        let mut distances: Vec<(usize, u32, f32)> = all_vectors
            .iter()
            .map(|(file_idx, row_idx, vec)| {
                let dist = squared_l2_distance(query, vec).sqrt();
                (*file_idx, *row_idx, dist)
            })
            .collect();

        distances.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap());
        let top_k: Vec<(usize, u32)> = distances
            .into_iter()
            .take(k)
            .map(|(file_idx, row_idx, _)| (file_idx, row_idx))
            .collect();
        ground_truth.push(top_k);
    }

    Ok((queries, ground_truth))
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
    ground_truth: &[Vec<(usize, u32)>],
) -> f64 {
    let mut total_hits = 0usize;
    let mut total_expected = 0usize;

    for (result, truth) in results.iter().zip(ground_truth.iter()) {
        let result_set: HashSet<_> = result.iter().collect();
        let hits = truth.iter().filter(|t| result_set.contains(t)).count();
        total_hits += hits;
        total_expected += truth.len();
    }

    if total_expected == 0 {
        return 0.0;
    }

    total_hits as f64 / total_expected as f64
}

fn squared_l2_distance(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y) * (x - y))
        .sum()
}

#[derive(Debug, Default)]
struct BenchArgs {
    num_files: Option<usize>,
}

impl BenchArgs {
    fn from_env() -> Self {
        let mut args = std::env::args().skip(1);
        let mut parsed = Self::default();

        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--num-files" | "-n" => {
                    if let Some(value) = args.next() {
                        parsed.num_files = value.parse().ok();
                    }
                }
                _ => {}
            }
        }
        parsed
    }
}
