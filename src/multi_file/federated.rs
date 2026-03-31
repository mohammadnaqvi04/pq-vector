
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::fs::File;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

use parquet::file::reader::FileReader;
use parquet::file::serialized_reader::SerializedFileReader;

use crate::ivf::{TopkBuilder, read_index_from_parquet};

#[derive(Debug, Clone)]
pub struct FederatedSearchResult {
    pub file_idx: usize,
    pub file_path: PathBuf,
    pub row_idx: u32,
    pub distance: f32,
}

/// Time range for temporal filtering
#[derive(Debug, Clone, Copy)]
pub struct TimeRange {
    pub min: f64,
    pub max: f64,
}

impl TimeRange {
    pub fn new(min: f64, max: f64) -> Self {
        Self { min, max }
    }

    /// Check if this range overlaps with another
    pub fn overlaps(&self, other: &TimeRange) -> bool {
        self.min <= other.max && self.max >= other.min
    }
}

#[derive(Debug, Clone)]
pub struct FederatedSearchBuilder<'a> {
    paths: Vec<PathBuf>,
    query: &'a [f32],
    k: Option<NonZeroUsize>,
    nprobe: Option<NonZeroUsize>,
    per_file_k: Option<NonZeroUsize>,
    time_range: Option<TimeRange>,
}

impl<'a> FederatedSearchBuilder<'a> {
    pub fn new(paths: impl IntoIterator<Item = impl AsRef<Path>>, query: &'a [f32]) -> Self {
        Self {
            paths: paths.into_iter().map(|p| p.as_ref().to_path_buf()).collect(),
            query,
            k: None,
            nprobe: None,
            per_file_k: None,
            time_range: None,
        }
    }

    pub fn k(mut self, k: usize) -> Result<Self, Box<dyn std::error::Error>> {
        self.k = Some(NonZeroUsize::new(k).ok_or("k must be > 0")?);
        Ok(self)
    }

    pub fn nprobe(mut self, nprobe: usize) -> Result<Self, Box<dyn std::error::Error>> {
        self.nprobe = Some(NonZeroUsize::new(nprobe).ok_or("nprobe must be > 0")?);
        Ok(self)
    }

    pub fn per_file_k(mut self, per_file_k: usize) -> Result<Self, Box<dyn std::error::Error>> {
        self.per_file_k = Some(NonZeroUsize::new(per_file_k).ok_or("per_file_k must be > 0")?);
        Ok(self)
    }

    /// Set temporal filter: only search files whose time range overlaps [min_ts, max_ts]
    pub fn time_range(mut self, min_ts: f64, max_ts: f64) -> Self {
        self.time_range = Some(TimeRange::new(min_ts, max_ts));
        self
    }

    pub async fn search(self) -> Result<Vec<FederatedSearchResult>, Box<dyn std::error::Error>> {
        self.search_with_stats().await.map(|(results, _)| results)
    }

    pub async fn search_with_stats(self) -> Result<(Vec<FederatedSearchResult>, FederatedSearchStats), Box<dyn std::error::Error>> {
        let k = self.k.ok_or("k must be set")?;
        let nprobe = self.nprobe.ok_or("nprobe must be set")?;
        let per_file_k = self.per_file_k.unwrap_or(k);

        if self.paths.is_empty() {
            return Ok((Vec::new(), FederatedSearchStats::default()));
        }

        federated_search_with_stats(
            &self.paths,
            self.query,
            k,
            nprobe,
            per_file_k,
            self.time_range,
        ).await
    }
}

#[derive(Debug, Clone)]
struct HeapItem {
    file_idx: usize,
    row_idx: u32,
    distance: f32,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.distance == other.distance
    }
}

impl Eq for HeapItem {}

impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        self.distance
            .partial_cmp(&other.distance)
            .unwrap_or(Ordering::Equal)
    }
}

#[derive(Debug, Clone, Default)]
pub struct FederatedSearchStats {
    pub files_searched: usize,
    pub files_pruned: usize,
    /// Files skipped due to time range filtering (not overlapping with query time range)
    pub files_pruned_by_time: usize,
}

/// Read time range metadata from a parquet file's key-value metadata
fn read_file_time_range(path: &Path) -> Option<TimeRange> {
    let file = File::open(path).ok()?;
    let reader = SerializedFileReader::new(file).ok()?;
    let metadata = reader.metadata().file_metadata().key_value_metadata()?;

    let mut min_ts: Option<f64> = None;
    let mut max_ts: Option<f64> = None;

    for kv in metadata {
        if kv.key == "min_timestamp" {
            if let Some(ref value) = kv.value {
                min_ts = value.parse().ok();
            }
        } else if kv.key == "max_timestamp" {
            if let Some(ref value) = kv.value {
                max_ts = value.parse().ok();
            }
        }
    }

    match (min_ts, max_ts) {
        (Some(min), Some(max)) => Some(TimeRange::new(min, max)),
        _ => None,
    }
}

async fn federated_search_with_stats(
    paths: &[PathBuf],
    query: &[f32],
    k: NonZeroUsize,
    nprobe: NonZeroUsize,
    per_file_k: NonZeroUsize,
    time_range: Option<TimeRange>,
) -> Result<(Vec<FederatedSearchResult>, FederatedSearchStats), Box<dyn std::error::Error>> {
    let mut stats = FederatedSearchStats::default();

    let mut file_distances: Vec<(usize, PathBuf, f32)> = Vec::with_capacity(paths.len());

    for (file_idx, path) in paths.iter().enumerate() {
        // Check time range first (cheap metadata read)
        if let Some(ref query_time) = time_range {
            if let Some(file_time) = read_file_time_range(path) {
                if !query_time.overlaps(&file_time) {
                    stats.files_pruned_by_time += 1;
                    continue;
                }
            }
            // If no metadata, include the file (conservative)
        }

        let (index, _) = read_index_from_parquet(path)?;
        let min_dist_sq = index.min_centroid_distance_squared(query);
        let min_dist = min_dist_sq.sqrt();
        file_distances.push((file_idx, path.clone(), min_dist));
    }

    file_distances.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(Ordering::Equal));

    let k_val = k.get();
    let mut heap: BinaryHeap<HeapItem> = BinaryHeap::with_capacity(k_val + 1);

    for (file_idx, path, min_centroid_dist) in file_distances {
        if heap.len() >= k_val {
            if let Some(top) = heap.peek() {
                if min_centroid_dist > top.distance {
                    stats.files_pruned += 1;
                    continue;
                }
            }
        }

        stats.files_searched += 1;

        let results = TopkBuilder::new(&path, query)
            .k(per_file_k.get())?
            .nprobe(nprobe.get())?
            .search()
            .await?;

        for result in results {
            let item = HeapItem {
                file_idx,
                row_idx: result.row_idx,
                distance: result.distance,
            };

            if heap.len() < k_val {
                heap.push(item);
            } else if let Some(top) = heap.peek() {
                if item.distance < top.distance {
                    heap.pop();
                    heap.push(item);
                }
            }
        }
    }

    let mut results: Vec<FederatedSearchResult> = heap
        .into_iter()
        .map(|item| FederatedSearchResult {
            file_idx: item.file_idx,
            file_path: paths[item.file_idx].clone(),
            row_idx: item.row_idx,
            distance: item.distance,
        })
        .collect();

    results.sort_by(|a, b| {
        a.distance
            .partial_cmp(&b.distance)
            .unwrap_or(Ordering::Equal)
    });

    Ok((results, stats))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::IndexBuilder;
    use arrow::array::types::Float32Type;
    use arrow::array::{Int32Array, ListArray};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use parquet::arrow::ArrowWriter;
    use std::fs::File;
    use std::sync::Arc;
    use tempfile::TempDir;

    fn create_test_parquet(
        path: &Path,
        vectors: Vec<Vec<f32>>,
        start_id: i32,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "embedding",
                DataType::List(Arc::new(Field::new("item", DataType::Float32, true))),
                false,
            ),
        ]));

        let n = vectors.len();
        let ids = Int32Array::from((0..n as i32).map(|i| start_id + i).collect::<Vec<_>>());
        let vec_data: Vec<Option<Vec<Option<f32>>>> = vectors
            .into_iter()
            .map(|v| Some(v.into_iter().map(Some).collect()))
            .collect();
        let vec_array = ListArray::from_iter_primitive::<Float32Type, _, _>(vec_data);

        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(ids), Arc::new(vec_array)],
        )?;

        let file = File::create(path)?;
        let mut writer = ArrowWriter::try_new(file, schema, None)?;
        writer.write(&batch)?;
        writer.close()?;

        Ok(())
    }

    #[tokio::test]
    async fn test_federated_search_basic() {
        let temp_dir = TempDir::new().unwrap();

        let file1 = temp_dir.path().join("file1.parquet");
        let file2 = temp_dir.path().join("file2.parquet");

        create_test_parquet(
            &file1,
            vec![
                vec![0.0, 0.0],
                vec![0.1, 0.1],
                vec![0.2, 0.2],
            ],
            0,
        ).unwrap();

        create_test_parquet(
            &file2,
            vec![
                vec![1.0, 1.0],
                vec![1.1, 1.1],
                vec![5.0, 5.0],
            ],
            100,
        ).unwrap();

        IndexBuilder::new(&file1, "embedding").build_inplace().unwrap();
        IndexBuilder::new(&file2, "embedding").build_inplace().unwrap();

        let query = vec![0.0, 0.0];
        let results = FederatedSearchBuilder::new([&file1, &file2], &query)
            .k(3).unwrap()
            .nprobe(10).unwrap()
            .search()
            .await
            .unwrap();

        assert_eq!(results.len(), 3);

        assert_eq!(results[0].file_idx, 0);
        assert_eq!(results[0].row_idx, 0);
        assert!(results[0].distance < 0.01);

        for i in 1..results.len() {
            assert!(results[i].distance >= results[i-1].distance);
        }
    }

    #[tokio::test]
    async fn test_federated_search_results_from_multiple_files() {
        let temp_dir = TempDir::new().unwrap();

        let file1 = temp_dir.path().join("file1.parquet");
        let file2 = temp_dir.path().join("file2.parquet");

        create_test_parquet(
            &file1,
            vec![
                vec![0.0, 0.0],
                vec![0.5, 0.4],
                vec![1.0, 0.0],
            ],
            0,
        ).unwrap();

        create_test_parquet(
            &file2,
            vec![
                vec![0.4, 0.5],
                vec![0.6, 0.5],
                vec![5.0, 5.0],
            ],
            100,
        ).unwrap();

        IndexBuilder::new(&file1, "embedding").build_inplace().unwrap();
        IndexBuilder::new(&file2, "embedding").build_inplace().unwrap();

        let query = vec![0.5, 0.5];
        let results = FederatedSearchBuilder::new([&file1, &file2], &query)
            .k(3).unwrap()
            .nprobe(10).unwrap()
            .search()
            .await
            .unwrap();

        assert_eq!(results.len(), 3);

        let file_indices: Vec<_> = results.iter().map(|r| r.file_idx).collect();
        assert!(file_indices.contains(&0), "Should have result from file 0");
        assert!(file_indices.contains(&1), "Should have result from file 1");
    }
}
