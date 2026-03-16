
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::fs::File;
use std::io::{Read, Write};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

use arrow::array::{Array, Float32Array, Float64Array, ListArray};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use crate::ivf::{squared_l2_distance, EmbeddingColumn, EmbeddingDim, Embeddings};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VectorRef {
    pub file_idx: u16,
    pub row_idx: u32,
}

impl VectorRef {
    fn to_bytes(&self) -> [u8; 6] {
        let mut bytes = [0u8; 6];
        bytes[0..2].copy_from_slice(&self.file_idx.to_le_bytes());
        bytes[2..6].copy_from_slice(&self.row_idx.to_le_bytes());
        bytes
    }

    fn from_bytes(bytes: &[u8]) -> Self {
        let file_idx = u16::from_le_bytes([bytes[0], bytes[1]]);
        let row_idx = u32::from_le_bytes([bytes[2], bytes[3], bytes[4], bytes[5]]);
        Self { file_idx, row_idx }
    }
}

#[derive(Debug)]
pub struct GlobalIndex {
    dim: EmbeddingDim,
    n_clusters: usize,
    centroids: Vec<f32>,
    inverted_lists: Vec<Vec<VectorRef>>,
    file_paths: Vec<PathBuf>,
    embedding_column: String,
}

const GLOBAL_INDEX_MAGIC: &[u8] = b"PQ_GLOBAL1";

impl GlobalIndex {
    pub fn dim(&self) -> usize {
        self.dim.as_usize()
    }

    pub fn n_clusters(&self) -> usize {
        self.n_clusters
    }

    pub fn file_paths(&self) -> &[PathBuf] {
        &self.file_paths
    }

    pub fn find_closest_centroids(&self, query: &[f32], nprobe: usize) -> Vec<usize> {
        let nprobe = nprobe.min(self.n_clusters);
        let dim = self.dim.as_usize();

        let mut centroid_distances: Vec<(usize, f32)> = (0..self.n_clusters)
            .map(|i| {
                let centroid_start = i * dim;
                let centroid = &self.centroids[centroid_start..centroid_start + dim];
                let dist = squared_l2_distance(query, centroid);
                (i, dist)
            })
            .collect();

        centroid_distances.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal));
        centroid_distances
            .into_iter()
            .take(nprobe)
            .map(|(idx, _)| idx)
            .collect()
    }

    pub fn candidate_refs(&self, query: &[f32], nprobe: usize) -> Vec<VectorRef> {
        let closest_clusters = self.find_closest_centroids(query, nprobe);
        closest_clusters
            .iter()
            .flat_map(|&c| self.inverted_lists[c].iter().copied())
            .collect()
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), Box<dyn std::error::Error>> {
        let mut file = File::create(path)?;
        let bytes = self.to_bytes();
        file.write_all(&bytes)?;
        Ok(())
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self, Box<dyn std::error::Error>> {
        let mut file = File::open(path)?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)?;
        Self::from_bytes(&bytes)
    }

    fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::new();

        bytes.extend_from_slice(GLOBAL_INDEX_MAGIC);

        bytes.extend_from_slice(&self.dim.as_u32().to_le_bytes());

        bytes.extend_from_slice(&(self.n_clusters as u32).to_le_bytes());

        for &val in &self.centroids {
            bytes.extend_from_slice(&val.to_le_bytes());
        }

        for list in &self.inverted_lists {
            bytes.extend_from_slice(&(list.len() as u32).to_le_bytes());
            for vref in list {
                bytes.extend_from_slice(&vref.to_bytes());
            }
        }

        bytes.extend_from_slice(&(self.file_paths.len() as u32).to_le_bytes());

        for path in &self.file_paths {
            let path_str = path.to_string_lossy();
            let path_bytes = path_str.as_bytes();
            bytes.extend_from_slice(&(path_bytes.len() as u32).to_le_bytes());
            bytes.extend_from_slice(path_bytes);
        }

        let col_bytes = self.embedding_column.as_bytes();
        bytes.extend_from_slice(&(col_bytes.len() as u32).to_le_bytes());
        bytes.extend_from_slice(col_bytes);

        bytes
    }

    fn from_bytes(bytes: &[u8]) -> Result<Self, Box<dyn std::error::Error>> {
        let mut offset = 0;

        if bytes.len() < GLOBAL_INDEX_MAGIC.len() {
            return Err("Global index buffer too small".into());
        }
        if &bytes[..GLOBAL_INDEX_MAGIC.len()] != GLOBAL_INDEX_MAGIC {
            return Err("Invalid global index magic".into());
        }
        offset += GLOBAL_INDEX_MAGIC.len();

        let dim = u32::from_le_bytes(bytes[offset..offset + 4].try_into()?);
        offset += 4;
        let dim = EmbeddingDim::new(dim as usize)?;

        let n_clusters = u32::from_le_bytes(bytes[offset..offset + 4].try_into()?) as usize;
        offset += 4;

        let centroids_len = n_clusters * dim.as_usize();
        let mut centroids = Vec::with_capacity(centroids_len);
        for _ in 0..centroids_len {
            let val = f32::from_le_bytes(bytes[offset..offset + 4].try_into()?);
            centroids.push(val);
            offset += 4;
        }

        let mut inverted_lists = Vec::with_capacity(n_clusters);
        for _ in 0..n_clusters {
            let list_len = u32::from_le_bytes(bytes[offset..offset + 4].try_into()?) as usize;
            offset += 4;

            let mut list = Vec::with_capacity(list_len);
            for _ in 0..list_len {
                let vref = VectorRef::from_bytes(&bytes[offset..offset + 6]);
                list.push(vref);
                offset += 6;
            }
            inverted_lists.push(list);
        }

        let n_files = u32::from_le_bytes(bytes[offset..offset + 4].try_into()?) as usize;
        offset += 4;

        let mut file_paths = Vec::with_capacity(n_files);
        for _ in 0..n_files {
            let path_len = u32::from_le_bytes(bytes[offset..offset + 4].try_into()?) as usize;
            offset += 4;
            let path_str = std::str::from_utf8(&bytes[offset..offset + path_len])?;
            file_paths.push(PathBuf::from(path_str));
            offset += path_len;
        }

        let col_len = u32::from_le_bytes(bytes[offset..offset + 4].try_into()?) as usize;
        offset += 4;
        let embedding_column = std::str::from_utf8(&bytes[offset..offset + col_len])?.to_string();

        Ok(Self {
            dim,
            n_clusters,
            centroids,
            inverted_lists,
            file_paths,
            embedding_column,
        })
    }
}

#[derive(Debug)]
pub struct GlobalIndexBuilder {
    paths: Vec<PathBuf>,
    embedding_column: String,
    n_clusters: Option<usize>,
    max_iters: usize,
    seed: u64,
}

impl GlobalIndexBuilder {
    pub fn new(
        paths: impl IntoIterator<Item = impl AsRef<Path>>,
        embedding_column: impl AsRef<str>,
    ) -> Self {
        Self {
            paths: paths.into_iter().map(|p| p.as_ref().to_path_buf()).collect(),
            embedding_column: embedding_column.as_ref().to_string(),
            n_clusters: None,
            max_iters: 20,
            seed: 42,
        }
    }

    pub fn n_clusters(mut self, n_clusters: usize) -> Self {
        self.n_clusters = Some(n_clusters);
        self
    }

    pub fn max_iters(mut self, max_iters: usize) -> Self {
        self.max_iters = max_iters;
        self
    }

    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    pub fn build(self) -> Result<GlobalIndex, Box<dyn std::error::Error>> {
        if self.paths.is_empty() {
            return Err("No files provided".into());
        }
        if self.paths.len() > u16::MAX as usize {
            return Err("Too many files (max 65535)".into());
        }

        let embedding_column = EmbeddingColumn::try_from(self.embedding_column.clone())?;

        let mut all_embeddings: Vec<f32> = Vec::new();
        let mut file_row_counts: Vec<usize> = Vec::new();
        let mut dim: Option<EmbeddingDim> = None;

        for path in &self.paths {
            let (embeddings, file_dim) = read_embeddings_from_parquet(path, &embedding_column)?;

            if let Some(existing_dim) = dim {
                if existing_dim != file_dim {
                    return Err(format!(
                        "Dimension mismatch: expected {}, got {} in {}",
                        existing_dim.as_usize(),
                        file_dim.as_usize(),
                        path.display()
                    ).into());
                }
            } else {
                dim = Some(file_dim);
            }

            let row_count = embeddings.len() / file_dim.as_usize();
            file_row_counts.push(row_count);
            all_embeddings.extend(embeddings);
        }

        let dim = dim.ok_or("No embeddings found")?;
        let total_vectors = all_embeddings.len() / dim.as_usize();

        let n_clusters = self.n_clusters.unwrap_or_else(|| {
            (total_vectors as f64).sqrt().ceil() as usize
        }).min(total_vectors);

        let embeddings = Embeddings::new(all_embeddings.clone(), dim)?;
        let total_vectors = embeddings.row_count();

        let mut sample_size = (total_vectors / 20).max(1);
        sample_size = sample_size.min(100_000);
        sample_size = sample_size.max(n_clusters).min(total_vectors);

        let centroids = if sample_size < total_vectors {
            let sample = sample_embeddings(&embeddings, sample_size, self.seed)?;
            build_kmeans_centroids(&sample, n_clusters, self.max_iters, self.seed)?
        } else {
            build_kmeans_centroids(&embeddings, n_clusters, self.max_iters, self.seed)?
        };

        let mut inverted_lists: Vec<Vec<VectorRef>> = vec![Vec::new(); n_clusters];
        let dim_usize = dim.as_usize();

        let mut global_row = 0usize;
        for (file_idx, &row_count) in file_row_counts.iter().enumerate() {
            for local_row in 0..row_count {
                let vec_start = global_row * dim_usize;
                let vec = &all_embeddings[vec_start..vec_start + dim_usize];

                let cluster_idx = nearest_centroid(vec, &centroids, dim_usize);
                inverted_lists[cluster_idx].push(VectorRef {
                    file_idx: file_idx as u16,
                    row_idx: local_row as u32,
                });

                global_row += 1;
            }
        }

        Ok(GlobalIndex {
            dim,
            n_clusters,
            centroids,
            inverted_lists,
            file_paths: self.paths,
            embedding_column: self.embedding_column,
        })
    }
}

#[derive(Debug, Clone)]
pub struct GlobalSearchResult {
    pub vector_ref: VectorRef,
    pub file_path: PathBuf,
    pub distance: f32,
}

#[derive(Debug, Clone)]
struct HeapItem {
    vector_ref: VectorRef,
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
pub struct GlobalSearchStats {
    pub candidates: usize,
    pub pruned_by_partial: usize,
    pub full_computations: usize,
}

impl GlobalIndex {
    pub async fn search(
        &self,
        query: &[f32],
        k: usize,
        nprobe: usize,
    ) -> Result<Vec<GlobalSearchResult>, Box<dyn std::error::Error>> {
        self.search_with_stats(query, k, nprobe).await.map(|(results, _)| results)
    }

    pub async fn search_with_stats(
        &self,
        query: &[f32],
        k: usize,
        nprobe: usize,
    ) -> Result<(Vec<GlobalSearchResult>, GlobalSearchStats), Box<dyn std::error::Error>> {
        let mut stats = GlobalSearchStats::default();

        if query.len() != self.dim.as_usize() {
            return Err(format!(
                "Query dimension mismatch: expected {}, got {}",
                self.dim.as_usize(),
                query.len()
            ).into());
        }

        let k = NonZeroUsize::new(k).ok_or("k must be > 0")?;
        let nprobe = NonZeroUsize::new(nprobe).ok_or("nprobe must be > 0")?;

        let candidates = self.candidate_refs(query, nprobe.get());
        stats.candidates = candidates.len();

        if candidates.is_empty() {
            return Ok((Vec::new(), stats));
        }

        let mut by_file: Vec<Vec<(usize, VectorRef)>> = vec![Vec::new(); self.file_paths.len()];
        for (idx, vref) in candidates.iter().enumerate() {
            by_file[vref.file_idx as usize].push((idx, *vref));
        }

        let dim = self.dim.as_usize();
        let partial_dim = dim / 4;
        let partial_ratio = partial_dim as f32 / dim as f32;

        let mut heap: BinaryHeap<HeapItem> = BinaryHeap::with_capacity(k.get() + 1);
        let embedding_column = EmbeddingColumn::try_from(self.embedding_column.clone())?;

        for (file_idx, file_candidates) in by_file.iter().enumerate() {
            if file_candidates.is_empty() {
                continue;
            }

            let path = &self.file_paths[file_idx];
            let row_ids: Vec<u32> = file_candidates.iter().map(|(_, vref)| vref.row_idx).collect();

            let embeddings = read_embeddings_for_rows(path, &embedding_column, &row_ids).await?;

            for (i, (_, vref)) in file_candidates.iter().enumerate() {
                let vec_start = i * dim;
                let vec = &embeddings[vec_start..vec_start + dim];

                const PRUNING_SLACK: f32 = 1.5;

                if heap.len() >= k.get() {
                    let partial_dist_sq = squared_l2_distance(&query[..partial_dim], &vec[..partial_dim]);
                    let threshold_sq = if let Some(top) = heap.peek() {
                        top.distance * top.distance * partial_ratio * PRUNING_SLACK
                    } else {
                        f32::INFINITY
                    };

                    if partial_dist_sq > threshold_sq {
                        stats.pruned_by_partial += 1;
                        continue;
                    }
                }

                stats.full_computations += 1;
                let dist = squared_l2_distance(query, vec).sqrt();

                let item = HeapItem { vector_ref: *vref, distance: dist };

                if heap.len() < k.get() {
                    heap.push(item);
                } else if let Some(top) = heap.peek() {
                    if item.distance < top.distance {
                        heap.pop();
                        heap.push(item);
                    }
                }
            }
        }

        let mut results: Vec<GlobalSearchResult> = heap
            .into_iter()
            .map(|item| GlobalSearchResult {
                vector_ref: item.vector_ref,
                file_path: self.file_paths[item.vector_ref.file_idx as usize].clone(),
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
}

fn read_embeddings_from_parquet(
    path: &Path,
    embedding_column: &EmbeddingColumn,
) -> Result<(Vec<f32>, EmbeddingDim), Box<dyn std::error::Error>> {
    let file = File::open(path)?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
    let reader = builder.build()?;

    let mut all_embeddings = Vec::new();
    let mut dim: Option<EmbeddingDim> = None;

    for batch in reader {
        let batch = batch?;

        let embedding_col = batch
            .column_by_name(embedding_column.as_str())
            .ok_or_else(|| format!("Column '{}' not found", embedding_column.as_str()))?;

        let list_array = embedding_col
            .as_any()
            .downcast_ref::<ListArray>()
            .ok_or("Embedding column is not a list array")?;

        let values = list_array.values();

        if let Some(array) = values.as_any().downcast_ref::<Float32Array>() {
            for i in 0..array.len() {
                all_embeddings.push(array.value(i));
            }
        } else if let Some(array) = values.as_any().downcast_ref::<Float64Array>() {
            for i in 0..array.len() {
                all_embeddings.push(array.value(i) as f32);
            }
        } else {
            return Err("Embedding values are not float32/float64".into());
        }

        for row in 0..list_array.len() {
            let row_len = list_array.value_length(row) as usize;
            let row_dim = EmbeddingDim::new(row_len)?;
            if let Some(existing) = dim {
                if existing != row_dim {
                    return Err("Inconsistent embedding dimensions".into());
                }
            } else {
                dim = Some(row_dim);
            }
        }
    }

    let dim = dim.ok_or("No embeddings found")?;
    Ok((all_embeddings, dim))
}

async fn read_embeddings_for_rows(
    path: &Path,
    embedding_column: &EmbeddingColumn,
    rows: &[u32],
) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    use parquet::arrow::ProjectionMask;
    use parquet::arrow::arrow_reader::{ArrowReaderOptions, RowSelection, RowSelector};
    use futures::StreamExt;

    if rows.is_empty() {
        return Ok(Vec::new());
    }

    let mut sorted_rows: Vec<u32> = rows.to_vec();
    sorted_rows.sort_unstable();

    let file = tokio::fs::File::open(path).await?;

    let options = ArrowReaderOptions::new().with_page_index(true);
    let builder = parquet::arrow::async_reader::ParquetRecordBatchStreamBuilder::new_with_options(
        file, options,
    ).await?;

    let schema = builder.schema();
    let embedding_col_idx = schema
        .fields()
        .iter()
        .position(|f| f.name() == embedding_column.as_str())
        .ok_or_else(|| format!("Column '{}' not found", embedding_column.as_str()))?;
    let projection = ProjectionMask::roots(builder.parquet_schema(), [embedding_col_idx]);

    let total_rows = builder.metadata().file_metadata().num_rows() as usize;
    let mut selectors = Vec::new();
    let mut current_pos = 0;

    for &row in &sorted_rows {
        let row = row as usize;
        if row > current_pos {
            selectors.push(RowSelector::skip(row - current_pos));
        }
        selectors.push(RowSelector::select(1));
        current_pos = row + 1;
    }
    if current_pos < total_rows {
        selectors.push(RowSelector::skip(total_rows - current_pos));
    }

    let selection = RowSelection::from(selectors);

    let mut stream = builder
        .with_projection(projection)
        .with_row_selection(selection)
        .build()?;

    let mut sorted_embeddings = Vec::new();
    while let Some(batch) = stream.next().await {
        let batch = batch?;
        let embedding_col = batch.column(0);
        let list_array = embedding_col.as_any().downcast_ref::<ListArray>().unwrap();
        let values = list_array.values();
        let float_array = values.as_any().downcast_ref::<Float32Array>().unwrap();

        for i in 0..float_array.len() {
            sorted_embeddings.push(float_array.value(i));
        }
    }

    let dim = sorted_embeddings.len() / sorted_rows.len();
    let row_to_sorted_idx: std::collections::HashMap<u32, usize> = sorted_rows
        .iter()
        .enumerate()
        .map(|(i, &r)| (r, i))
        .collect();

    let mut result = Vec::with_capacity(rows.len() * dim);
    for &row in rows {
        let sorted_idx = row_to_sorted_idx[&row];
        let start = sorted_idx * dim;
        result.extend_from_slice(&sorted_embeddings[start..start + dim]);
    }

    Ok(result)
}

fn build_kmeans_centroids(
    embeddings: &Embeddings,
    n_clusters: usize,
    max_iters: usize,
    seed: u64,
) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    use rand::Rng;
    use rand::SeedableRng;

    let dim = embeddings.dim().as_usize();
    let n = embeddings.row_count();
    let data = embeddings.data();
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);

    let mut centroids = vec![0.0f32; n_clusters * dim];

    let first_idx = rng.gen_range(0..n);
    centroids[..dim].copy_from_slice(&data[first_idx * dim..(first_idx + 1) * dim]);

    let mut min_distances = vec![f32::INFINITY; n];

    for i in 1..n_clusters {
        for (row_idx, dist_slot) in min_distances.iter_mut().enumerate() {
            let vec = &data[row_idx * dim..(row_idx + 1) * dim];
            for j in 0..i {
                let centroid = &centroids[j * dim..(j + 1) * dim];
                let dist = squared_l2_distance(vec, centroid);
                if dist < *dist_slot {
                    *dist_slot = dist;
                }
            }
        }

        let total: f32 = min_distances.iter().sum();
        if total > 0.0 {
            let threshold = rng.gen_range(0.0..1.0) * total;
            let mut cumsum = 0.0;
            for (row_idx, &d) in min_distances.iter().enumerate() {
                cumsum += d;
                if cumsum >= threshold {
                    centroids[i * dim..(i + 1) * dim]
                        .copy_from_slice(&data[row_idx * dim..(row_idx + 1) * dim]);
                    break;
                }
            }
        } else {
            let choice = rng.gen_range(0..n);
            centroids[i * dim..(i + 1) * dim]
                .copy_from_slice(&data[choice * dim..(choice + 1) * dim]);
        }
    }

    let mut assignments = vec![0usize; n];
    let mut cluster_sizes = vec![0usize; n_clusters];

    for _ in 0..max_iters {
        let mut changed = 0;
        cluster_sizes.fill(0);

        for row_idx in 0..n {
            let vec = &data[row_idx * dim..(row_idx + 1) * dim];
            let mut best_cluster = 0;
            let mut best_dist = f32::INFINITY;

            for j in 0..n_clusters {
                let centroid = &centroids[j * dim..(j + 1) * dim];
                let dist = squared_l2_distance(vec, centroid);
                if dist < best_dist {
                    best_dist = dist;
                    best_cluster = j;
                }
            }

            if assignments[row_idx] != best_cluster {
                changed += 1;
            }
            assignments[row_idx] = best_cluster;
            cluster_sizes[best_cluster] += 1;
        }

        if changed == 0 {
            break;
        }

        centroids.fill(0.0);
        for (row_idx, &cluster) in assignments.iter().enumerate() {
            let vec = &data[row_idx * dim..(row_idx + 1) * dim];
            for (d, &val) in vec.iter().enumerate() {
                centroids[cluster * dim + d] += val;
            }
        }

        for j in 0..n_clusters {
            if cluster_sizes[j] > 0 {
                let size = cluster_sizes[j] as f32;
                for d in 0..dim {
                    centroids[j * dim + d] /= size;
                }
            }
        }
    }

    Ok(centroids)
}

fn nearest_centroid(vec: &[f32], centroids: &[f32], dim: usize) -> usize {
    let mut best_cluster = 0usize;
    let mut best_dist = f32::INFINITY;
    let n_clusters = centroids.len() / dim;

    for i in 0..n_clusters {
        let start = i * dim;
        let dist = squared_l2_distance(vec, &centroids[start..start + dim]);
        if dist < best_dist {
            best_dist = dist;
            best_cluster = i;
        }
    }
    best_cluster
}

fn sample_embeddings(
    embeddings: &Embeddings,
    sample_size: usize,
    seed: u64,
) -> Result<Embeddings, Box<dyn std::error::Error>> {
    use rand::seq::SliceRandom;
    use rand::SeedableRng;

    let n = embeddings.row_count();
    let dim = embeddings.dim().as_usize();
    let data = embeddings.data();

    if sample_size >= n {
        return Ok(embeddings.clone());
    }

    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let mut indices: Vec<usize> = (0..n).collect();
    indices.shuffle(&mut rng);
    indices.truncate(sample_size);

    let mut sampled_data = Vec::with_capacity(sample_size * dim);
    for &idx in &indices {
        let start = idx * dim;
        sampled_data.extend_from_slice(&data[start..start + dim]);
    }

    Embeddings::new(sampled_data, embeddings.dim())
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::types::Float32Type;
    use arrow::array::{Int32Array, ListArray};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use parquet::arrow::ArrowWriter;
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

    #[test]
    fn test_global_index_build() {
        let temp_dir = TempDir::new().unwrap();

        let file1 = temp_dir.path().join("file1.parquet");
        let file2 = temp_dir.path().join("file2.parquet");

        create_test_parquet(
            &file1,
            vec![vec![0.0, 0.0], vec![0.1, 0.1], vec![0.2, 0.2]],
            0,
        ).unwrap();

        create_test_parquet(
            &file2,
            vec![vec![1.0, 1.0], vec![1.1, 1.1], vec![5.0, 5.0]],
            100,
        ).unwrap();

        let index = GlobalIndexBuilder::new([&file1, &file2], "embedding")
            .n_clusters(2)
            .build()
            .unwrap();

        assert_eq!(index.dim(), 2);
        assert_eq!(index.n_clusters(), 2);
        assert_eq!(index.file_paths().len(), 2);
    }

    #[test]
    fn test_global_index_serialization() {
        let temp_dir = TempDir::new().unwrap();

        let file1 = temp_dir.path().join("file1.parquet");
        create_test_parquet(&file1, vec![vec![0.0, 0.0], vec![1.0, 1.0]], 0).unwrap();

        let index = GlobalIndexBuilder::new([&file1], "embedding")
            .n_clusters(2)
            .build()
            .unwrap();

        let index_path = temp_dir.path().join("index.bin");
        index.save(&index_path).unwrap();

        let loaded = GlobalIndex::load(&index_path).unwrap();
        assert_eq!(loaded.dim(), index.dim());
        assert_eq!(loaded.n_clusters(), index.n_clusters());
    }

    #[tokio::test]
    async fn test_global_index_search() {
        let temp_dir = TempDir::new().unwrap();

        let file1 = temp_dir.path().join("file1.parquet");
        let file2 = temp_dir.path().join("file2.parquet");

        create_test_parquet(
            &file1,
            vec![vec![0.0, 0.0], vec![0.1, 0.1]],
            0,
        ).unwrap();

        create_test_parquet(
            &file2,
            vec![vec![1.0, 1.0], vec![5.0, 5.0]],
            100,
        ).unwrap();

        let index = GlobalIndexBuilder::new([&file1, &file2], "embedding")
            .n_clusters(2)
            .build()
            .unwrap();

        let query = vec![0.0, 0.0];
        let results = index.search(&query, 2, 2).await.unwrap();

        assert_eq!(results.len(), 2);
        assert_eq!(results[0].vector_ref.file_idx, 0);
        assert_eq!(results[0].vector_ref.row_idx, 0);
        assert!(results[0].distance < 0.01);
    }
}
