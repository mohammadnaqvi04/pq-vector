#!/usr/bin/env python3
"""
Generate SIFT dataset with timestamps for temporal vector search benchmarks.

This script takes SIFT1M vectors and:
1. Assigns timestamps (0.0 to 1.0) to each vector
2. Partitions data by time ranges (each file = contiguous time window)
3. Generates queries with varying temporal selectivity
4. Computes ground truth for each selectivity level

Usage:
    python scripts/generate_temporal_sift.py --output data/sift_temporal --num-files 10
"""

import argparse
import struct
from pathlib import Path
from typing import List, Tuple

import numpy as np

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
    HAS_PYARROW = True
except ImportError:
    HAS_PYARROW = False

# Selectivity levels: 2^-16 to 2^0 (17 levels)
# 2^-16 ≈ 0.0015% of data, 2^0 = 100% of data
FILTER_POWERS = list(range(-16, 1))
TOP_K = 10
NUM_QUERIES = 100  # Use 100 queries for benchmarking


def read_fvecs(filepath: str) -> np.ndarray:
    """Read .fvecs file format (float vectors)."""
    with open(filepath, 'rb') as f:
        data = f.read()

    offset = 0
    vectors = []
    while offset < len(data):
        dim = struct.unpack('i', data[offset:offset+4])[0]
        offset += 4
        vec = struct.unpack(f'{dim}f', data[offset:offset + dim*4])
        vectors.append(vec)
        offset += dim * 4

    return np.array(vectors, dtype=np.float32)


def read_ivecs(filepath: str) -> np.ndarray:
    """Read .ivecs file format (integer vectors)."""
    with open(filepath, 'rb') as f:
        data = f.read()

    offset = 0
    vectors = []
    while offset < len(data):
        dim = struct.unpack('i', data[offset:offset+4])[0]
        offset += 4
        vec = struct.unpack(f'{dim}i', data[offset:offset + dim*4])
        vectors.append(vec)
        offset += dim * 4

    return np.array(vectors, dtype=np.int32)


def generate_timestamps(n_vectors: int, seed: int = 42) -> np.ndarray:
    """Generate uniformly distributed timestamps in [0, 1]."""
    rng = np.random.default_rng(seed)
    return rng.uniform(0.0, 1.0, size=n_vectors).astype(np.float64)


def generate_query_ranges(
    timestamps: np.ndarray,
    num_queries: int,
    selectivity: float,
    seed: int = 123
) -> np.ndarray:
    """
    Generate query time ranges for a given selectivity.

    Args:
        timestamps: All timestamps in the dataset
        num_queries: Number of queries to generate
        selectivity: Fraction of data to include (e.g., 0.1 = 10%)
        seed: Random seed

    Returns:
        Array of shape (num_queries, 2) with [min_ts, max_ts] for each query
    """
    rng = np.random.default_rng(seed)
    sorted_ts = np.sort(timestamps)
    n = len(sorted_ts)

    if selectivity >= 1.0:
        # Full range - include everything
        return np.array([[sorted_ts[0] - 0.01, sorted_ts[-1] + 0.01]] * num_queries)

    # Number of points to include
    num_in_range = int(n * selectivity)
    num_in_range = max(num_in_range, TOP_K)  # At least TOP_K points

    ranges = []
    for _ in range(num_queries):
        # Pick a random starting index
        max_start = n - num_in_range
        start_idx = rng.integers(0, max_start + 1)
        end_idx = start_idx + num_in_range

        # Get the timestamp bounds with small jitter to avoid boundary issues
        min_ts = sorted_ts[start_idx]
        max_ts = sorted_ts[min(end_idx, n - 1)]

        # Add tiny jitter
        if start_idx > 0:
            jitter_low = rng.uniform() * (min_ts - sorted_ts[start_idx - 1]) * 0.5
            min_ts -= jitter_low
        if end_idx < n - 1:
            jitter_high = rng.uniform() * (sorted_ts[end_idx + 1] - max_ts) * 0.5
            max_ts += jitter_high

        ranges.append([min_ts, max_ts])

    return np.array(ranges)


def compute_temporal_ground_truth(
    vectors: np.ndarray,
    queries: np.ndarray,
    timestamps: np.ndarray,
    query_ranges: np.ndarray,
    top_k: int = TOP_K
) -> np.ndarray:
    """
    Compute ground truth for temporal queries.

    Returns indices of top-k nearest neighbors within each query's time range.
    """
    num_queries = len(queries)
    ground_truth = np.empty((num_queries, top_k), dtype=np.int32)

    for i, (query, time_range) in enumerate(zip(queries, query_ranges)):
        # Find vectors within time range
        mask = (timestamps >= time_range[0]) & (timestamps <= time_range[1])
        valid_indices = np.where(mask)[0]

        if len(valid_indices) < top_k:
            print(f"Warning: Query {i} has only {len(valid_indices)} valid vectors (need {top_k})")
            # Pad with -1
            ground_truth[i, :len(valid_indices)] = valid_indices
            ground_truth[i, len(valid_indices):] = -1
            continue

        # Compute distances to valid vectors
        valid_vectors = vectors[valid_indices]
        distances = np.linalg.norm(valid_vectors - query, axis=1)

        # Get top-k
        top_k_local = np.argsort(distances)[:top_k]
        ground_truth[i] = valid_indices[top_k_local]

    return ground_truth


def partition_by_time(
    vectors: np.ndarray,
    timestamps: np.ndarray,
    num_files: int
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]]:
    """
    Partition vectors by timestamp ranges.

    Returns list of (vectors, timestamps, original_indices, min_ts, max_ts) tuples.
    Each partition contains vectors from a contiguous time range.
    """
    # Sort by timestamp
    sort_order = np.argsort(timestamps)
    sorted_vectors = vectors[sort_order]
    sorted_timestamps = timestamps[sort_order]

    n = len(vectors)
    chunk_size = n // num_files

    partitions = []
    for i in range(num_files):
        start_idx = i * chunk_size
        end_idx = (i + 1) * chunk_size if i < num_files - 1 else n

        chunk_vectors = sorted_vectors[start_idx:end_idx]
        chunk_timestamps = sorted_timestamps[start_idx:end_idx]
        chunk_original_indices = sort_order[start_idx:end_idx]

        min_ts = chunk_timestamps.min()
        max_ts = chunk_timestamps.max()

        partitions.append((
            chunk_vectors,
            chunk_timestamps,
            chunk_original_indices,
            min_ts,
            max_ts
        ))

    return partitions


def save_partition_to_parquet(
    vectors: np.ndarray,
    timestamps: np.ndarray,
    original_indices: np.ndarray,
    output_path: Path,
    min_ts: float,
    max_ts: float
) -> None:
    """Save a partition to Parquet with timestamp column and time range metadata."""
    n = len(vectors)

    # Create Arrow arrays
    ids = pa.array(original_indices.tolist(), type=pa.int64())
    ts = pa.array(timestamps.tolist(), type=pa.float64())

    # Embeddings as list of float32
    embedding_data = [vec.tolist() for vec in vectors]
    embeddings_array = pa.array(embedding_data, type=pa.list_(pa.float32()))

    # Create table with metadata
    table = pa.table({
        'id': ids,
        'timestamp': ts,
        'embedding': embeddings_array
    })

    # Add file-level metadata for time range (enables pruning!)
    metadata = {
        b'min_timestamp': str(min_ts).encode(),
        b'max_timestamp': str(max_ts).encode(),
        b'num_vectors': str(n).encode()
    }
    table = table.replace_schema_metadata(metadata)

    pq.write_table(table, output_path)
    print(f"  Written {n} vectors to {output_path} (ts: {min_ts:.4f} - {max_ts:.4f})")


def main():
    parser = argparse.ArgumentParser(description="Generate temporal SIFT benchmark")
    parser.add_argument(
        "--input", "-i",
        type=Path,
        default=Path("data/sift1m/sift"),
        help="Input directory with SIFT .fvecs files"
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        default=Path("data/sift_temporal"),
        help="Output directory"
    )
    parser.add_argument(
        "--num-files", "-n",
        type=int,
        default=10,
        help="Number of time-partitioned files"
    )
    parser.add_argument(
        "--num-queries", "-q",
        type=int,
        default=NUM_QUERIES,
        help="Number of queries to generate"
    )
    args = parser.parse_args()

    if not HAS_PYARROW:
        print("ERROR: pyarrow is required. Install with: pip install pyarrow")
        return 1

    # Read SIFT data
    print("=== Reading SIFT vectors ===")
    base_path = args.input / "sift_base.fvecs"
    query_path = args.input / "sift_query.fvecs"

    if not base_path.exists():
        print(f"ERROR: {base_path} not found")
        print("Run: python scripts/download_sift1m.py first")
        return 1

    vectors = read_fvecs(base_path)
    queries = read_fvecs(query_path)

    print(f"  Base vectors: {vectors.shape}")
    print(f"  Query vectors: {queries.shape}")

    # Use subset of queries
    queries = queries[:args.num_queries]
    print(f"  Using {len(queries)} queries")

    # Generate timestamps
    print("\n=== Generating timestamps ===")
    timestamps = generate_timestamps(len(vectors), seed=42)
    print(f"  Timestamps range: [{timestamps.min():.4f}, {timestamps.max():.4f}]")

    # Create output directories
    parquet_dir = args.output / "parquet"
    parquet_dir.mkdir(parents=True, exist_ok=True)

    # Partition by time and save
    print(f"\n=== Partitioning into {args.num_files} time-ordered files ===")
    partitions = partition_by_time(vectors, timestamps, args.num_files)

    file_metadata = []  # Track min/max timestamps per file
    for i, (p_vectors, p_timestamps, p_indices, min_ts, max_ts) in enumerate(partitions):
        output_path = parquet_dir / f"sift_temporal_{i:03d}.parquet"
        save_partition_to_parquet(p_vectors, p_timestamps, p_indices, output_path, min_ts, max_ts)
        file_metadata.append({
            'file_idx': i,
            'min_ts': min_ts,
            'max_ts': max_ts,
            'count': len(p_vectors)
        })

    # Save file metadata for easy loading
    import json
    with open(args.output / "file_metadata.json", 'w') as f:
        json.dump(file_metadata, f, indent=2)
    print(f"\n  Saved file metadata to {args.output / 'file_metadata.json'}")

    # Generate queries for different selectivity levels
    print("\n=== Generating temporal queries ===")
    queries_dir = args.output / "queries"
    queries_dir.mkdir(parents=True, exist_ok=True)

    # Save query vectors
    np.save(queries_dir / "query_vectors.npy", queries)

    # Save timestamps (needed for ground truth computation reference)
    np.save(args.output / "timestamps.npy", timestamps)

    for power in FILTER_POWERS:
        selectivity = 2 ** power
        print(f"\n  Selectivity 2^{power} = {selectivity:.6f} ({selectivity * 100:.4f}%)")

        # Generate query ranges
        query_ranges = generate_query_ranges(
            timestamps,
            args.num_queries,
            selectivity,
            seed=123 + power  # Different seed per selectivity
        )
        np.save(queries_dir / f"ranges_2pow{power}.npy", query_ranges)

        # Compute ground truth
        ground_truth = compute_temporal_ground_truth(
            vectors, queries, timestamps, query_ranges, TOP_K
        )
        np.save(queries_dir / f"ground_truth_2pow{power}.npy", ground_truth)

        # Report stats
        avg_range_size = np.mean(query_ranges[:, 1] - query_ranges[:, 0])
        print(f"    Avg time range width: {avg_range_size:.6f}")

    print("\n=== Done ===")
    print(f"Output written to: {args.output}")
    print(f"\nFiles generated:")
    print(f"  - {args.num_files} time-partitioned parquet files")
    print(f"  - {len(FILTER_POWERS)} selectivity levels (2^-16 to 2^0)")
    print(f"  - Ground truth for {args.num_queries} queries at each level")

    return 0


if __name__ == "__main__":
    exit(main())
