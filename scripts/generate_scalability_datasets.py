#!/usr/bin/env python3
"""
Generate datasets for scalability experiments.
Creates SIFT1M partitioned into different numbers of files: 10, 20, 50, 100

Usage:
    python scripts/generate_scalability_datasets.py
"""

import argparse
import struct
from pathlib import Path
from typing import List
import json

import numpy as np

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
    HAS_PYARROW = True
except ImportError:
    HAS_PYARROW = False

NUM_QUERIES = 100
FILE_COUNTS = [10, 20, 50, 100]


def read_fvecs(filepath: str) -> np.ndarray:
    """Read .fvecs file format."""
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


def generate_timestamps(n_vectors: int, seed: int = 42) -> np.ndarray:
    """Generate uniformly distributed timestamps in [0, 1]."""
    rng = np.random.default_rng(seed)
    return rng.uniform(0.0, 1.0, size=n_vectors).astype(np.float64)


def partition_by_time(
    vectors: np.ndarray,
    timestamps: np.ndarray,
    num_files: int
) -> List:
    """Partition vectors by timestamp ranges."""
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
    """Save a partition to Parquet with timestamp metadata."""
    n = len(vectors)

    ids = pa.array(original_indices.tolist(), type=pa.int64())
    ts = pa.array(timestamps.tolist(), type=pa.float64())
    embedding_data = [vec.tolist() for vec in vectors]
    embeddings_array = pa.array(embedding_data, type=pa.list_(pa.float32()))

    table = pa.table({
        'id': ids,
        'timestamp': ts,
        'embedding': embeddings_array
    })

    metadata = {
        b'min_timestamp': str(min_ts).encode(),
        b'max_timestamp': str(max_ts).encode(),
        b'num_vectors': str(n).encode()
    }
    table = table.replace_schema_metadata(metadata)

    pq.write_table(table, output_path)


def main():
    parser = argparse.ArgumentParser(description="Generate scalability datasets")
    parser.add_argument(
        "--input", "-i",
        type=Path,
        default=Path("data/sift1m/sift"),
        help="Input directory with SIFT .fvecs files"
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        default=Path("data/scalability"),
        help="Output directory"
    )
    args = parser.parse_args()

    if not HAS_PYARROW:
        print("ERROR: pyarrow required. Install with: pip install pyarrow")
        return 1

    # Read SIFT data
    print("=== Reading SIFT vectors ===")
    base_path = args.input / "sift_base.fvecs"
    query_path = args.input / "sift_query.fvecs"

    if not base_path.exists():
        print(f"ERROR: {base_path} not found")
        return 1

    vectors = read_fvecs(base_path)
    queries = read_fvecs(query_path)[:NUM_QUERIES]
    print(f"  Base vectors: {vectors.shape}")
    print(f"  Queries: {queries.shape}")

    # Generate timestamps (same seed for consistency)
    print("\n=== Generating timestamps ===")
    timestamps = generate_timestamps(len(vectors), seed=42)

    # Create datasets for each file count
    for num_files in FILE_COUNTS:
        print(f"\n=== Creating {num_files}-file dataset ===")

        output_dir = args.output / f"files_{num_files:03d}"
        parquet_dir = output_dir / "parquet"
        parquet_dir.mkdir(parents=True, exist_ok=True)

        # Partition and save
        partitions = partition_by_time(vectors, timestamps, num_files)

        file_metadata = []
        for i, (p_vec, p_ts, p_idx, min_ts, max_ts) in enumerate(partitions):
            output_path = parquet_dir / f"part_{i:04d}.parquet"
            save_partition_to_parquet(p_vec, p_ts, p_idx, output_path, min_ts, max_ts)
            file_metadata.append({
                'file_idx': i,
                'min_ts': float(min_ts),
                'max_ts': float(max_ts),
                'count': len(p_vec)
            })
            print(f"  Written {len(p_vec)} vectors to part_{i:04d}.parquet")

        # Save metadata
        with open(output_dir / "file_metadata.json", 'w') as f:
            json.dump(file_metadata, f, indent=2)

        # Save queries
        queries_dir = output_dir / "queries"
        queries_dir.mkdir(parents=True, exist_ok=True)
        np.save(queries_dir / "query_vectors.npy", queries)

    print("\n=== Done ===")
    print(f"Created datasets for file counts: {FILE_COUNTS}")
    print(f"Output directory: {args.output}")

    return 0


if __name__ == "__main__":
    exit(main())
