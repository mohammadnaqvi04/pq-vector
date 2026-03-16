#!/usr/bin/env python3
"""
Download SIFT1M dataset and convert to Parquet files.

This script downloads the SIFT1M dataset from the original TEXMEX source
(not TensorFlow Datasets to avoid extra dependencies) and converts it to
Parquet format, optionally splitting into multiple files for multi-file
search experiments.

Usage:
    python scripts/download_sift1m.py --output data/sift1m --num-files 10
"""

import argparse
import os
import struct
import urllib.request
import tarfile
import tempfile
from pathlib import Path

import numpy as np

# Optional: use pyarrow if available, otherwise provide instructions
try:
    import pyarrow as pa
    import pyarrow.parquet as pq
    HAS_PYARROW = True
except ImportError:
    HAS_PYARROW = False


SIFT1M_URL = "ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz"
SIFT1M_URL_HTTP = "http://corpus-texmex.irisa.fr/sift.tar.gz"


def read_fvecs(filepath: str) -> np.ndarray:
    """Read .fvecs file format (float vectors)."""
    with open(filepath, 'rb') as f:
        data = f.read()

    offset = 0
    vectors = []
    while offset < len(data):
        # Read dimension (4 bytes, int32)
        dim = struct.unpack('i', data[offset:offset+4])[0]
        offset += 4
        # Read vector (dim * 4 bytes, float32)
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
        # Read dimension (4 bytes, int32)
        dim = struct.unpack('i', data[offset:offset+4])[0]
        offset += 4
        # Read vector (dim * 4 bytes, int32)
        vec = struct.unpack(f'{dim}i', data[offset:offset + dim*4])
        vectors.append(vec)
        offset += dim * 4

    return np.array(vectors, dtype=np.int32)


def download_sift1m(output_dir: Path) -> Path:
    """Download and extract SIFT1M dataset."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Check if already extracted
    sift_dir = output_dir / "sift"
    if sift_dir.exists() and (sift_dir / "sift_base.fvecs").exists():
        print(f"SIFT1M already extracted at {sift_dir}")
        return sift_dir

    tar_path = output_dir / "sift.tar.gz"

    if not tar_path.exists():
        print(f"Downloading SIFT1M from {SIFT1M_URL_HTTP}...")
        print("(This is ~160MB, may take a few minutes)")

        try:
            urllib.request.urlretrieve(SIFT1M_URL_HTTP, tar_path)
        except Exception as e:
            print(f"HTTP download failed: {e}")
            print(f"Trying FTP: {SIFT1M_URL}")
            urllib.request.urlretrieve(SIFT1M_URL, tar_path)

        print("Download complete.")

    print("Extracting...")
    with tarfile.open(tar_path, 'r:gz') as tar:
        tar.extractall(output_dir)

    print(f"Extracted to {sift_dir}")
    return sift_dir


def vectors_to_parquet(
    vectors: np.ndarray,
    output_path: Path,
    start_id: int = 0
) -> None:
    """Convert numpy vectors to a Parquet file with id and embedding columns."""
    n_vectors = len(vectors)

    # Create Arrow arrays
    ids = pa.array(range(start_id, start_id + n_vectors), type=pa.int64())

    # Convert embeddings to list of float32 arrays
    embeddings = pa.list_(pa.float32())
    embedding_data = [vec.tolist() for vec in vectors]
    embeddings_array = pa.array(embedding_data, type=embeddings)

    # Create table
    table = pa.table({
        'id': ids,
        'embedding': embeddings_array
    })

    # Write to parquet
    pq.write_table(table, output_path)
    print(f"  Written {n_vectors} vectors to {output_path}")


from typing import List

def split_and_convert(
    vectors: np.ndarray,
    output_dir: Path,
    num_files: int,
    prefix: str = "sift1m"
) -> List[Path]:
    """Split vectors into multiple Parquet files."""
    output_dir.mkdir(parents=True, exist_ok=True)

    n_vectors = len(vectors)
    chunk_size = n_vectors // num_files

    paths = []
    for i in range(num_files):
        start_idx = i * chunk_size
        # Last chunk gets any remainder
        end_idx = (i + 1) * chunk_size if i < num_files - 1 else n_vectors

        chunk = vectors[start_idx:end_idx]
        output_path = output_dir / f"{prefix}_{i:03d}.parquet"

        vectors_to_parquet(chunk, output_path, start_id=start_idx)
        paths.append(output_path)

    return paths


def save_queries_and_ground_truth(
    queries: np.ndarray,
    ground_truth: np.ndarray,
    output_dir: Path
) -> None:
    """Save query vectors and ground truth to separate files."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save queries as parquet
    query_path = output_dir / "queries.parquet"
    vectors_to_parquet(queries, query_path)

    # Save ground truth as numpy (easier to work with for evaluation)
    gt_path = output_dir / "ground_truth.npy"
    np.save(gt_path, ground_truth)
    print(f"  Saved ground truth to {gt_path}")


def main():
    parser = argparse.ArgumentParser(description="Download and convert SIFT1M to Parquet")
    parser.add_argument(
        "--output", "-o",
        type=Path,
        default=Path("data/sift1m"),
        help="Output directory for Parquet files"
    )
    parser.add_argument(
        "--num-files", "-n",
        type=int,
        default=1,
        help="Number of Parquet files to split the database into (default: 1)"
    )
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="Only download, don't convert to Parquet"
    )
    args = parser.parse_args()

    if not HAS_PYARROW:
        print("ERROR: pyarrow is required for Parquet conversion.")
        print("Install with: pip install pyarrow")
        return 1

    # Download
    print("=== Downloading SIFT1M ===")
    sift_dir = download_sift1m(args.output)

    if args.download_only:
        print("Download complete. Skipping conversion.")
        return 0

    # Read the data
    print("\n=== Reading SIFT1M vectors ===")
    base_vectors = read_fvecs(sift_dir / "sift_base.fvecs")
    query_vectors = read_fvecs(sift_dir / "sift_query.fvecs")
    ground_truth = read_ivecs(sift_dir / "sift_groundtruth.ivecs")

    print(f"  Base vectors: {base_vectors.shape}")
    print(f"  Query vectors: {query_vectors.shape}")
    print(f"  Ground truth: {ground_truth.shape}")

    # Convert to Parquet
    print(f"\n=== Converting to {args.num_files} Parquet file(s) ===")
    parquet_dir = args.output / "parquet"

    if args.num_files == 1:
        output_path = parquet_dir / "sift1m.parquet"
        parquet_dir.mkdir(parents=True, exist_ok=True)
        vectors_to_parquet(base_vectors, output_path)
    else:
        split_and_convert(base_vectors, parquet_dir, args.num_files)

    # Save queries and ground truth
    print("\n=== Saving queries and ground truth ===")
    save_queries_and_ground_truth(query_vectors, ground_truth, parquet_dir)

    print("\n=== Done ===")
    print(f"Parquet files written to: {parquet_dir}")
    print(f"Use --num-files to change the number of partitions")

    return 0


if __name__ == "__main__":
    exit(main())
