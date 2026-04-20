#!/usr/bin/env python3
"""
Generate publication-quality graphs from benchmark results.

Usage:
    python scripts/generate_graphs.py
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

# Style configuration for publication-quality figures
plt.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 16,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 11,
    'figure.figsize': (8, 6),
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.grid': True,
    'grid.alpha': 0.3,
    'lines.linewidth': 2,
    'lines.markersize': 8,
})

COLORS = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#3B1F2B']
MARKERS = ['o', 's', '^', 'D', 'v']


def load_scalability_results(data_dir: Path):
    """Load scalability benchmark results."""
    results_path = data_dir / "scalability" / "scalability_results.json"
    if not results_path.exists():
        return None
    with open(results_path) as f:
        return json.load(f)


def plot_latency_vs_selectivity(results, output_dir: Path):
    """
    Graph 1: Latency vs Selectivity for different file counts
    X-axis: Selectivity (% of timeline)
    Y-axis: Average latency (ms)
    Lines: Different file counts
    """
    fig, ax = plt.subplots()

    # Group results by num_files
    by_files = {}
    for r in results['results']:
        nf = r['num_files']
        if nf not in by_files:
            by_files[nf] = []
        by_files[nf].append(r)

    for i, (num_files, data) in enumerate(sorted(by_files.items())):
        data = sorted(data, key=lambda x: x['selectivity'])
        x = [d['selectivity'] * 100 for d in data]
        y = [d['avg_latency_ms'] for d in data]
        ax.plot(x, y, marker=MARKERS[i % len(MARKERS)], color=COLORS[i % len(COLORS)],
                label=f'{num_files} files')

    ax.set_xlabel('Time Window (% of timeline)')
    ax.set_ylabel('Average Latency (ms)')
    ax.set_title('Query Latency vs Time Window Size')
    ax.legend(title='Partition Count')
    ax.set_xlim(0, 105)
    ax.set_ylim(bottom=0)

    plt.savefig(output_dir / 'latency_vs_selectivity.png')
    plt.savefig(output_dir / 'latency_vs_selectivity.pdf')
    plt.close()
    print(f"  Saved latency_vs_selectivity.png/pdf")


def plot_speedup_vs_selectivity(results, output_dir: Path):
    """
    Graph 2: Speedup vs Selectivity for different file counts
    Shows how much faster queries are when targeting recent data
    """
    fig, ax = plt.subplots()

    by_files = {}
    for r in results['results']:
        nf = r['num_files']
        if nf not in by_files:
            by_files[nf] = []
        by_files[nf].append(r)

    for i, (num_files, data) in enumerate(sorted(by_files.items())):
        data = sorted(data, key=lambda x: x['selectivity'])
        x = [d['selectivity'] * 100 for d in data]
        y = [d['speedup_vs_baseline'] for d in data]
        ax.plot(x, y, marker=MARKERS[i % len(MARKERS)], color=COLORS[i % len(COLORS)],
                label=f'{num_files} files')

    ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5, label='Baseline')
    ax.set_xlabel('Time Window (% of timeline)')
    ax.set_ylabel('Speedup vs Full Search')
    ax.set_title('Speedup from Temporal File Pruning')
    ax.legend(title='Partition Count')
    ax.set_xlim(0, 105)
    ax.set_ylim(bottom=0)

    plt.savefig(output_dir / 'speedup_vs_selectivity.png')
    plt.savefig(output_dir / 'speedup_vs_selectivity.pdf')
    plt.close()
    print(f"  Saved speedup_vs_selectivity.png/pdf")


def plot_files_pruned_heatmap(results, output_dir: Path):
    """
    Graph 3: Heatmap of files pruned percentage
    X-axis: Selectivity
    Y-axis: Number of files
    Color: % files pruned
    """
    by_files = {}
    for r in results['results']:
        nf = r['num_files']
        if nf not in by_files:
            by_files[nf] = []
        by_files[nf].append(r)

    file_counts = sorted(by_files.keys())
    selectivities = sorted(set(r['selectivity'] for r in results['results']))

    # Create matrix
    matrix = np.zeros((len(file_counts), len(selectivities)))
    for i, nf in enumerate(file_counts):
        data = {d['selectivity']: d for d in by_files[nf]}
        for j, sel in enumerate(selectivities):
            if sel in data:
                matrix[i, j] = data[sel]['files_pruned_pct']

    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(matrix, cmap='RdYlGn', aspect='auto', vmin=0, vmax=100)

    ax.set_xticks(range(len(selectivities)))
    ax.set_xticklabels([f'{s*100:.0f}%' for s in selectivities])
    ax.set_yticks(range(len(file_counts)))
    ax.set_yticklabels(file_counts)

    ax.set_xlabel('Time Window (% of timeline)')
    ax.set_ylabel('Number of Files')
    ax.set_title('Percentage of Files Pruned')

    # Add text annotations
    for i in range(len(file_counts)):
        for j in range(len(selectivities)):
            val = matrix[i, j]
            color = 'white' if val > 50 else 'black'
            ax.text(j, i, f'{val:.0f}%', ha='center', va='center', color=color, fontsize=10)

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Files Pruned (%)')

    plt.savefig(output_dir / 'files_pruned_heatmap.png')
    plt.savefig(output_dir / 'files_pruned_heatmap.pdf')
    plt.close()
    print(f"  Saved files_pruned_heatmap.png/pdf")


def plot_latency_breakdown(results, output_dir: Path):
    """
    Graph 4: Latency comparison bar chart
    Comparing baseline vs pruned for each file count at 10% selectivity
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    by_files = {}
    for r in results['results']:
        nf = r['num_files']
        if nf not in by_files:
            by_files[nf] = {}
        by_files[nf][r['selectivity']] = r

    file_counts = sorted(by_files.keys())
    x = np.arange(len(file_counts))
    width = 0.35

    baseline_latencies = []
    pruned_latencies = []

    for nf in file_counts:
        baseline_latencies.append(by_files[nf].get(1.0, {}).get('avg_latency_ms', 0))
        pruned_latencies.append(by_files[nf].get(0.1, {}).get('avg_latency_ms', 0))

    bars1 = ax.bar(x - width/2, baseline_latencies, width, label='Full Search (100%)',
                   color=COLORS[0], alpha=0.8)
    bars2 = ax.bar(x + width/2, pruned_latencies, width, label='Pruned (last 10%)',
                   color=COLORS[1], alpha=0.8)

    # Add speedup labels
    for i, (b, p) in enumerate(zip(baseline_latencies, pruned_latencies)):
        if p > 0:
            speedup = b / p
            ax.annotate(f'{speedup:.1f}x', xy=(x[i] + width/2, p),
                       xytext=(0, 5), textcoords='offset points',
                       ha='center', fontsize=10, fontweight='bold')

    ax.set_xlabel('Number of Files')
    ax.set_ylabel('Average Latency (ms)')
    ax.set_title('Latency: Full Search vs Temporal Pruning (10% window)')
    ax.set_xticks(x)
    ax.set_xticklabels(file_counts)
    ax.legend()
    ax.set_ylim(bottom=0)

    plt.savefig(output_dir / 'latency_comparison.png')
    plt.savefig(output_dir / 'latency_comparison.pdf')
    plt.close()
    print(f"  Saved latency_comparison.png/pdf")


def plot_scalability_trend(results, output_dir: Path):
    """
    Graph 5: How latency scales with file count at different selectivities
    """
    fig, ax = plt.subplots()

    by_selectivity = {}
    for r in results['results']:
        sel = r['selectivity']
        if sel not in by_selectivity:
            by_selectivity[sel] = []
        by_selectivity[sel].append(r)

    # Plot select selectivities
    target_sels = [0.01, 0.1, 0.5, 1.0]

    for i, sel in enumerate(target_sels):
        if sel not in by_selectivity:
            continue
        data = sorted(by_selectivity[sel], key=lambda x: x['num_files'])
        x = [d['num_files'] for d in data]
        y = [d['avg_latency_ms'] for d in data]
        label = f'{sel*100:.0f}%' if sel < 1 else '100% (baseline)'
        ax.plot(x, y, marker=MARKERS[i % len(MARKERS)], color=COLORS[i % len(COLORS)],
                label=label)

    ax.set_xlabel('Number of Files')
    ax.set_ylabel('Average Latency (ms)')
    ax.set_title('Latency Scaling with Partition Count')
    ax.legend(title='Time Window')
    ax.set_ylim(bottom=0)

    plt.savefig(output_dir / 'scalability_trend.png')
    plt.savefig(output_dir / 'scalability_trend.pdf')
    plt.close()
    print(f"  Saved scalability_trend.png/pdf")


def main():
    data_dir = Path("data")
    output_dir = Path("data/graphs")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=== Generating Graphs ===")
    print()

    # Load scalability results
    results = load_scalability_results(data_dir)

    if results is None:
        print("No scalability results found. Run benchmarks first.")
        print("  cargo bench --bench scalability")
        return 1

    print(f"Loaded {len(results['results'])} data points")
    print()

    # Generate all graphs
    print("Generating graphs...")
    plot_latency_vs_selectivity(results, output_dir)
    plot_speedup_vs_selectivity(results, output_dir)
    plot_files_pruned_heatmap(results, output_dir)
    plot_latency_breakdown(results, output_dir)
    plot_scalability_trend(results, output_dir)

    print()
    print(f"All graphs saved to {output_dir}")
    return 0


if __name__ == "__main__":
    exit(main())
