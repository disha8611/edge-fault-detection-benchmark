"""
Paper 2 - Generate publication-quality figures from real experiment results.
Run AFTER all experiments complete.
Run: python3 generate_figures.py
"""

import json
import numpy as np
from pathlib import Path

RESULTS_DIR = Path(__file__).parent.parent / "results"
FIGURES_DIR = Path(__file__).parent.parent / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def load_all_results():
    """Load all result files and merge."""
    results = {}

    trad_file = RESULTS_DIR / "traditional_results_real.json"
    if trad_file.exists():
        with open(trad_file) as f:
            results['traditional'] = json.load(f)

    trans_file = RESULTS_DIR / "transformer_results_real.json"
    if trans_file.exists():
        with open(trans_file) as f:
            results['transformer'] = json.load(f)

    quant_file = RESULTS_DIR / "quantization_results_real.json"
    if quant_file.exists():
        with open(quant_file) as f:
            results['quantization'] = json.load(f)

    return results


def generate_pareto_frontier(results):
    """Figure 1: Model Size vs F1-Score Pareto frontier."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 1, figsize=(8, 6))

    markers = {'traditional': 's', 'transformer': 'o', 'quantization': '^'}
    colors_map = {
        'RF-200': '#2196F3', 'XGBoost': '#4CAF50', 'LR': '#9E9E9E',
        'SVM': '#FF9800', 'RF-50': '#64B5F6', 'RF-100': '#42A5F5',
        'DistilBERT': '#E91E63', 'MobileBERT': '#9C27B0',
        'TinyBERT-6L': '#F44336', 'TinyBERT-4L': '#FF5722',
        'DistilBERT_INT8': '#880E4F', 'MobileBERT_INT8': '#6A1B9A',
        'TinyBERT-4L_INT8': '#BF360C', 'Adaptive': '#FFD600',
    }

    ds_name = 'C-MAPSS'

    for category, marker in markers.items():
        if category not in results:
            continue
        if ds_name not in results[category]:
            continue

        for model_name, metrics in results[category][ds_name].items():
            f1 = metrics.get('f1', 0) * 100
            size = metrics.get('model_size_mb', 0)

            if size <= 0 or f1 <= 0:
                continue

            color = colors_map.get(model_name, '#666666')
            ax.scatter(size, f1, s=120, marker=marker, c=color,
                      edgecolors='black', linewidth=0.5, zorder=5)
            ax.annotate(model_name, (size, f1),
                       textcoords="offset points", xytext=(8, 4),
                       fontsize=7, ha='left')

    ax.set_xlabel('Model Size (MB)', fontsize=12)
    ax.set_ylabel('F1-Score (%)', fontsize=12)
    ax.set_title(f'Compression-Accuracy Pareto Frontier ({ds_name})', fontsize=13)
    ax.set_xscale('log')
    ax.grid(True, alpha=0.3)

    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='s', color='w', markerfacecolor='#2196F3',
               markersize=10, label='Traditional ML'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#E91E63',
               markersize=10, label='Transformer'),
        Line2D([0], [0], marker='^', color='w', markerfacecolor='#6A1B9A',
               markersize=10, label='Quantized/Adaptive'),
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=10)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'pareto_frontier.pdf', dpi=300, bbox_inches='tight')
    plt.savefig(FIGURES_DIR / 'pareto_frontier.png', dpi=300, bbox_inches='tight')
    print("[OK] Pareto frontier saved")
    plt.close()


def generate_f1_heatmap(results):
    """Figure 2: F1-Score heatmap across models and datasets."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    datasets_order = ['C-MAPSS', 'SECOM', 'UCI-PM']

    all_models = []
    f1_matrix = []

    for category in ['traditional', 'transformer', 'quantization']:
        if category not in results:
            continue
        first_ds = next(iter(results[category]))
        for model_name in results[category][first_ds]:
            all_models.append(model_name)
            row = []
            for ds in datasets_order:
                if ds in results[category] and model_name in results[category][ds]:
                    row.append(results[category][ds][model_name]['f1'] * 100)
                else:
                    row.append(0)
            f1_matrix.append(row)

    if not all_models:
        print("[SKIP] No data for heatmap")
        return

    f1_matrix = np.array(f1_matrix)

    fig, ax = plt.subplots(figsize=(8, max(4, len(all_models) * 0.4)))
    im = ax.imshow(f1_matrix, cmap='RdYlGn', aspect='auto', vmin=60, vmax=100)

    ax.set_xticks(range(len(datasets_order)))
    ax.set_xticklabels(datasets_order, fontsize=11)
    ax.set_yticks(range(len(all_models)))
    ax.set_yticklabels(all_models, fontsize=9)

    for i in range(len(all_models)):
        for j in range(len(datasets_order)):
            val = f1_matrix[i, j]
            if val > 0:
                color = 'white' if val < 75 else 'black'
                ax.text(j, i, f'{val:.1f}', ha='center', va='center',
                       fontsize=8, color=color, fontweight='bold')

    plt.colorbar(im, label='F1-Score (%)')
    ax.set_title('F1-Score Across Models and Datasets', fontsize=13)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'f1_heatmap.pdf', dpi=300, bbox_inches='tight')
    plt.savefig(FIGURES_DIR / 'f1_heatmap.png', dpi=300, bbox_inches='tight')
    print("[OK] F1 heatmap saved")
    plt.close()


def generate_latency_comparison(results):
    """Figure 3: Latency comparison bar chart."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    ds_name = 'C-MAPSS'
    models = []
    latencies = []

    for category in ['traditional', 'transformer', 'quantization']:
        if category not in results or ds_name not in results[category]:
            continue
        for model_name, metrics in results[category][ds_name].items():
            if 'inference_latency' in metrics:
                lat = metrics['inference_latency']
                if isinstance(lat, dict):
                    latencies.append(lat['mean_ms'])
                else:
                    latencies.append(lat)
            elif 'inference_ms_per_sample' in metrics:
                latencies.append(metrics['inference_ms_per_sample'])
            elif 'total_inference_ms' in metrics:
                latencies.append(metrics['total_inference_ms'])
            else:
                continue
            models.append(model_name)

    if not models:
        print("[SKIP] No latency data")
        return

    sorted_pairs = sorted(zip(latencies, models), reverse=True)
    latencies, models = zip(*sorted_pairs)

    fig, ax = plt.subplots(figsize=(10, max(4, len(models) * 0.35)))

    colors = []
    for m in models:
        if 'INT' in m or 'Adaptive' in m:
            colors.append('#9C27B0')
        elif any(t in m for t in ['BERT', 'Tiny', 'Mobile', 'Distil']):
            colors.append('#E91E63')
        else:
            colors.append('#2196F3')

    bars = ax.barh(range(len(models)), latencies, color=colors, edgecolor='black', linewidth=0.5)

    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models, fontsize=9)
    ax.set_xlabel('Inference Latency (ms)', fontsize=12)
    ax.set_title(f'Inference Latency Comparison ({ds_name})', fontsize=13)

    for bar, lat in zip(bars, latencies):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
               f'{lat:.1f}ms', va='center', fontsize=8)

    ax.grid(True, axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'latency_comparison.pdf', dpi=300, bbox_inches='tight')
    plt.savefig(FIGURES_DIR / 'latency_comparison.png', dpi=300, bbox_inches='tight')
    print("[OK] Latency comparison saved")
    plt.close()


def generate_size_reduction_chart(results):
    """Figure 4: Model size reduction waterfall."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    ds_name = 'C-MAPSS'
    stages = []

    if 'transformer' in results and ds_name in results['transformer']:
        t = results['transformer'][ds_name]
        if 'MobileBERT' in t:
            stages.append(('MobileBERT\n(FP32)', t['MobileBERT']['model_size_mb']))
        if 'TinyBERT-4L' in t:
            stages.append(('TinyBERT-4L\n(FP32)', t['TinyBERT-4L']['model_size_mb']))

    if 'quantization' in results and ds_name in results['quantization']:
        q = results['quantization'][ds_name]
        if 'MobileBERT_INT8' in q:
            stages.append(('MobileBERT\n+INT8', q['MobileBERT_INT8']['model_size_mb']))
        if 'TinyBERT-4L_INT8' in q:
            stages.append(('TinyBERT-4L\n+INT8', q['TinyBERT-4L_INT8']['model_size_mb']))

    if not stages:
        print("[SKIP] No size data for waterfall")
        return

    names, sizes = zip(*stages)

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ['#E91E63', '#FF5722', '#9C27B0', '#BF360C']
    bars = ax.bar(range(len(names)), sizes, color=colors[:len(names)],
                  edgecolor='black', linewidth=0.5)

    for bar, size in zip(bars, sizes):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
               f'{size:.1f}MB', ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=10)
    ax.set_ylabel('Model Size (MB)', fontsize=12)
    ax.set_title('Model Size Reduction Through Compression', fontsize=13)
    ax.grid(True, axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'size_reduction.pdf', dpi=300, bbox_inches='tight')
    plt.savefig(FIGURES_DIR / 'size_reduction.png', dpi=300, bbox_inches='tight')
    print("[OK] Size reduction chart saved")
    plt.close()


def main():
    print("=" * 60)
    print("Generating Paper 2 Figures")
    print("=" * 60)

    results = load_all_results()
    print(f"Loaded result categories: {list(results.keys())}")

    for cat, data in results.items():
        print(f"  {cat}: {list(data.keys())}")

    generate_pareto_frontier(results)
    generate_f1_heatmap(results)
    generate_latency_comparison(results)
    generate_size_reduction_chart(results)

    print(f"\n{'='*60}")
    print(f"All figures saved to {FIGURES_DIR}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
