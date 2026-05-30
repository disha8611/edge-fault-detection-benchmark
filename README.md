# Lightweight Transformer Models for On-Device Fault Detection

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)

A benchmark study comparing lightweight transformer architectures against traditional ML methods for fault detection on resource-constrained edge devices.

## Key Findings

- **TinyBERT-4L** (55 MB, 18 ms) matches XGBoost accuracy (87.8% vs 87.9% F1) on C-MAPSS but at 100x the size
- **INT8 quantization** reduces TinyBERT-4L to 41 MB while maintaining 86.9% F1
- **Adaptive inference pipeline** achieves 87.6% F1 at 19.5 ms avg latency by routing 97.9% through a lightweight triage model
- **XGBoost** (0.5 MB, 0.002 ms) remains the most efficient choice for clean tabular sensor data
- **MobileBERT** fails completely on tabular-to-text fault detection (0% F1 across all datasets)
- **Class imbalance** remains unsolved — all methods fail on SECOM (6.6% defect rate)

## Datasets

All datasets are publicly available:
- **NASA C-MAPSS**: Turbofan engine degradation (20,631 samples, 24 features, 15% failure)
- **SECOM**: Semiconductor manufacturing (1,567 samples, 562 features, 6.6% failure)
- **UCI AI4I 2020**: Predictive maintenance (10,000 samples, 8 features, 3.4% failure)

## Results

| Model | C-MAPSS F1 | SECOM F1 | UCI-PM F1 | Size (MB) | CPU Lat. (ms) |
|-------|-----------|----------|-----------|-----------|---------------|
| XGBoost | **87.9** | 0.0 | **83.3** | 0.5 | 0.002 |
| RF-200 | 87.3 | 0.0 | 58.0 | 17.3 | 0.016 |
| DistilBERT | 87.6 | 0.0 | 48.7 | 255 | 138 |
| TinyBERT-6L | **87.9** | 0.0 | 35.2 | 255 | 133 |
| TinyBERT-4L | 87.8 | 0.0 | 0.0 | 55 | 18 |
| TinyBERT-4L + INT8 | 86.9 | 0.0 | 15.4 | 41 | 17 |
| DistilBERT + INT8 | 85.8 | 0.0 | 50.7 | 132 | 107 |
| Adaptive Pipeline | 87.6 | 12.7 | 50.0 | 55* | 19.5* |

*Effective size/latency; 97.9% handled by triage on C-MAPSS.

## Quick Start

```bash
git clone https://github.com/disha8611/edge-fault-detection-benchmark.git
cd edge-fault-detection-benchmark

pip install -r requirements.txt

# Download datasets
python download_datasets.py

# Run traditional ML experiments
cd src
python run_traditional.py

# Run transformer experiments
python run_transformers.py

# Run quantization + adaptive pipeline
python run_quantization.py

# Generate figures
python generate_figures.py
```

## Project Structure

```
edge-fault-detection-benchmark/
├── src/
│   ├── data_loader.py          # Dataset loading and preprocessing
│   ├── run_traditional.py      # RF, XGBoost, SVM, LR experiments
│   ├── run_transformers.py     # DistilBERT, TinyBERT, MobileBERT fine-tuning
│   ├── run_quantization.py     # INT8 quantization + adaptive pipeline
│   └── generate_figures.py     # Publication-quality figures
├── paper/
│   └── main.tex                # LaTeX paper source
├── figures/
│   ├── pareto_real.png         # Model size vs F1 Pareto frontier
│   ├── f1_heatmap_real.png     # F1 heatmap across all models/datasets
│   └── latency_f1_real.png     # Latency vs F1 bubble chart
├── download_datasets.py        # Dataset download script
├── requirements.txt            # Python dependencies
└── README.md
```

## Requirements

- Python 3.9+
- PyTorch 2.0+
- Transformers 4.35+
- scikit-learn, XGBoost, NumPy, Pandas, Matplotlib

## Adaptive Inference Pipeline

Our two-stage approach:
1. **Stage 1 (Triage):** Quantized TinyBERT-4L (INT8) handles predictions where confidence ≥ threshold τ
2. **Stage 2 (Expert):** Full-precision DistilBERT handles uncertain predictions only

On C-MAPSS with τ=0.7:
- 97.9% of samples handled by lightweight triage (17 ms)
- Only 2.1% escalated to expert (138 ms)
- Average latency: 19.5 ms (7x faster than standalone DistilBERT)

## Citation

```bibtex
@article{patel2026lightweight,
  title={Lightweight Transformer Models for On-Device Fault Detection: A Benchmark Study on Resource-Constrained Deployment},
  author={Patel, Disha},
  journal={arXiv preprint},
  year={2026}
}
```

## Author

**Disha Patel** — Software Engineer & ML Researcher
- [arXiv (Paper 1)](https://arxiv.org/abs/2604.12218)
- [HackerNoon](https://hackernoon.com/u/dishapatel)
- [LinkedIn](https://linkedin.com/in/diisha-patel)
- [GitHub](https://github.com/disha8611)

## License

MIT License
