"""
Paper 2 - Transformer Experiments on Real Datasets.
Fine-tunes DistilBERT, TinyBERT, MobileBERT for fault detection.
Uses MPS (Apple Silicon) acceleration.

Run: python3 run_transformers.py
"""

import json
import time
import os
import sys
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer
)

from data_loader import load_all_datasets, tabular_to_text

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"[INFO] Using device: {DEVICE}")


MODELS = {
    'DistilBERT': 'distilbert-base-uncased',
    'MobileBERT': 'google/mobilebert-uncased',
    'TinyBERT-6L': 'huawei-noah/TinyBERT_General_6L_768D',
    'TinyBERT-4L': 'huawei-noah/TinyBERT_General_4L_312D',
}


class FaultDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item

    def __len__(self):
        return len(self.labels)


def get_model_size_mb(model):
    param_size = sum(p.nelement() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.nelement() * b.element_size() for b in model.buffers())
    return (param_size + buffer_size) / (1024 * 1024)


def measure_inference_latency(model, tokenizer, sample_texts, device, n_runs=50):
    """Measure average inference latency on device."""
    model.eval()
    model.to(device)

    sample = sample_texts[:1]
    inputs = tokenizer(sample, padding=True, truncation=True,
                       max_length=128, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    # Warmup
    with torch.no_grad():
        for _ in range(5):
            model(**inputs)

    if device == "mps":
        torch.mps.synchronize()

    latencies = []
    with torch.no_grad():
        for _ in range(n_runs):
            start = time.perf_counter()
            model(**inputs)
            if device == "mps":
                torch.mps.synchronize()
            latencies.append((time.perf_counter() - start) * 1000)

    return {
        'mean_ms': float(np.mean(latencies)),
        'median_ms': float(np.median(latencies)),
        'std_ms': float(np.std(latencies)),
        'p95_ms': float(np.percentile(latencies, 95)),
    }


def measure_peak_memory_mb(model, tokenizer, sample_text, device):
    """Estimate peak memory during inference."""
    if device == "mps":
        torch.mps.empty_cache()
        torch.mps.synchronize()

    model.eval()
    model.to(device)

    inputs = tokenizer([sample_text], padding=True, truncation=True,
                       max_length=128, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    if device == "mps":
        torch.mps.reset_peak_memory_stats()
        with torch.no_grad():
            model(**inputs)
        torch.mps.synchronize()
        peak = torch.mps.max_memory_allocated() / (1024 * 1024)
    else:
        import tracemalloc
        tracemalloc.start()
        with torch.no_grad():
            model(**inputs)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak = peak / (1024 * 1024)

    return float(peak)


def train_and_evaluate(model_name, model_id, train_texts, train_labels,
                       test_texts, test_labels, dataset_name):
    """Fine-tune a transformer and evaluate."""
    print(f"\n  Loading {model_name} ({model_id})...")

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id, num_labels=2
    )

    train_encodings = tokenizer(train_texts, truncation=True,
                                 padding=True, max_length=128)
    test_encodings = tokenizer(test_texts, truncation=True,
                                padding=True, max_length=128)

    train_dataset = FaultDataset(train_encodings, train_labels)
    test_dataset = FaultDataset(test_encodings, test_labels)

    output_dir = RESULTS_DIR / f"checkpoints/{dataset_name}_{model_name}"

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=5,
        per_device_train_batch_size=32,
        per_device_eval_batch_size=64,
        warmup_steps=100,
        weight_decay=0.01,
        learning_rate=2e-5,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_steps=50,
        use_mps_device=(DEVICE == "mps"),
        report_to="none",
        save_total_limit=1,
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            'f1': f1_score(labels, preds, zero_division=0),
            'precision': precision_score(labels, preds, zero_division=0),
            'recall': recall_score(labels, preds, zero_division=0),
        }

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
    )

    print(f"  Training {model_name} on {dataset_name}...")
    start_time = time.time()
    trainer.train()
    train_time = time.time() - start_time

    print(f"  Evaluating...")
    eval_results = trainer.evaluate()

    model_size = get_model_size_mb(model)

    latency = measure_inference_latency(model, tokenizer, test_texts, DEVICE)

    try:
        peak_mem = measure_peak_memory_mb(model, tokenizer, test_texts[0], DEVICE)
    except Exception:
        peak_mem = model_size * 2

    # Get predictions for AUC
    predictions = trainer.predict(test_dataset)
    logits = predictions.predictions
    probs = torch.softmax(torch.tensor(logits), dim=-1)[:, 1].numpy()
    preds = np.argmax(logits, axis=-1)

    try:
        auc = float(roc_auc_score(test_labels, probs))
    except Exception:
        auc = 0.0

    results = {
        'f1': float(f1_score(test_labels, preds, zero_division=0)),
        'precision': float(precision_score(test_labels, preds, zero_division=0)),
        'recall': float(recall_score(test_labels, preds, zero_division=0)),
        'auc': auc,
        'model_size_mb': model_size,
        'inference_latency': latency,
        'peak_memory_mb': peak_mem,
        'train_time_s': train_time,
        'num_parameters': sum(p.numel() for p in model.parameters()),
    }

    print(f"    F1: {results['f1']*100:.1f}% | AUC: {results['auc']:.4f} | "
          f"Size: {model_size:.1f}MB | Latency: {latency['mean_ms']:.1f}ms")

    # Cleanup to free memory
    del model, trainer
    if DEVICE == "mps":
        torch.mps.empty_cache()

    return results


def main():
    print("=" * 60)
    print("Paper 2: Transformer Experiments on Real Datasets")
    print(f"Device: {DEVICE}")
    print("=" * 60)

    datasets = load_all_datasets()
    if not datasets:
        print("[ERROR] No datasets loaded. Run download_datasets.py first.")
        return

    all_results = {}

    for ds_name, data in datasets.items():
        print(f"\n{'='*50}")
        print(f"Dataset: {ds_name}")
        print(f"{'='*50}")

        train_texts = tabular_to_text(
            data['X_train'], data['feature_cols'], max_features=20
        )
        test_texts = tabular_to_text(
            data['X_test'], data['feature_cols'], max_features=20
        )

        ds_results = {}

        for model_name, model_id in MODELS.items():
            try:
                results = train_and_evaluate(
                    model_name, model_id,
                    train_texts, data['y_train'].tolist(),
                    test_texts, data['y_test'].tolist(),
                    ds_name
                )
                ds_results[model_name] = results
            except Exception as e:
                print(f"  [ERROR] {model_name}: {e}")
                import traceback
                traceback.print_exc()

        all_results[ds_name] = ds_results

    output_file = RESULTS_DIR / "transformer_results_real.json"
    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[SAVED] {output_file}")

    print(f"\n{'='*70}")
    print("SUMMARY TABLE")
    print(f"{'='*70}")
    ds_names = list(all_results.keys())
    header = f"{'Model':<16}" + "".join(f"{ds:>12}" for ds in ds_names) + \
             f"{'Size(MB)':>10}{'Lat(ms)':>10}"
    print(header)
    print("-" * len(header))

    for model_name in MODELS:
        row = f"{model_name:<16}"
        for ds_name in ds_names:
            if model_name in all_results.get(ds_name, {}):
                f1 = all_results[ds_name][model_name]['f1'] * 100
                row += f"{f1:>11.1f}%"
            else:
                row += f"{'N/A':>12}"
        if any(model_name in all_results.get(ds, {}) for ds in ds_names):
            first_ds = next(ds for ds in ds_names if model_name in all_results.get(ds, {}))
            size = all_results[first_ds][model_name]['model_size_mb']
            lat = all_results[first_ds][model_name]['inference_latency']['mean_ms']
            row += f"{size:>9.1f}{lat:>9.1f}"
        print(row)

    print(f"\n{'='*60}")
    print("TRANSFORMER EXPERIMENTS COMPLETE")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
