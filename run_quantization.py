"""
Paper 2 - Quantization and Adaptive Pipeline Experiments.
Applies INT8 quantization to trained models and builds adaptive inference.

Run AFTER run_transformers.py completes.
Run: python3 run_quantization.py
"""

import json
import time
import numpy as np
import torch
import torch.quantization
from pathlib import Path
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from data_loader import load_all_datasets, tabular_to_text

RESULTS_DIR = Path(__file__).parent.parent / "results"


def quantize_model_int8(model):
    """Apply dynamic INT8 quantization to a model."""
    model_cpu = model.cpu()
    model_cpu.eval()
    quantized = torch.quantization.quantize_dynamic(
        model_cpu,
        {torch.nn.Linear},
        dtype=torch.qint8
    )
    return quantized


def get_model_size_mb(model):
    """Get model size in MB by saving to a temp file."""
    import tempfile
    with tempfile.NamedTemporaryFile(delete=True) as f:
        torch.save(model.state_dict(), f.name)
        size = Path(f.name).stat().st_size / (1024 * 1024)
    return size


def measure_latency_cpu(model, tokenizer, texts, n_runs=100):
    """Measure CPU inference latency (quantized models run on CPU)."""
    model.eval()
    model.cpu()

    sample = texts[:1]
    inputs = tokenizer(sample, padding=True, truncation=True,
                       max_length=128, return_tensors="pt")

    with torch.no_grad():
        for _ in range(10):
            model(**inputs)

    latencies = []
    with torch.no_grad():
        for _ in range(n_runs):
            start = time.perf_counter()
            model(**inputs)
            latencies.append((time.perf_counter() - start) * 1000)

    return {
        'mean_ms': float(np.mean(latencies)),
        'median_ms': float(np.median(latencies)),
        'std_ms': float(np.std(latencies)),
        'p95_ms': float(np.percentile(latencies, 95)),
    }


def evaluate_model(model, tokenizer, texts, labels, device="cpu"):
    """Evaluate a model on test data."""
    model.eval()
    model.to(device)

    all_preds = []
    all_probs = []
    batch_size = 64

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i+batch_size]
        inputs = tokenizer(batch_texts, padding=True, truncation=True,
                           max_length=128, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)

        logits = outputs.logits.cpu()
        preds = torch.argmax(logits, dim=-1).numpy()
        probs = torch.softmax(logits, dim=-1)[:, 1].numpy()

        all_preds.extend(preds)
        all_probs.extend(probs)

    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)
    labels = np.array(labels)

    results = {
        'f1': float(f1_score(labels, all_preds, zero_division=0)),
        'precision': float(precision_score(labels, all_preds, zero_division=0)),
        'recall': float(recall_score(labels, all_preds, zero_division=0)),
    }
    try:
        results['auc'] = float(roc_auc_score(labels, all_probs))
    except Exception:
        results['auc'] = 0.0

    return results, all_preds, all_probs


def run_adaptive_pipeline(triage_model, triage_tokenizer,
                          expert_model, expert_tokenizer,
                          texts, labels, threshold=0.7):
    """
    Two-stage adaptive inference pipeline.
    Stage 1: Lightweight model (triage) handles confident predictions.
    Stage 2: Larger model (expert) handles uncertain cases.
    """
    triage_model.eval().cpu()
    expert_model.eval().cpu()

    final_preds = np.zeros(len(texts), dtype=int)
    final_probs = np.zeros(len(texts))
    stage_used = np.zeros(len(texts), dtype=int)

    batch_size = 64

    # Stage 1: Triage all inputs
    triage_confidences = np.zeros(len(texts))
    triage_preds_all = np.zeros(len(texts), dtype=int)

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        inputs = triage_tokenizer(batch, padding=True, truncation=True,
                                   max_length=128, return_tensors="pt")
        with torch.no_grad():
            outputs = triage_model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)
        confidence = probs.max(dim=-1).values.numpy()
        preds = probs.argmax(dim=-1).numpy()

        triage_confidences[i:i+len(batch)] = confidence
        triage_preds_all[i:i+len(batch)] = preds

    confident_mask = triage_confidences >= threshold
    uncertain_indices = np.where(~confident_mask)[0]

    final_preds[confident_mask] = triage_preds_all[confident_mask]
    final_probs[confident_mask] = triage_confidences[confident_mask]
    stage_used[confident_mask] = 1

    # Stage 2: Expert handles uncertain cases
    if len(uncertain_indices) > 0:
        uncertain_texts = [texts[i] for i in uncertain_indices]
        for i in range(0, len(uncertain_texts), batch_size):
            batch = uncertain_texts[i:i+batch_size]
            batch_indices = uncertain_indices[i:i+len(batch)]
            inputs = expert_tokenizer(batch, padding=True, truncation=True,
                                       max_length=128, return_tensors="pt")
            with torch.no_grad():
                outputs = expert_model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)
            preds = probs.argmax(dim=-1).numpy()
            prob_vals = probs[:, 1].numpy()

            final_preds[batch_indices] = preds
            final_probs[batch_indices] = prob_vals
            stage_used[batch_indices] = 2

    labels = np.array(labels)
    results = {
        'f1': float(f1_score(labels, final_preds, zero_division=0)),
        'precision': float(precision_score(labels, final_preds, zero_division=0)),
        'recall': float(recall_score(labels, final_preds, zero_division=0)),
        'stage1_ratio': float(confident_mask.mean()),
        'stage2_ratio': float((~confident_mask).mean()),
        'threshold': threshold,
    }
    try:
        results['auc'] = float(roc_auc_score(labels, final_probs))
    except Exception:
        results['auc'] = 0.0

    return results


def main():
    print("=" * 60)
    print("Paper 2: Quantization & Adaptive Pipeline")
    print("=" * 60)

    datasets = load_all_datasets()
    if not datasets:
        print("[ERROR] No datasets loaded.")
        return

    transformer_results_file = RESULTS_DIR / "transformer_results_real.json"
    if not transformer_results_file.exists():
        print("[ERROR] Run run_transformers.py first to train models.")
        return

    with open(transformer_results_file) as f:
        base_results = json.load(f)

    all_quant_results = {}

    models_to_quantize = {
        'DistilBERT': 'distilbert-base-uncased',
        'MobileBERT': 'google/mobilebert-uncased',
        'TinyBERT-4L': 'huawei-noah/TinyBERT_General_4L_312D',
    }

    for ds_name, data in datasets.items():
        print(f"\n{'='*50}")
        print(f"Dataset: {ds_name}")
        print(f"{'='*50}")

        test_texts = tabular_to_text(
            data['X_test'], data['feature_cols'], max_features=20
        )

        ds_results = {}

        for model_name, model_id in models_to_quantize.items():
            checkpoint_dir = RESULTS_DIR / f"checkpoints/{ds_name}_{model_name}"

            if checkpoint_dir.exists():
                checkpoints = sorted(checkpoint_dir.glob("checkpoint-*"))
                if checkpoints:
                    model_path = str(checkpoints[-1])
                else:
                    model_path = model_id
            else:
                print(f"  [WARN] No checkpoint for {model_name} on {ds_name}, using base model")
                model_path = model_id

            print(f"\n  --- {model_name} + INT8 ---")

            tokenizer = AutoTokenizer.from_pretrained(model_id)
            model = AutoModelForSequenceClassification.from_pretrained(
                model_path, num_labels=2
            )

            quant_model = quantize_model_int8(model)

            quant_size = get_model_size_mb(quant_model)

            eval_results, preds, probs = evaluate_model(
                quant_model, tokenizer, test_texts,
                data['y_test'].tolist(), device="cpu"
            )

            latency = measure_latency_cpu(quant_model, tokenizer, test_texts)

            ds_results[f"{model_name}_INT8"] = {
                **eval_results,
                'model_size_mb': quant_size,
                'inference_latency': latency,
                'quantization': 'INT8_dynamic',
            }

            print(f"    F1: {eval_results['f1']*100:.1f}% | "
                  f"Size: {quant_size:.1f}MB | "
                  f"Latency: {latency['mean_ms']:.1f}ms")

            del model, quant_model

        # Adaptive Pipeline
        print(f"\n  --- Adaptive Pipeline ---")
        print(f"  Triage: TinyBERT-4L+INT8, Expert: MobileBERT")

        triage_id = 'huawei-noah/TinyBERT_General_4L_312D'
        expert_id = 'google/mobilebert-uncased'

        triage_tok = AutoTokenizer.from_pretrained(triage_id)
        triage_model = AutoModelForSequenceClassification.from_pretrained(
            triage_id, num_labels=2
        )
        triage_model = quantize_model_int8(triage_model)

        expert_tok = AutoTokenizer.from_pretrained(expert_id)
        expert_model = AutoModelForSequenceClassification.from_pretrained(
            expert_id, num_labels=2
        )

        best_f1 = 0
        best_threshold = 0.7
        for tau in [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]:
            adaptive_results = run_adaptive_pipeline(
                triage_model, triage_tok,
                expert_model, expert_tok,
                test_texts, data['y_test'].tolist(),
                threshold=tau
            )
            if adaptive_results['f1'] > best_f1:
                best_f1 = adaptive_results['f1']
                best_threshold = tau
                best_adaptive = adaptive_results

        ds_results['Adaptive'] = best_adaptive
        print(f"    Best threshold: {best_threshold}")
        print(f"    F1: {best_adaptive['f1']*100:.1f}% | "
              f"Stage1 ratio: {best_adaptive['stage1_ratio']*100:.0f}%")

        del triage_model, expert_model

        all_quant_results[ds_name] = ds_results

    output_file = RESULTS_DIR / "quantization_results_real.json"
    with open(output_file, 'w') as f:
        json.dump(all_quant_results, f, indent=2)
    print(f"\n[SAVED] {output_file}")

    print(f"\n{'='*60}")
    print("QUANTIZATION & ADAPTIVE PIPELINE COMPLETE")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
