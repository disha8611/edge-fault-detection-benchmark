"""
Paper 2 - Traditional ML Experiments on Real Datasets.
Run: python3 run_traditional.py
"""

import json
import time
import pickle
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from data_loader import load_all_datasets

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def run_experiment(name, clf, X_train, y_train, X_test, y_test):
    start = time.time()
    clf.fit(X_train, y_train)
    train_time = time.time() - start

    n_runs = 10
    start = time.time()
    for _ in range(n_runs):
        y_pred = clf.predict(X_test)
    pred_time = (time.time() - start) / n_runs
    inference_ms = pred_time / len(X_test) * 1000

    model_bytes = len(pickle.dumps(clf))
    model_size_mb = model_bytes / (1024 * 1024)

    metrics = {
        'precision': float(precision_score(y_test, y_pred, zero_division=0)),
        'recall': float(recall_score(y_test, y_pred, zero_division=0)),
        'f1': float(f1_score(y_test, y_pred, zero_division=0)),
        'inference_ms_per_sample': float(inference_ms),
        'total_inference_ms': float(pred_time * 1000),
        'model_size_mb': float(model_size_mb),
        'train_time_s': float(train_time),
    }

    try:
        y_prob = clf.predict_proba(X_test)[:, 1]
        metrics['auc'] = float(roc_auc_score(y_test, y_prob))
    except Exception:
        try:
            y_scores = clf.decision_function(X_test)
            metrics['auc'] = float(roc_auc_score(y_test, y_scores))
        except Exception:
            metrics['auc'] = 0.0

    return metrics


def main():
    print("=" * 60)
    print("Paper 2: Traditional ML on Real Datasets")
    print("=" * 60)

    datasets = load_all_datasets()
    if not datasets:
        print("[ERROR] No datasets loaded. Run download_datasets.py first.")
        return

    models = {
        'RF-50': lambda: RandomForestClassifier(n_estimators=50, max_depth=15, random_state=42, n_jobs=-1),
        'RF-100': lambda: RandomForestClassifier(n_estimators=100, max_depth=20, random_state=42, n_jobs=-1),
        'RF-200': lambda: RandomForestClassifier(n_estimators=200, max_depth=20, random_state=42, n_jobs=-1),
        'SVM': lambda: SVC(kernel='rbf', probability=True, random_state=42, max_iter=10000),
        'LR': lambda: LogisticRegression(max_iter=2000, random_state=42),
    }

    try:
        import xgboost as xgb
        models['XGBoost'] = lambda: xgb.XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            random_state=42, eval_metric='logloss', verbosity=0
        )
    except ImportError:
        print("[WARN] xgboost not installed, skipping")

    all_results = {}

    for ds_name, data in datasets.items():
        print(f"\n{'='*50}")
        print(f"Dataset: {ds_name}")
        print(f"Train: {data['X_train'].shape}, Test: {data['X_test'].shape}")
        print(f"{'='*50}")

        ds_results = {}
        for model_name, model_fn in models.items():
            print(f"\n  --- {model_name} ---")
            clf = model_fn()
            metrics = run_experiment(
                model_name, clf,
                data['X_train'], data['y_train'],
                data['X_test'], data['y_test']
            )
            ds_results[model_name] = metrics
            print(f"    F1: {metrics['f1']*100:.1f}% | AUC: {metrics['auc']:.4f} | "
                  f"Size: {metrics['model_size_mb']:.2f}MB | "
                  f"Latency: {metrics['inference_ms_per_sample']:.4f}ms/sample")

        all_results[ds_name] = ds_results

    output_file = RESULTS_DIR / "traditional_results_real.json"
    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[SAVED] {output_file}")

    print(f"\n{'='*70}")
    print("SUMMARY TABLE")
    print(f"{'='*70}")
    ds_names = list(all_results.keys())
    header = f"{'Method':<12}" + "".join(f"{ds:>14}" for ds in ds_names) + f"{'Size(MB)':>10}"
    print(header)
    print("-" * len(header))

    all_methods = set()
    for ds in all_results.values():
        all_methods.update(ds.keys())

    for method in sorted(all_methods):
        row = f"{method:<12}"
        for ds_name in ds_names:
            if method in all_results[ds_name]:
                f1 = all_results[ds_name][method]['f1'] * 100
                row += f"{f1:>13.1f}%"
            else:
                row += f"{'N/A':>14}"
        size = next(
            (all_results[ds][method]['model_size_mb']
             for ds in ds_names if method in all_results[ds]),
            0
        )
        row += f"{size:>9.2f}"
        print(row)

    print(f"\n{'='*60}")
    print("TRADITIONAL ML EXPERIMENTS COMPLETE")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
