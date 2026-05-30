"""
Data loading and preprocessing for Paper 2.
Handles all 3 real datasets: C-MAPSS, SECOM, UCI PM.
Produces both tabular (for traditional ML) and tokenized (for transformers) formats.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path(__file__).parent.parent / "data"


def load_cmapss(subset="FD001", rul_threshold=30):
    """
    Load NASA C-MAPSS turbofan engine degradation dataset.
    Binary classification: will the engine fail within `rul_threshold` cycles?
    """
    train_path = DATA_DIR / "cmapss" / f"train_{subset}.txt"
    test_path = DATA_DIR / "cmapss" / f"test_{subset}.txt"
    rul_path = DATA_DIR / "cmapss" / f"RUL_{subset}.txt"

    columns = ['engine_id', 'cycle'] + [f'op_setting_{i}' for i in range(1, 4)] + \
              [f'sensor_{i}' for i in range(1, 22)]

    df_train = pd.read_csv(train_path, sep=r'\s+', header=None, names=columns)

    max_cycles = df_train.groupby('engine_id')['cycle'].max().reset_index()
    max_cycles.columns = ['engine_id', 'max_cycle']
    df_train = df_train.merge(max_cycles, on='engine_id')
    df_train['RUL'] = df_train['max_cycle'] - df_train['cycle']
    df_train['label'] = (df_train['RUL'] <= rul_threshold).astype(int)

    sensor_cols = [f'sensor_{i}' for i in range(1, 22)]
    op_cols = [f'op_setting_{i}' for i in range(1, 4)]
    feature_cols = op_cols + sensor_cols

    X = df_train[feature_cols].values
    y = df_train['label'].values

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    print(f"[C-MAPSS {subset}] Samples: {len(X)}, Features: {X.shape[1]}, "
          f"Failure rate: {y.mean()*100:.1f}%")

    return X, y, feature_cols, scaler


def load_secom():
    """
    Load SECOM semiconductor manufacturing dataset.
    Binary classification: defective (1) vs pass (-1).
    """
    data_path = DATA_DIR / "secom" / "secom.data"
    labels_path = DATA_DIR / "secom" / "secom_labels.data"

    X = pd.read_csv(data_path, sep=r'\s+', header=None)
    labels_df = pd.read_csv(labels_path, sep=r'\s+', header=None)
    y = (labels_df.iloc[:, 0] == 1).astype(int).values

    X = X.replace([np.inf, -np.inf], np.nan)
    nan_ratio = X.isnull().mean()
    drop_cols = nan_ratio[nan_ratio > 0.5].index.tolist()
    X = X.drop(columns=drop_cols)
    X = X.fillna(X.median())

    feature_cols = [f'feature_{i}' for i in range(X.shape[1])]
    X = X.values

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    print(f"[SECOM] Samples: {len(X)}, Features: {X.shape[1]} "
          f"(dropped {len(drop_cols)} high-NaN cols), Failure rate: {y.mean()*100:.1f}%")

    return X, y, feature_cols, scaler


def load_uci_pm():
    """
    Load UCI AI4I 2020 Predictive Maintenance dataset.
    Binary classification: machine failure (1) vs no failure (0).
    """
    csv_path = DATA_DIR / "uci_pm" / "ai4i2020.csv"

    df = pd.read_csv(csv_path)

    feature_cols_raw = ['Air temperature [K]', 'Process temperature [K]',
                        'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']

    type_col = 'Type'
    if type_col in df.columns:
        type_dummies = pd.get_dummies(df[type_col], prefix='type')
        X = pd.concat([df[feature_cols_raw], type_dummies], axis=1)
    else:
        X = df[feature_cols_raw].copy()

    feature_cols = list(X.columns)
    X = X.values.astype(float)

    y = df['Machine failure'].values.astype(int)

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    print(f"[UCI PM] Samples: {len(X)}, Features: {X.shape[1]}, "
          f"Failure rate: {y.mean()*100:.1f}%")

    return X, y, feature_cols, scaler


def prepare_splits(X, y, test_size=0.2, random_state=42):
    """Standard stratified train/test split."""
    return train_test_split(X, y, test_size=test_size,
                            random_state=random_state, stratify=y)


def tabular_to_text(X, feature_cols, max_features=20):
    """
    Convert tabular row to text representation for transformer input.
    Format: "feature_name: value feature_name: value ..."
    """
    texts = []
    cols_to_use = feature_cols[:max_features]
    for row in X:
        parts = [f"{cols_to_use[i]}: {row[i]:.4f}" for i in range(len(cols_to_use))]
        texts.append(" ".join(parts))
    return texts


def load_all_datasets():
    """Load all 3 datasets and return as a dict."""
    datasets = {}

    try:
        X, y, cols, scaler = load_cmapss()
        X_train, X_test, y_train, y_test = prepare_splits(X, y)
        datasets['C-MAPSS'] = {
            'X_train': X_train, 'X_test': X_test,
            'y_train': y_train, 'y_test': y_test,
            'feature_cols': cols, 'scaler': scaler
        }
    except Exception as e:
        print(f"[ERROR] C-MAPSS: {e}")

    try:
        X, y, cols, scaler = load_secom()
        X_train, X_test, y_train, y_test = prepare_splits(X, y)
        datasets['SECOM'] = {
            'X_train': X_train, 'X_test': X_test,
            'y_train': y_train, 'y_test': y_test,
            'feature_cols': cols, 'scaler': scaler
        }
    except Exception as e:
        print(f"[ERROR] SECOM: {e}")

    try:
        X, y, cols, scaler = load_uci_pm()
        X_train, X_test, y_train, y_test = prepare_splits(X, y)
        datasets['UCI-PM'] = {
            'X_train': X_train, 'X_test': X_test,
            'y_train': y_train, 'y_test': y_test,
            'feature_cols': cols, 'scaler': scaler
        }
    except Exception as e:
        print(f"[ERROR] UCI PM: {e}")

    return datasets


if __name__ == "__main__":
    print("=" * 60)
    print("Loading and validating all datasets")
    print("=" * 60)

    datasets = load_all_datasets()

    print(f"\nLoaded {len(datasets)} datasets: {list(datasets.keys())}")

    for name, data in datasets.items():
        print(f"\n--- {name} ---")
        print(f"  Train: {data['X_train'].shape}, Test: {data['X_test'].shape}")
        print(f"  Train failure rate: {data['y_train'].mean()*100:.1f}%")
        print(f"  Test failure rate:  {data['y_test'].mean()*100:.1f}%")

        texts = tabular_to_text(data['X_test'][:2], data['feature_cols'])
        print(f"  Sample text input: {texts[0][:120]}...")
