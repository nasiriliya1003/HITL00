"""
data_prep.py
------------
Load and preprocess the German Credit dataset.
Produces: data/X_train.npy, X_test.npy, y_train.npy, y_test.npy,
          data/feature_names.json, data/column_info.json
"""

import pandas as pd
import numpy as np
import json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import os, warnings
warnings.filterwarnings("ignore")

SEED = 42
DATA_PATH = "data/credit_dataset.csv"

# ── helpers ────────────────────────────────────────────────────────────────────

def load_raw(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    return df


def preprocess(df: pd.DataFrame):
    """
    Encode categoricals, scale numerics, return X, y, feature names,
    and metadata needed by the Flask interface.
    """
    df = df.copy()

    # Binary target: Good=1, Bad=0
    df["Risk"] = (df["Risk"].str.strip() == "Good").astype(int)
    y = df["Risk"].values

    # Drop target
    df.drop(columns=["Risk"], inplace=True)

    # Identify column types
    cat_cols  = ["Sex", "Housing", "Saving accounts", "Checking account", "Purpose"]
    num_cols  = ["Age", "Job", "Credit amount", "Duration"]

    # Encode categoricals
    label_maps = {}
    for col in cat_cols:
        df[col] = df[col].astype(str).str.strip()
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_maps[col] = {int(v): k for v, k in
                           zip(le.transform(le.classes_), le.classes_)}

    # Scale numerics
    scaler = StandardScaler()
    df[num_cols] = scaler.fit_transform(df[num_cols])

    X = df.values.astype(float)
    feature_names = list(df.columns)

    # Save column metadata for Flask UI
    col_info = {
        "cat_cols":    cat_cols,
        "num_cols":    num_cols,
        "label_maps":  label_maps,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_std":  scaler.scale_.tolist(),
        "feature_names": feature_names,
        "num_col_indices": [feature_names.index(c) for c in num_cols],
        "cat_col_indices": [feature_names.index(c) for c in cat_cols],
    }

    return X, y, feature_names, col_info


def main():
    os.makedirs("data", exist_ok=True)
    df = load_raw(DATA_PATH)
    print(f"[data_prep] Loaded {len(df)} rows, {df.shape[1]} columns")

    X, y, feature_names, col_info = preprocess(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=SEED, stratify=y
    )

    np.save("data/X_train.npy", X_train)
    np.save("data/X_test.npy",  X_test)
    np.save("data/y_train.npy", y_train)
    np.save("data/y_test.npy",  y_test)

    with open("data/feature_names.json", "w") as f:
        json.dump(feature_names, f)
    with open("data/col_info.json", "w") as f:
        json.dump(col_info, f)

    print(f"[data_prep] Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"[data_prep] Class balance (train) — Good: {y_train.mean():.2%}")
    print("[data_prep] Done. Artefacts saved to data/")


if __name__ == "__main__":
    main()
