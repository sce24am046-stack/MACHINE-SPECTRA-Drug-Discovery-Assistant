from pathlib import Path
from urllib.request import urlretrieve
import json
import joblib
import numpy as np
import pandas as pd

from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.descriptors import DESCRIPTOR_NAMES, calculate_descriptors

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

DATA_URL = "https://raw.githubusercontent.com/deepchem/deepchem/master/datasets/delaney-processed.csv"
DATA_PATH = DATA_DIR / "delaney-processed.csv"
MODEL_PATH = MODEL_DIR / "solubility_model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"

TARGET = "measured log solubility in mols per litre"
SMILES_COL = "smiles"

def download_dataset():
    if not DATA_PATH.exists():
        print(f"Downloading Delaney dataset from:\n{DATA_URL}")
        urlretrieve(DATA_URL, DATA_PATH)
    return DATA_PATH

def scaffold_key(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)

def scaffold_split(df, train_frac=0.80, valid_frac=0.10, seed=42):
    """Deterministic scaffold split to reduce scaffold leakage."""
    rng = np.random.default_rng(seed)
    groups = {}

    for idx, smi in enumerate(df[SMILES_COL]):
        key = scaffold_key(smi)
        if key is None:
            key = f"INVALID_{idx}"
        groups.setdefault(key, []).append(idx)

    group_items = list(groups.values())
    rng.shuffle(group_items)
    group_items.sort(key=len, reverse=True)

    n = len(df)
    train_target = int(train_frac * n)
    valid_target = int(valid_frac * n)

    train_idx, valid_idx, test_idx = [], [], []
    for group in group_items:
        if len(train_idx) + len(group) <= train_target:
            train_idx.extend(group)
        elif len(valid_idx) + len(group) <= valid_target:
            valid_idx.extend(group)
        else:
            test_idx.extend(group)

    # Guarantee non-empty partitions for unusual datasets.
    if not valid_idx or not test_idx:
        raise RuntimeError("Scaffold split produced an empty validation/test set.")

    return (
        df.iloc[train_idx].reset_index(drop=True),
        df.iloc[valid_idx].reset_index(drop=True),
        df.iloc[test_idx].reset_index(drop=True),
    )

def featurize(df):
    rows, keep = [], []
    for i, smi in enumerate(df[SMILES_COL].astype(str)):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        rows.append(calculate_descriptors(mol))
        keep.append(i)

    X = pd.DataFrame(rows, columns=DESCRIPTOR_NAMES)
    y = df.iloc[keep][TARGET].astype(float).to_numpy()
    return X, y

def evaluate(model, X, y):
    pred = model.predict(X)
    return {
        "MAE": float(mean_absolute_error(y, pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
        "R2": float(r2_score(y, pred)),
    }

def main():
    download_dataset()
    df = pd.read_csv(DATA_PATH)

    required = {SMILES_COL, TARGET}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")

    df = df[[SMILES_COL, TARGET]].dropna().reset_index(drop=True)

    train_df, valid_df, test_df = scaffold_split(df)

    X_train, y_train = featurize(train_df)
    X_valid, y_valid = featurize(valid_df)
    X_test, y_test = featurize(test_df)

    model = RandomForestRegressor(
        n_estimators=500,
        max_features="sqrt",
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    metrics = {
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "validation_rows": int(len(X_valid)),
        "test_rows": int(len(X_test)),
        "features": DESCRIPTOR_NAMES,
        "validation": evaluate(model, X_valid, y_valid),
        "test": evaluate(model, X_test, y_test),
        "model": "RandomForestRegressor",
        "target": TARGET,
        "split": "scaffold 80/10/10",
    }

    artifact = {
        "model": model,
        "feature_names": DESCRIPTOR_NAMES,
        "target": TARGET,
        "metrics": metrics,
    }

    joblib.dump(artifact, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))

    print("\nTraining complete.")
    print(f"Model:  {MODEL_PATH}")
    print(f"Metrics: {METRICS_PATH}")
    print("\nTest metrics:")
    for k, v in metrics["test"].items():
        print(f"  {k}: {v:.4f}")

if __name__ == "__main__":
    main()
