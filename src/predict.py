# src/predict.py
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH  = BASE_DIR / "models" / "model.pkl"
THRESH_PATH = BASE_DIR / "models" / "threshold.json"

# load artifacts
model = joblib.load(MODEL_PATH)
with open(THRESH_PATH, "r") as f:
    threshold = float(json.load(f)["threshold"])

# pull expected columns from the trained pipeline
pre = model.named_steps["pre"]
cat_cols = list(pre.transformers_[0][2])   # ("cat", OneHotEncoder, cat_cols)
num_cols = list(pre.transformers_[1][2])   # ("num", StandardScaler, num_cols)
needed_cols = cat_cols + num_cols

def read_any(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Input not found: {p}")
    if p.suffix.lower() == ".parquet":
        return pd.read_parquet(p)
    if p.suffix.lower() == ".csv":
        return pd.read_csv(p)
    raise ValueError("Input must be .parquet or .csv")

def sanitize_inference(df: pd.DataFrame) -> pd.DataFrame:
    # ensure all required columns are present
    missing = [c for c in needed_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    X = df[needed_cols].copy()

    # numeric coercion + inf/NaN guard
    if num_cols:
        # coerce to numeric, keep strings as NaN
        X[num_cols] = (X[num_cols]
                       .apply(pd.to_numeric, errors="coerce"))
        # replace +/-inf, then fill NaN (choose a neutral fill)
        X[num_cols] = X[num_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    return X

def score(input_path: str, output_path: str):
    raw = read_any(input_path)
    X = sanitize_inference(raw)

    proba = model.predict_proba(X)[:, 1]
    pred  = (proba >= threshold).astype(int)

    out = raw.copy()
    out["discontinue_prob"] = proba
    out["discontinue_pred"] = pred

    out_path = Path(output_path)
    if out_path.suffix.lower() == ".parquet":
        out.to_parquet(out_path, index=False)
    elif out_path.suffix.lower() == ".csv":
        out.to_csv(out_path, index=False)
    else:
        raise ValueError("Output must be .parquet or .csv")

    print(f"✅ Saved predictions → {out_path}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    score(args.input, args.output)


