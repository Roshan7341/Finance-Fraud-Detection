from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score
from joblib import dump
from .model import build_pipeline, ModelConfig, NUM_FEATS, CAT_FEATS

ART_DIR = Path("artifacts")
DATA_PATH = Path("data/transactions_synth.csv")

def main() -> None:
    ART_DIR.mkdir(parents=True, exist_ok=True)

    if not DATA_PATH.exists():
        from .gen_synth_data import main as gen
        print("[train] No data found; generating synthetic dataset...")
        gen()

    df = pd.read_csv(DATA_PATH)
    X = df[NUM_FEATS + CAT_FEATS]
    y = df["is_fraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    cfg = ModelConfig()
    pipe = build_pipeline(cfg)
    pipe.fit(X_train, y_train)

    proba = pipe.predict_proba(X_test)[:, 1]
    roc_auc = float(roc_auc_score(y_test, proba))
    ap = float(average_precision_score(y_test, proba))
    metrics = {"roc_auc": round(roc_auc, 4), "ap": round(ap, 4)}
    print("[train] Metrics:", metrics)

    dump(pipe, ART_DIR/"model.joblib")
    meta = {
        "model_path": str(ART_DIR/"model.joblib"),
        "threshold": 0.7,  # TODO: tune for desired precision/recall tradeoff
        "features": {"numerical": NUM_FEATS, "categorical": CAT_FEATS},
        "metrics": metrics,
    }
    (ART_DIR/"metadata.json").write_text(json.dumps(meta, indent=2))
    (ART_DIR/"metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"[train] Artifacts written to {ART_DIR}")

if __name__ == "__main__":
    main()
