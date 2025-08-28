from pathlib import Path
import json
from src.train import main as train_main

def test_training_artifacts():
    train_main()
    assert Path("artifacts/model.joblib").exists()
    meta = json.loads(Path("artifacts/metadata.json").read_text())
    assert "metrics" in meta and "threshold" in meta
