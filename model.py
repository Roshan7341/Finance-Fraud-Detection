from __future__ import annotations
from dataclasses import dataclass
from typing import List
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

NUM_FEATS: List[str] = [
    "transaction_amount","device_trust_score","num_recent_transactions",
    "account_age_days","transaction_hour","is_international","card_present","failed_logins_24h"
]
CAT_FEATS: List[str] = ["merchant_category"]

@dataclass
class ModelConfig:
    n_estimators: int = 300
    max_depth: int | None = None
    random_state: int = 42
    n_jobs: int = -1

def build_pipeline(cfg: ModelConfig) -> Pipeline:
    num_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    cat_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore"))
    ])
    pre = ColumnTransformer([
        ("num", num_pipe, NUM_FEATS),
        ("cat", cat_pipe, CAT_FEATS),
    ])
    clf = RandomForestClassifier(
        n_estimators=cfg.n_estimators,
        max_depth=cfg.max_depth,
        random_state=cfg.random_state,
        n_jobs=cfg.n_jobs,
        class_weight="balanced"
    )
    return Pipeline([("pre", pre), ("clf", clf)])
