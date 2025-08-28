# Financial Transaction Fraud Detection – End-to-End ML Demo

> **Disclaimer:** Demo/educational project. Do **not** use on real customer data or production decisions.

A realistic, **human-written** example of a fraud detection pipeline for banking/fintech:
- Synthetic transactions (safe, no PII)
- scikit-learn pipeline (preprocessing + RandomForest)
- Saved artifacts and metrics
- FastAPI service for real-time scoring
- Pytests, Makefile, Dockerfile, and CI stub

## Motivation — why this exists
I wanted a compact, production-shaped example of fraud detection that covers the whole path from data to a running API, with a few honest imperfections/TODOs to make it practical rather than over-polished.

## How it works (plain language)
1. **Generate synthetic transactions** with features like amount, merchant category, device trust score, account age, hour of day, international flag, and recent activity.
2. **Train a model** (RandomForest) in a preprocessing pipeline that handles missing values and encodes categories.
3. **Save artifacts** (`artifacts/model.joblib`, `artifacts/metadata.json`, `artifacts/metrics.json`) and print ROC-AUC/AP.
4. **Serve predictions** via FastAPI `/predict` returning `{ "fraud_probability": 0.xx, "fraudulent": true/false }` based on a threshold from metadata.
5. **Test** that training writes artifacts and the API responds.

## Setup (Mac/Linux)
```bash
git clone <your-fork-url> finance-fraud-detection-demo
cd finance-fraud-detection-demo

python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

make train     # generates data + trains
make serve     # starts FastAPI on :8000
```

**Try a request**
```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "transaction_amount": 350.75,
  "merchant_category": "electronics",
  "device_trust_score": 0.42,
  "num_recent_transactions": 15,
  "account_age_days": 250,
  "transaction_hour": 2,
  "is_international": true,
  "card_present": false,
  "failed_logins_24h": 3
}'
```
Response:
```json
{"fraud_probability": 0.81, "fraudulent": true, "threshold": 0.7}
```

### Windows caveats
- Activate venv with `.\.venv\Scripts\activate`.
- If `make` isn’t installed, use the underlying commands from `Makefile` directly.
- WSL2 is a solid option for a Linux-like environment.

## Limitations / Known issues
- Synthetic dataset; **not** representative of production banking data.
- Fixed threshold in `metadata.json`.  # TODO: add calibration/operating points by channel/LOB.
- Minimal features; no sequence modeling or graph features yet.
- No auth on API; add OAuth/JWT, rate limiting, and audit logging for real deployments.
- CI is basic; add linting, type checks, security scanning, and caching.

## Future improvements / TODOs
- Try XGBoost/LightGBM and probability calibration.
- Add time-window features and sequence models.
- Model/data drift detection + monitoring dashboards.
- Batch scoring job and Kafka streaming example.
- Docker Compose with local Postgres feature cache.
- Bias/fairness documentation (false positives impact).

## Example outputs
- `artifacts/metrics.json` (e.g., `{"roc_auc": 0.93, "ap": 0.41}`)
- API response:
```json
{"fraud_probability": 0.81, "fraudulent": true, "threshold": 0.7}
```

## Git practices
Suggested conventional commits:
- `feat(data): add synthetic transactions generator with recency & device trust`
- `feat(train): preprocessing + RandomForest with class_weight='balanced'`
- `feat(api): FastAPI /predict using threshold from metadata`
- `test: add smoke tests for training artifacts and API`
- `docs(readme): add curl example and Windows caveats`
- `chore(ci): basic pytest workflow`

Keep release notes in `CHANGELOG.md`.

## Credits
Author: **Roshan Reddy**  
GitHub: **Roshan7341**

---
> A few `# TODO:` notes and pragmatic assumptions are included on purpose to keep this realistic.
