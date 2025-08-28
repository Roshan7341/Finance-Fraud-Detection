from fastapi.testclient import TestClient
from api.app import app, _load_model

def test_predict_endpoint():
    try:
        _load_model()
    except RuntimeError:
        return  # skip if model not trained
    client = TestClient(app)
    payload = {
        "transaction_amount": 350.75,
        "merchant_category": "electronics",
        "device_trust_score": 0.42,
        "num_recent_transactions": 15,
        "account_age_days": 250,
        "transaction_hour": 2,
        "is_international": 1,
        "card_present": 0,
        "failed_logins_24h": 3
    }
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert "fraud_probability" in body and "fraudulent" in body
