import os
import sys
import pandas as pd
import pytest

# Добавляем папку src в путь импорта
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from predictor import FraudPredictor


@pytest.fixture(scope="module")
def predictor():
    return FraudPredictor()


def test_model_loaded(predictor):
    assert predictor.model is not None
    assert 0.0 < predictor.threshold < 1.0
    assert len(predictor.model_features) > 0


def test_predict_single_valid(predictor):
    sample = {
        "amount": 500.0,
        "avg_amount_30d": 50.0,
        "amount_to_avg_ratio": 10.0,
        "ip_address_risk_score": 0.9,
        "failed_pin_attempts_24h": 3,
        "customer_tenure_days": 30,
        "account_balance": 1000.0,
        "merchant_category": "crypto_exchange",
        "transaction_type": "online",
        "device_type": "unknown",
        "card_present": 0,
        "is_night": 1,
        "is_foreign_transaction": 1,
    }
    res = predictor.predict_single(sample)
    assert res["is_fraud"] in (0, 1)
    assert 0.0 <= res["probability"] <= 1.0
    assert res["verdict"] in ("МОШЕННИЧЕСТВО", "ЛЕГИТИМНАЯ ОПЕРАЦИЯ")


def test_predict_single_invalid_input(predictor):
    with pytest.raises(ValueError):
        predictor.predict_single({})


def test_predict_batch(predictor):
    df = pd.DataFrame([
        {
            "amount": 15.0,
            "avg_amount_30d": 20.0,
            "amount_to_avg_ratio": 0.75,
            "ip_address_risk_score": 0.05,
            "failed_pin_attempts_24h": 0,
            "merchant_category": "grocery",
            "transaction_type": "chip",
            "device_type": "pos_terminal",
            "card_present": 1,
        },
        {
            "amount": 2000.0,
            "avg_amount_30d": 100.0,
            "amount_to_avg_ratio": 20.0,
            "ip_address_risk_score": 0.95,
            "failed_pin_attempts_24h": 4,
            "merchant_category": "crypto_exchange",
            "transaction_type": "online",
            "device_type": "unknown",
            "card_present": 0,
        },
    ])
    out = predictor.predict_batch(df)
    assert "fraud_probability" in out.columns
    assert "predicted_is_fraud" in out.columns
    assert len(out) == 2