import glob
import json
import logging
import os
from datetime import datetime
import joblib
import numpy as np
import pandas as pd

MODELS_DIR = os.path.join("models")
SAVED_MODELS_DIR = os.path.join(MODELS_DIR, "saved_models")
LOGS_DIR = os.path.join("logs")
os.makedirs(LOGS_DIR, exist_ok=True)

logging.basicConfig(
    filename=os.path.join(LOGS_DIR, "predictions.log"),
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    encoding="utf-8",
)


class FraudPredictor:
    """Класс для загрузки сохраненных моделей (joblib + json) и классификации."""

    def __init__(self, models_dir: str = MODELS_DIR, json_path: str | None = None):
        self.models_dir = models_dir
        self.saved_dir = os.path.join(models_dir, "saved_models")
        prep_path = os.path.join(models_dir, "preprocessing_artifacts.joblib")

        if not os.path.exists(prep_path):
            raise FileNotFoundError(
                f"Не найден файл артефактов предобработки: {prep_path}"
            )

        prep_data = joblib.load(prep_path)
        self.scaler = prep_data["scaler"]
        self.scale_cols = prep_data["scale_cols"]
        self.all_feature_names = prep_data["feature_names"]

        available = self.list_available_models()
        if not available:
            raise FileNotFoundError(
                f"В папке {self.saved_dir} нет сохраненных моделей (.json + .joblib)."
            )

        # По умолчанию загружаем самую свежую модель (последнюю в отсортированном списке)
        target_json = json_path if json_path else available[-1]["json_path"]
        self.load_model(target_json)

    def list_available_models(self) -> list[dict]:
        """Возвращает список всех доступных моделей в models/saved_models/."""
        json_files = sorted(glob.glob(os.path.join(self.saved_dir, "*.json")))
        models_info = []
        for path in json_files:
            try:
                with open(path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                models_info.append({
                    "json_path": path,
                    "label": f"{meta.get('model_name', 'Model')} | {meta.get('feature_set_name', '')} ({meta.get('created_at', '')})",
                    "metadata": meta,
                })
            except Exception:
                continue
        return models_info

    def load_model(self, json_path: str) -> None:
        """Загружает конкретную модель по пути к ее JSON-файлу."""
        with open(json_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        model_path = os.path.join(self.saved_dir, self.metadata["model_file"])
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Не найден файл модели: {model_path}")

        self.model = joblib.load(model_path)
        self.model_features = self.metadata["features"]
        self.threshold = float(self.metadata["threshold"])
        self.feature_set_name = self.metadata["feature_set_name"]
        self.model_name = self.metadata["model_name"]
        self.hyperparameters = self.metadata["hyperparameters"]
        self.current_json_path = json_path

        logging.info(
            f"Загружена модель {self.metadata['model_file']} | "
            f"набор={self.feature_set_name} | порог={self.threshold:.4f}"
        )

    def _preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        data = df.copy()
        drop_cols = ["transaction_id", "customer_id", "merchant_id", "is_fraud"]
        data = data.drop(columns=[c for c in drop_cols if c in data.columns])

        cat_cols = ["merchant_category", "transaction_type", "device_type"]
        existing_cats = [c for c in cat_cols if c in data.columns]
        if existing_cats:
            data = pd.get_dummies(data, columns=existing_cats, dtype=np.int8)

        data = data.reindex(columns=self.all_feature_names, fill_value=0)
        data[self.scale_cols] = self.scaler.transform(data[self.scale_cols]).astype(np.float32)

        return data[self.model_features]

    def predict_single(self, transaction: dict) -> dict:
        if not isinstance(transaction, dict) or len(transaction) == 0:
            raise ValueError("Входные данные транзакции должны быть непустым словарем.")

        df = pd.DataFrame([transaction])
        X = self._preprocess(df)
        prob = float(self.model.predict_proba(X)[0, 1])
        is_fraud = int(prob >= self.threshold)

        result = {
            "is_fraud": is_fraud,
            "verdict": "МОШЕННИЧЕСТВО" if is_fraud == 1 else "ЛЕГИТИМНАЯ ОПЕРАЦИЯ",
            "probability": round(prob, 4),
            "threshold": round(self.threshold, 4),
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

        logging.info(
            f"SINGLE | model={self.model_name} | amount={transaction.get('amount')} | "
            f"prob={result['probability']} | verdict={result['verdict']}"
        )
        return result

    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            raise ValueError("Передан пустой DataFrame.")

        X = self._preprocess(df)
        probs = self.model.predict_proba(X)[:, 1]
        preds = (probs >= self.threshold).astype(int)

        out_df = df.copy()
        out_df["fraud_probability"] = np.round(probs, 4)
        out_df["predicted_is_fraud"] = preds

        fraud_count = int(preds.sum())
        logging.info(
            f"BATCH | model={self.model_name} | rows={len(df)} | detected_fraud={fraud_count} "
            f"({fraud_count / len(df) * 100:.2f}%)"
        )
        return out_df