import json
import os
import time
import warnings
from datetime import datetime
import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    precision_recall_curve,
)
from lightgbm import LGBMClassifier

warnings.filterwarnings("ignore")

PROCESSED_DIR = os.path.join("data", "processed")
MODELS_DIR = os.path.join("models")
SAVED_MODELS_DIR = os.path.join(MODELS_DIR, "saved_models")
os.makedirs(SAVED_MODELS_DIR, exist_ok=True)


def find_best_threshold(y_true, y_proba):
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-8)
    best_idx = np.argmax(f1_scores[:-1])
    return float(thresholds[best_idx])


def evaluate_predictions(y_true, y_proba, threshold):
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "ROC-AUC": round(roc_auc_score(y_true, y_proba), 4),
        "PR-AUC": round(average_precision_score(y_true, y_proba), 4),
        "F1": round(f1_score(y_true, y_pred), 4),
        "Precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "Recall": round(recall_score(y_true, y_pred), 4),
    }


def main():
    print("Загрузка train и test выборок...")
    train_df = pd.read_parquet(os.path.join(PROCESSED_DIR, "train.parquet"))
    test_df = pd.read_parquet(os.path.join(PROCESSED_DIR, "test.parquet"))

    X_train_full = train_df.drop(columns=["is_fraud"])
    y_train = train_df["is_fraud"]
    X_test_full = test_df.drop(columns=["is_fraud"])
    y_test = test_df["is_fraud"]

    with open(os.path.join(MODELS_DIR, "selected_features.json"), "r", encoding="utf-8") as f:
        fs_data = json.load(f)

    # Конфигурации дополнительных моделей для Desktop-приложения
    configs = [
        {
            "model_name": "LogisticRegression",
            "fs_name": f"ElasticNet ({fs_data['elastic_net']['count']})",
            "features": fs_data["elastic_net"]["features"],
            "params": {"class_weight": "balanced", "max_iter": 500, "C": 1.0, "random_state": 42},
            "estimator": LogisticRegression(class_weight="balanced", max_iter=500, C=1.0, n_jobs=-1, random_state=42),
        },
        {
            "model_name": "LightGBM",
            "fs_name": f"SPA ({fs_data['spa']['count']})",
            "features": fs_data["spa"]["features"],
            "params": {"n_estimators": 150, "learning_rate": 0.05, "num_leaves": 31, "class_weight": "balanced"},
            "estimator": LGBMClassifier(
                n_estimators=150, learning_rate=0.05, num_leaves=31,
                class_weight="balanced", n_jobs=-1, random_state=42, verbose=-1
            ),
        },
        {
            "model_name": "RandomForest",
            "fs_name": f"GreedyAdd ({fs_data['greedy_add']['count']})",
            "features": fs_data["greedy_add"]["features"],
            "params": {"n_estimators": 80, "max_depth": 12, "class_weight": "balanced"},
            "estimator": RandomForestClassifier(
                n_estimators=80, max_depth=12, class_weight="balanced", n_jobs=-1, random_state=42
            ),
        },
    ]

    for cfg in configs:
        name = cfg["model_name"]
        fs_name = cfg["fs_name"]
        cols = cfg["features"]
        model = cfg["estimator"]

        print(f"\nОбучение {name} на наборе {fs_name}...")
        t0 = time.time()
        model.fit(X_train_full[cols], y_train)
        elapsed = round(time.time() - t0, 2)

        y_proba = model.predict_proba(X_test_full[cols])[:, 1]
        best_thr = find_best_threshold(y_test, y_proba)
        metrics = evaluate_predictions(y_test, y_proba, best_thr)

        timestamp_str = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
        base_name = f"{name}-{timestamp_str}"

        model_path = os.path.join(SAVED_MODELS_DIR, f"{base_name}.joblib")
        json_path = os.path.join(SAVED_MODELS_DIR, f"{base_name}.json")

        joblib.dump(model, model_path)

        metadata = {
            "model_name": name,
            "model_file": f"{base_name}.joblib",
            "created_at": timestamp_str,
            "feature_set_name": fs_name,
            "features": cols,
            "threshold": round(best_thr, 4),
            "hyperparameters": cfg["params"],
            "metrics": metrics,
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=4)

        print(f"  Готово за {elapsed}с | Порог: {best_thr:.4f} | Метрики: {metrics}")
        print(f"  Сохранено: {base_name}.joblib + .json")
        time.sleep(1)  # Гарантируем уникальность timestamp

    print("\nВсе дополнительные модели успешно сохранены в models/saved_models/!")


if __name__ == "__main__":
    main()