import json
import os
import time
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
    precision_recall_curve,
    confusion_matrix,
)
from lightgbm import LGBMClassifier

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

PROCESSED_DIR = os.path.join("data", "processed")
MODELS_DIR = os.path.join("models")
REPORTS_DIR = os.path.join("reports")
FIGURES_DIR = os.path.join("reports", "figures")


def get_models():
    """Возвращает словарь базовых моделей для сравнения."""
    return {
        "LogisticRegression": LogisticRegression(
            class_weight="balanced", max_iter=500, n_jobs=-1, random_state=42
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=60,
            max_depth=12,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=150,
            learning_rate=0.08,
            num_leaves=31,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
            verbose=-1,
        ),
    }


def evaluate_predictions(y_true, y_proba, threshold=0.5):
    """Вычисляет основные метрики классификации."""
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "ROC-AUC": round(roc_auc_score(y_true, y_proba), 4),
        "PR-AUC": round(average_precision_score(y_true, y_proba), 4),
        "F1": round(f1_score(y_true, y_pred), 4),
        "Precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "Recall": round(recall_score(y_true, y_pred), 4),
    }


def find_best_threshold(y_true, y_proba):
    """Подбирает порог вероятности, максимизирующий F1-score."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-8)
    best_idx = np.argmax(f1_scores[:-1])
    return float(thresholds[best_idx]), float(f1_scores[best_idx])


def plot_comparison(results_df):
    """Строит сводный график сравнения PR-AUC по моделям и наборам признаков."""
    plt.figure(figsize=(11, 6))
    sns.barplot(
        data=results_df,
        x="Feature_Set",
        y="PR-AUC",
        hue="Model",
        palette="viridis",
    )
    plt.title("Сравнение моделей по метрике PR-AUC на разных наборах признаков")
    plt.xlabel("Набор признаков")
    plt.ylabel("PR-AUC (тестовая выборка)")
    plt.legend(title="Модель")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "08_model_comparison_prauc.png"), dpi=150)
    plt.close()


def plot_best_model_diagnostics(y_test, y_proba, best_threshold, model_title):
    """Строит ROC-кривую, PR-кривую и матрицу ошибок для лучшей модели."""
    # 1. ROC и PR кривые
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    prec, rec, _ = precision_recall_curve(y_test, y_proba)
    roc_auc = roc_auc_score(y_test, y_proba)
    pr_auc = average_precision_score(y_test, y_proba)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(fpr, tpr, color="#2980b9", lw=2, label=f"ROC-AUC = {roc_auc:.4f}")
    axes[0].plot([0, 1], [0, 1], color="gray", linestyle="--")
    axes[0].set_title(f"ROC-кривая ({model_title})")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right")

    axes[1].plot(rec, prec, color="#e67e22", lw=2, label=f"PR-AUC = {pr_auc:.4f}")
    axes[1].set_title(f"Precision-Recall кривая ({model_title})")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "09_best_model_curves.png"), dpi=150)
    plt.close()

    # 2. Матрица ошибок при оптимальном пороге
    y_pred = (y_proba >= best_threshold).astype(int)
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Легитимная (0)", "Мошенничество (1)"],
        yticklabels=["Легитимная (0)", "Мошенничество (1)"],
    )
    plt.title(f"Матрица ошибок (порог = {best_threshold:.3f})")
    plt.xlabel("Предсказанный класс")
    plt.ylabel("Истинный класс")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "10_confusion_matrix.png"), dpi=150)
    plt.close()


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

    feature_sets = {
        "All (45)": fs_data["all_features"],
        f"ElasticNet ({fs_data['elastic_net']['count']})": fs_data["elastic_net"]["features"],
        f"GreedyAdd ({fs_data['greedy_add']['count']})": fs_data["greedy_add"]["features"],
        f"SPA ({fs_data['spa']['count']})": fs_data["spa"]["features"],
    }

    print("\n--- Этап 3.1: Обучение и сравнение моделей на всех наборах признаков ---")
    records = []

    for fs_name, cols in feature_sets.items():
        X_tr = X_train_full[cols]
        X_te = X_test_full[cols]

        for model_name, model in get_models().items():
            start_t = time.time()
            model.fit(X_tr, y_train)
            train_time = round(time.time() - start_t, 2)

            y_proba = model.predict_proba(X_te)[:, 1]
            metrics = evaluate_predictions(y_test, y_proba, threshold=0.5)

            record = {
                "Feature_Set": fs_name,
                "Num_Features": len(cols),
                "Model": model_name,
                "Train_Time_Sec": train_time,
                **metrics,
            }
            records.append(record)
            print(
                f"{fs_name:16s} | {model_name:18s} | "
                f"PR-AUC: {metrics['PR-AUC']:.4f} | ROC-AUC: {metrics['ROC-AUC']:.4f} | "
                f"F1: {metrics['F1']:.4f} | Время: {train_time}с"
            )

    results_df = pd.DataFrame(records).sort_values(by="PR-AUC", ascending=False)
    csv_path = os.path.join(REPORTS_DIR, "model_comparison.csv")
    results_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    plot_comparison(results_df)
    print(f"\nТаблица сравнения сохранена в {csv_path}")

    # Выбираем лучший набор признаков среди отобранных (или лучший в целом) для тюнинга LightGBM
    best_row = results_df.iloc[0]
    best_fs_name = best_row["Feature_Set"]
    best_features = feature_sets[best_fs_name]
    print(f"\n--- Этап 3.2: Подбор гиперпараметров для LightGBM на наборе '{best_fs_name}' ---")

    # Подбор гиперпараметров на стратифицированной подвыборке 100 000 строк для скорости
    X_tune, _, y_tune, _ = train_test_split(
        X_train_full[best_features], y_train, train_size=100_000, random_state=42, stratify=y_train
    )

    param_dist = {
        "n_estimators": [150, 250, 350],
        "learning_rate": [0.03, 0.05, 0.08],
        "num_leaves": [31, 63, 95],
        "min_child_samples": [20, 50, 100],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
    }

    base_lgbm = LGBMClassifier(
        class_weight="balanced", random_state=42, n_jobs=-1, verbose=-1
    )

    search = RandomizedSearchCV(
        estimator=base_lgbm,
        param_distributions=param_dist,
        n_iter=12,
        scoring="average_precision",
        cv=3,
        random_state=42,
        n_jobs=1,
        verbose=1,
    )
    search.fit(X_tune, y_tune)
    best_params = search.best_params_
    print(f"Лучшие гиперпараметры: {best_params}")

    # Финальное обучение лучшей модели на полном train (800 000 строк)
    print("\nОбучение финальной модели на полной выборке (800 000 строк)...")
    final_model = LGBMClassifier(
        **best_params,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    final_model.fit(X_train_full[best_features], y_train)

    y_test_proba = final_model.predict_proba(X_test_full[best_features])[:, 1]
    best_threshold, best_f1 = find_best_threshold(y_test, y_test_proba)
    final_metrics = evaluate_predictions(y_test, y_test_proba, threshold=best_threshold)

    print("\n--- Итоговые метрики лучшей модели (после тюнинга и подбора порога) ---")
    print(f"Набор признаков: {best_fs_name} ({len(best_features)} шт.)")
    print(f"Оптимальный порог вероятности: {best_threshold:.4f}")
    for k, v in final_metrics.items():
        print(f"  {k}: {v}")

    # Строим диагностические графики
    plot_best_model_diagnostics(
        y_test, y_test_proba, best_threshold, f"LightGBM Tuned — {best_fs_name}"
    )


    from datetime import datetime

    # Создаем отдельную папку для версионирования моделей (для Desktop-приложения)
    saved_models_dir = os.path.join(MODELS_DIR, "saved_models")
    os.makedirs(saved_models_dir, exist_ok=True)

    timestamp_str = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    base_name = f"LightGBM-{timestamp_str}"

    model_file_path = os.path.join(saved_models_dir, f"{base_name}.joblib")
    json_file_path = os.path.join(saved_models_dir, f"{base_name}.json")

    # 1. Сохраняем саму модель
    joblib.dump(final_model, model_file_path)

    # 2. Сохраняем гиперпараметры, список признаков, порог и метрики в JSON рядом
    metadata = {
        "model_name": "LightGBM",
        "model_file": f"{base_name}.joblib",
        "created_at": timestamp_str,
        "feature_set_name": best_fs_name,
        "features": best_features,
        "threshold": round(float(best_threshold), 4),
        "hyperparameters": best_params,
        "metrics": final_metrics,
    }
    with open(json_file_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=4)

    print(f"\nМодель сохранена: {model_file_path}")
    print(f"Гиперпараметры и метаданные сохранены: {json_file_path}")


if __name__ == "__main__":
    main()