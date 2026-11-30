import os
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from lightgbm import LGBMClassifier

warnings.filterwarnings("ignore")

PROCESSED_DIR = os.path.join("data", "processed")
REPORTS_DIR = os.path.join("reports")


def evaluate_subset(X_tr, y_tr, X_val, y_val, feature_indices):
    if len(feature_indices) == 0:
        return 0.0
    model = LGBMClassifier(
        n_estimators=40,
        learning_rate=0.1,
        num_leaves=31,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(X_tr.iloc[:, feature_indices], y_tr)
    y_pred_proba = model.predict_proba(X_val.iloc[:, feature_indices])[:, 1]
    return average_precision_score(y_val, y_pred_proba)


def run_spa(X, y, n_iterations=60, learning_rate=0.08):
    start_time = time.time()
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    rng = np.random.default_rng(42)
    n_features = X.shape[1]
    probs = np.full(n_features, 0.5)
    best_score = 0.0
    best_mask = np.ones(n_features, dtype=bool)

    for it in range(1, n_iterations + 1):
        mask = rng.random(n_features) < probs
        if not mask.any():
            mask[rng.integers(0, n_features)] = True

        score = evaluate_subset(X_tr, y_tr, X_val, y_val, np.where(mask)[0].tolist())

        if score > best_score:
            best_score = score
            best_mask = mask.copy()
            probs = np.where(mask, probs + learning_rate, probs - learning_rate * 0.5)
        else:
            probs = np.where(best_mask, probs + learning_rate * 0.2, probs - learning_rate * 0.2)

        probs = np.clip(probs, 0.05, 0.95)
        if it % 20 == 0:
            print(f"  Итерация {it}/{n_iterations}: лучший PR-AUC={best_score:.5f} (признаков: {best_mask.sum()})")

    elapsed = round(time.time() - start_time, 2)
    selected_features = [X.columns[i] for i in np.where(best_mask)[0]]
    return selected_features, best_score, elapsed


def main():
    print("Загрузка данных для бенчмарка СПА...")
    train_df = pd.read_parquet(os.path.join(PROCESSED_DIR, "train.parquet"))
    test_df = pd.read_parquet(os.path.join(PROCESSED_DIR, "test.parquet"))
    full_df = pd.concat([train_df, test_df], ignore_index=True)

    X_full = full_df.drop(columns=["is_fraud"])
    y_full = full_df["is_fraud"]

    sizes = [50_000, 200_000, 1_000_000]
    benchmark_results = []

    for size in sizes:
        print(f"\n--- Запуск СПА на {size} строках ---")
        if size < len(X_full):
            X_sub, _, y_sub, _ = train_test_split(
                X_full, y_full, train_size=size, random_state=42, stratify=y_full
            )
        else:
            X_sub, y_sub = X_full, y_full

        feats, score, elapsed = run_spa(X_sub, y_sub, n_iterations=60)
        print(f"Итог ({size} строк): {len(feats)} признаков | PR-AUC={score:.4f} | Время={elapsed} сек")
        benchmark_results.append({
            "Algorithm": "SPA",
            "Rows": size,
            "Num_Features": len(feats),
            "PR_AUC": round(score, 4),
            "Time_Sec": elapsed,
            "Features": ", ".join(feats),
        })

    out_csv = os.path.join(REPORTS_DIR, "benchmark_spa.csv")
    pd.DataFrame(benchmark_results).to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"\nРезультаты замеров сохранены в {out_csv}")


if __name__ == "__main__":
    main()