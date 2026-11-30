import json
import os
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from lightgbm import LGBMClassifier

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

PROCESSED_DIR = os.path.join("data", "processed")
MODELS_DIR = os.path.join("models")
FIGURES_DIR = os.path.join("reports", "figures")


def evaluate_subset(X_tr, y_tr, X_val, y_val, feature_indices):
    """Быстрая оценка качества подмножества признаков по метрике PR-AUC."""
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


def select_elastic_net(X_train, y_train, threshold=0.05):
    """1. Встроенный метод: Elastic Net."""
    print("\n[1/3] Запуск встроенного метода: Elastic Net...")
    start_time = time.time()

    model = SGDClassifier(
        loss="log_loss",
        penalty="elasticnet",
        alpha=0.001,
        l1_ratio=0.5,
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    coefs = np.abs(model.coef_[0])
    feature_names = X_train.columns.tolist()

    # Отбираем признаки, чей вес по модулю выше порога
    selected_mask = coefs >= threshold
    selected_features = [f for f, keep in zip(feature_names, selected_mask) if keep]

    elapsed = time.time() - start_time
    print(f"Elastic Net завершен за {elapsed:.2f} сек. Отобрано признаков: {len(selected_features)} из {len(feature_names)}")

    # Сохраняем график весов признаков
    coef_df = pd.DataFrame({"feature": feature_names, "abs_weight": coefs}).sort_values(
        by="abs_weight", ascending=False
    ).head(20)

    plt.figure(figsize=(10, 6))
    sns.barplot(x="abs_weight", y="feature", data=coef_df, hue="feature", palette="mako", legend=False)
    plt.axvline(threshold, color="red", linestyle="--", label=f"Порог отбора ({threshold})")
    plt.title("Топ-20 признаков по абсолютному весу (Elastic Net)")
    plt.xlabel("|Вес признака|")
    plt.ylabel("Признак")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "05_elastic_net_weights.png"), dpi=150)
    plt.close()

    return selected_features, elapsed


def select_greedy_add(X_sub, y_sub, max_features=20, min_gain=0.0005):
    """2. Комбинаторный метод: Жадное добавление (Add)."""
    print("\n[2/3] Запуск комбинаторного метода: Жадное добавление (Add)...")
    start_time = time.time()

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_sub, y_sub, test_size=0.25, random_state=42, stratify=y_sub
    )

    n_total = X_sub.shape[1]
    selected_indices = []
    remaining_indices = list(range(n_total))
    best_score = 0.0
    history = []

    for step in range(1, max_features + 1):
        best_candidate = None
        best_candidate_score = best_score

        for idx in remaining_indices:
            candidate_subset = selected_indices + [idx]
            score = evaluate_subset(X_tr, y_tr, X_val, y_val, candidate_subset)
            if score > best_candidate_score:
                best_candidate_score = score
                best_candidate = idx

        gain = best_candidate_score - best_score
        if best_candidate is not None and gain >= min_gain:
            selected_indices.append(best_candidate)
            remaining_indices.remove(best_candidate)
            best_score = best_candidate_score
            history.append(best_score)
            feat_name = X_sub.columns[best_candidate]
            print(f"  Шаг {step:2d}: добавлен '{feat_name}' | PR-AUC = {best_score:.5f} (+{gain:.5f})")
        else:
            print(f"  Остановка на шаге {step}: прирост меньше порога ({min_gain}).")
            break

    selected_features = [X_sub.columns[i] for i in selected_indices]
    elapsed = time.time() - start_time
    print(f"Жадное добавление завершено за {elapsed:.2f} сек. Отобрано признаков: {len(selected_features)}")

    # График сходимости Add
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(history) + 1), history, marker="o", color="#2980b9")
    plt.title("Сходимость алгоритма Жадного добавления (Add)")
    plt.xlabel("Количество отобранных признаков")
    plt.ylabel("PR-AUC на валидации")
    plt.xticks(range(1, len(history) + 1))
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "06_greedy_add_convergence.png"), dpi=150)
    plt.close()

    return selected_features, elapsed


def select_spa(X_sub, y_sub, n_iterations=60, learning_rate=0.08):
    """3. Эволюционный метод: Случайный поиск с адаптацией (СПА)."""
    print("\n[3/3] Запуск эволюционного метода: Случайный поиск с адаптацией (СПА)...")
    start_time = time.time()

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_sub, y_sub, test_size=0.25, random_state=42, stratify=y_sub
    )

    rng = np.random.default_rng(42)
    n_features = X_sub.shape[1]

    # Вектор вероятностей включения каждого признака (изначально 0.5)
    probs = np.full(n_features, 0.5)

    best_score = 0.0
    best_mask = np.ones(n_features, dtype=bool)
    score_history = []
    best_history = []

    for it in range(1, n_iterations + 1):
        # Сэмплируем маску признаков по текущим вероятностям
        mask = rng.random(n_features) < probs
        if not mask.any():
            mask[rng.integers(0, n_features)] = True

        indices = np.where(mask)[0].tolist()
        score = evaluate_subset(X_tr, y_tr, X_val, y_val, indices)
        score_history.append(score)

        # Адаптация вероятностей
        if score > best_score:
            best_score = score
            best_mask = mask.copy()
            # Поощряем признаки из лучшего подмножества
            probs = np.where(mask, probs + learning_rate, probs - learning_rate * 0.5)
        else:
            # Слегка подтягиваем вероятности в сторону лучшего известного решения
            probs = np.where(best_mask, probs + learning_rate * 0.2, probs - learning_rate * 0.2)

        # Ограничиваем вероятности в диапазоне [0.05, 0.95], чтобы сохранить исследование
        probs = np.clip(probs, 0.05, 0.95)
        best_history.append(best_score)

        if it % 10 == 0 or it == 1:
            print(f"  Итерация {it:2d}/{n_iterations}: текущий PR-AUC = {score:.5f} | лучший = {best_score:.5f} (признаков: {best_mask.sum()})")

    selected_features = [X_sub.columns[i] for i in np.where(best_mask)[0]]
    elapsed = time.time() - start_time
    print(f"СПА завершен за {elapsed:.2f} сек. Отобрано признаков: {len(selected_features)}")

    # График сходимости СПА
    plt.figure(figsize=(9, 5))
    plt.plot(range(1, n_iterations + 1), score_history, alpha=0.4, label="Текущая итерация", color="#7f8c8d")
    plt.plot(range(1, n_iterations + 1), best_history, linewidth=2, label="Лучший результат", color="#e67e22")
    plt.title("Динамика Случайного поиска с адаптацией (СПА)")
    plt.xlabel("Итерация")
    plt.ylabel("PR-AUC на валидации")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "07_spa_convergence.png"), dpi=150)
    plt.close()

    return selected_features, elapsed


def main():
    print("Загрузка обработанного train-набора...")
    train_df = pd.read_parquet(os.path.join(PROCESSED_DIR, "train.parquet"))
    X_train = train_df.drop(columns=["is_fraud"])
    y_train = train_df["is_fraud"]

    # Стратифицированная подвыборка 50 000 строк для итеративных методов (Add и СПА)
    X_sub, _, y_sub, _ = train_test_split(
        X_train, y_train, train_size=50_000, random_state=42, stratify=y_train
    )

    # Запуск всех трех алгоритмов (Вариант 1)
    enet_features, enet_time = select_elastic_net(X_train, y_train, threshold=0.05)
    add_features, add_time = select_greedy_add(X_sub, y_sub, max_features=20, min_gain=0.0005)
    spa_features, spa_time = select_spa(X_sub, y_sub, n_iterations=60, learning_rate=0.08)

    # Сохраняем результаты отбора в JSON для Этапа 3
    results = {
        "all_features": X_train.columns.tolist(),
        "elastic_net": {"features": enet_features, "count": len(enet_features), "time_sec": round(enet_time, 2)},
        "greedy_add": {"features": add_features, "count": len(add_features), "time_sec": round(add_time, 2)},
        "spa": {"features": spa_features, "count": len(spa_features), "time_sec": round(spa_time, 2)},
    }

    output_path = os.path.join(MODELS_DIR, "selected_features.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=4)

    print("\n--- Итоги отбора признаков ---")
    print(f"Все признаки: {len(X_train.columns)}")
    print(f"Elastic Net ({len(enet_features)}): {enet_features}")
    print(f"Жадное добавление ({len(add_features)}): {add_features}")
    print(f"СПА ({len(spa_features)}): {spa_features}")
    print(f"\nРезультаты сохранены в {output_path}")
    print(f"Графики сохранены в {FIGURES_DIR}")


if __name__ == "__main__":
    main()