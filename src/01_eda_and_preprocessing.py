import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Настройки отображения графиков
sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)

# Пути к файлам
RAW_DATA_PATH = os.path.join("data", "raw", "creditcard_fraud_synthetic.csv")
PROCESSED_DIR = os.path.join("data", "processed")
MODELS_DIR = os.path.join("models")
FIGURES_DIR = os.path.join("reports", "figures")

# Создаем директории, если их нет
for directory in [PROCESSED_DIR, MODELS_DIR, FIGURES_DIR]:
    os.makedirs(directory, exist_ok=True)


def reduce_memory_usage(df: pd.DataFrame) -> pd.DataFrame:
    """Сжимает числовые типы данных для экономии оперативной памяти."""
    start_mem = df.memory_usage().sum() / 1024**2
    print(f"Потребление памяти до оптимизации: {start_mem:.2f} МБ")

    for col in df.select_dtypes(include=["int64", "float64"]).columns:
        col_min = df[col].min()
        col_max = df[col].max()

        if str(df[col].dtype).startswith("int"):
            if col_min >= np.iinfo(np.int8).min and col_max <= np.iinfo(np.int8).max:
                df[col] = df[col].astype(np.int8)
            elif col_min >= np.iinfo(np.int16).min and col_max <= np.iinfo(np.int16).max:
                df[col] = df[col].astype(np.int16)
            elif col_min >= np.iinfo(np.int32).min and col_max <= np.iinfo(np.int32).max:
                df[col] = df[col].astype(np.int32)
        else:
            df[col] = df[col].astype(np.float32)

    end_mem = df.memory_usage().sum() / 1024**2
    saved = 100 * (start_mem - end_mem) / start_mem
    print(f"Потребление памяти после оптимизации: {end_mem:.2f} МБ (экономия {saved:.1f}%)")
    return df


def run_eda(df: pd.DataFrame) -> None:
    """Проводит исследовательский анализ данных и сохраняет графики."""
    print("\n--- Базовая информация о датасете ---")
    print(f"Размерность: {df.shape[0]} строк, {df.shape[1]} столбцов")
    print(f"Количество пропусков:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
    print(f"Количество полных дубликатов: {df.duplicated().sum()}")

    fraud_counts = df["is_fraud"].value_counts()
    fraud_ratio = df["is_fraud"].value_counts(normalize=True) * 100
    print("\n--- Распределение целевой переменной (is_fraud) ---")
    print(f"Легитимные (0): {fraud_counts[0]} ({fraud_ratio[0]:.2f}%)")
    print(f"Мошеннические (1): {fraud_counts[1]} ({fraud_ratio[1]:.2f}%)")

    # 1. График дисбаланса классов
    plt.figure(figsize=(7, 5))
    ax = sns.countplot(x="is_fraud", data=df, hue="is_fraud", palette=["#2ecc71", "#e74c3c"], legend=False)
    ax.set_title("Распределение классов (is_fraud)")
    ax.set_xlabel("Класс (0 — легитимная, 1 — мошенничество)")
    ax.set_ylabel("Количество транзакций")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "01_class_distribution.png"), dpi=150)
    plt.close()

    # 2. Матрица корреляций (только числовые признаки без ID)
    num_cols = df.select_dtypes(include=[np.number]).columns.drop(
        ["transaction_id", "customer_id", "merchant_id"], errors="ignore"
    )
    corr = df[num_cols].corr()
    plt.figure(figsize=(14, 11))
    sns.heatmap(corr, cmap="coolwarm", center=0, fmt=".2f", linewidths=0.3)
    plt.title("Матрица корреляций числовых признаков")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "02_correlation_matrix.png"), dpi=150)
    plt.close()

    # 3. Распределение ключевых риск-признаков по классам (на подвыборке 100к для скорости отрисовки)
    sample_df = df.sample(n=min(100_000, len(df)), random_state=42)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    sns.boxplot(x="is_fraud", y="ip_address_risk_score", data=sample_df, ax=axes[0], hue="is_fraud", legend=False)
    axes[0].set_title("IP Address Risk Score")

    sns.boxplot(x="is_fraud", y="amount_to_avg_ratio", data=sample_df, ax=axes[1], hue="is_fraud", legend=False)
    axes[1].set_ylim(0, sample_df["amount_to_avg_ratio"].quantile(0.98))
    axes[1].set_title("Отношение суммы к средней (amount_to_avg_ratio)")

    sns.barplot(x="is_fraud", y="failed_pin_attempts_24h", data=sample_df, ax=axes[2], hue="is_fraud", legend=False)
    axes[2].set_title("Среднее число неверных PIN за 24ч")

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "03_key_features_by_class.png"), dpi=150)
    plt.close()

    # 4. Доля мошенничества по категориям продавцов
    plt.figure(figsize=(10, 5))
    cat_fraud = df.groupby("merchant_category")["is_fraud"].mean().sort_values(ascending=False) * 100
    sns.barplot(x=cat_fraud.values, y=cat_fraud.index, hue=cat_fraud.index, palette="viridis", legend=False)
    plt.title("Доля мошеннических операций по категориям продавцов (%)")
    plt.xlabel("Доля мошенничества (%)")
    plt.ylabel("Категория")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "04_fraud_by_category.png"), dpi=150)
    plt.close()

    print(f"\nГрафики EDA сохранены в папку: {FIGURES_DIR}")


def preprocess_and_split(df: pd.DataFrame) -> None:
    """Очистка, кодирование, масштабирование и сохранение train/test."""
    print("\n--- Предобработка данных ---")

    # 1. Удаляем дубликаты, если есть
    df = df.drop_duplicates().copy()

    # 2. Удаляем ID-столбцы, не несущие обобщающей способности
    id_cols = ["transaction_id", "customer_id", "merchant_id"]
    df = df.drop(columns=[c for c in id_cols if c in df.columns])

    # 3. Заполняем пропуски (на случай если они есть)
    for col in df.select_dtypes(include=[np.number]).columns:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())
    for col in df.select_dtypes(include=["object", "category"]).columns:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].mode()[0])

    # 4. One-Hot кодирование категориальных признаков
    cat_cols = ["merchant_category", "transaction_type", "device_type"]
    existing_cat_cols = [c for c in cat_cols if c in df.columns]
    df = pd.get_dummies(df, columns=existing_cat_cols, drop_first=True, dtype=np.int8)

    # 5. Разделяем на признаки (X) и целевую переменную (y)
    X = df.drop(columns=["is_fraud"])
    y = df["is_fraud"].astype(np.int8)

    # 6. Стратифицированное разбиение на train (80%) и test (20%)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 7. Масштабирование числовых (не бинарных) признаков
    # Fit делаем ТОЛЬКО на train, чтобы избежать утечки данных (data leakage)
    binary_cols = [col for col in X_train.columns if X_train[col].nunique() <= 2]
    scale_cols = [col for col in X_train.columns if col not in binary_cols]

    scaler = StandardScaler()
    X_train[scale_cols] = scaler.fit_transform(X_train[scale_cols]).astype(np.float32)
    X_test[scale_cols] = scaler.transform(X_test[scale_cols]).astype(np.float32)

    # Сохраняем скейлер и список масштабируемых колонок для будущего приложения
    joblib.dump({"scaler": scaler, "scale_cols": scale_cols, "feature_names": list(X_train.columns)},
                os.path.join(MODELS_DIR, "preprocessing_artifacts.joblib"))

    # 8. Сохраняем готовые выборки в Parquet
    train_df = X_train.copy()
    train_df["is_fraud"] = y_train.values
    test_df = X_test.copy()
    test_df["is_fraud"] = y_test.values

    train_path = os.path.join(PROCESSED_DIR, "train.parquet")
    test_path = os.path.join(PROCESSED_DIR, "test.parquet")

    train_df.to_parquet(train_path, index=False)
    test_df.to_parquet(test_path, index=False)

    print(f"Итоговое количество признаков: {X_train.shape[1]}")
    print(f"Размер train: {X_train.shape}, размер test: {X_test.shape}")
    print(f"Данные сохранены в {PROCESSED_DIR}")


def main():
    if not os.path.exists(RAW_DATA_PATH):
        raise FileNotFoundError(
            f"Файл не найден: {RAW_DATA_PATH}\n"
            f"Убедитесь, что вы положили creditcard_fraud_synthetic.csv в папку data/raw/"
        )

    print(f"Загрузка датасета: {RAW_DATA_PATH}...")
    df = pd.read_csv(RAW_DATA_PATH)
    df = reduce_memory_usage(df)

    run_eda(df)
    preprocess_and_split(df)
    print("\nЭтап 1 успешно завершен!")


if __name__ == "__main__":
    main()