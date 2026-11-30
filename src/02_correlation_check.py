import json
import os
import pandas as pd

PROCESSED_DIR = os.path.join("data", "processed")
MODELS_DIR = os.path.join("models")
REPORTS_DIR = os.path.join("reports")


def main():
    train_df = pd.read_parquet(os.path.join(PROCESSED_DIR, "train.parquet"))

    # Корреляция всех 45 признаков с целевой переменной is_fraud
    corr_series = train_df.corr(numeric_only=True)["is_fraud"].drop("is_fraud")
    corr_df = pd.DataFrame({
        "Feature": corr_series.index,
        "Correlation": corr_series.values,
        "Abs_Correlation": corr_series.abs().values,
    }).sort_values(by="Abs_Correlation", ascending=False)

    corr_path = os.path.join(REPORTS_DIR, "correlations.csv")
    corr_df.to_csv(corr_path, index=False, encoding="utf-8-sig")

    print("--- Топ-15 признаков по корреляции с is_fraud ---")
    print(corr_df.head(15).to_string(index=False))

    # Проверка: берут ли алгоритмы отбора топ-10 ключевых признаков по корреляции
    top_10 = corr_df.head(10)["Feature"].tolist()

    with open(os.path.join(MODELS_DIR, "selected_features.json"), "r", encoding="utf-8") as f:
        fs_data = json.load(f)

    print("\n--- Покрытие Топ-10 коррелирующих признаков алгоритмами отбора ---")
    for algo_key, algo_name in [
        ("elastic_net", "Elastic Net"),
        ("greedy_add", "Жадное добавление (Add)"),
        ("spa", "СПА"),
    ]:
        selected = set(fs_data[algo_key]["features"])
        matched = [f for f in top_10 if f in selected]
        missed = [f for f in top_10 if f not in selected]
        print(f"\n{algo_name}: взял {len(matched)} из 10 ключевых признаков")
        print(f"  Взял:     {matched}")
        print(f"  Пропустил:{missed}")


if __name__ == "__main__":
    main()