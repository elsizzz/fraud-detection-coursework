# Классификация мошеннических финансовых операций

Курсовая работа по разработке ML-приложения на Python (Вариант 1: Elastic Net, Жадное добавление, СПА).

## Структура проекта
- `data/raw/` — исходный датасет `creditcard_fraud_synthetic.csv` (1 000 000 строк).
- `data/processed/` — предобработанные выборки `train.parquet` и `test.parquet`.
- `models/preprocessing_artifacts.joblib` — сохраненный `StandardScaler` и список признаков.
- `models/selected_features.json` — результаты отбора признаков тремя методами.
- `models/saved_models/` — обученные модели (`*.joblib`) и их гиперпараметры/метрики (`*.json`).
- `reports/figures/` — графики EDA, сходимости алгоритмов отбора и оценки моделей.
- `reports/*.csv` — таблицы корреляций, замеров времени (50к/200к/1000к) и сравнения моделей.
- `src/01_eda_and_preprocessing.py` — оптимизация памяти, EDA, кодирование и масштабирование.
- `src/02_feature_selection.py` — встроенный, комбинаторный и эволюционный отбор признаков.
- `src/02_correlation_check.py` — анализ корреляций и покрытия ключевых признаков.
- `src/fs_greedy_add.py` и `src/fs_spa.py` — отдельные модули и бенчмарк времени на 50к/200к/1000к.
- `src/03_train_and_evaluate.py` — обучение 12 моделей, тюнинг LightGBM, подбор порога.
- `src/03_export_extra_models.py` — экспорт дополнительных моделей для GUI.
- `src/predictor.py` — модуль инференса и логирования (`logs/predictions.log`).
- `src/app.py` — Desktop-приложение на PySide6.
- `tests/test_predictor.py` — автотесты модуля предсказаний (`pytest`).

## Запуск
1. `pip install -r requirements.txt`
2. `python src/app.py` — запуск приложения.
3. `pytest -v` — запуск автотестов.