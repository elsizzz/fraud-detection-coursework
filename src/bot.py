import io
import os
import sys
import pandas as pd
import telebot
from telebot import types

from predictor import FraudPredictor

# Токен берется из переменной окружения BOT_TOKEN (или вставь строкой для локального теста)

    print("Ошибка: задай токен бота в переменной окружения BOT_TOKEN или в src/bot.py")
    sys.exit(1)

bot = telebot.TeleBot(BOT_TOKEN, parse_mode="HTML")
predictor = FraudPredictor()

# Состояния пользователей (для ввода транзакции вручную)
user_states = {}

# Готовые пресеты для быстрой демонстрации
PRESETS = {
    "normal_grocery": {
        "title": "🟢 Обычная покупка (продукты)",
        "data": {
            "amount": 45.0,
            "avg_amount_30d": 60.0,
            "ip_address_risk_score": 0.05,
            "failed_pin_attempts_24h": 0,
            "customer_tenure_days": 850,
            "account_balance": 2400.0,
            "num_transactions_last_1h": 1,
            "distance_from_home_km": 2.5,
            "merchant_category": "grocery",
            "transaction_type": "chip",
            "device_type": "pos_terminal",
            "card_present": 1,
            "is_night": 0,
            "is_foreign_transaction": 0,
        },
    },
    "medium_online": {
        "title": "🟡 Онлайн-покупка (средний риск)",
        "data": {
            "amount": 320.0,
            "avg_amount_30d": 110.0,
            "ip_address_risk_score": 0.45,
            "failed_pin_attempts_24h": 0,
            "customer_tenure_days": 210,
            "account_balance": 1200.0,
            "num_transactions_last_1h": 2,
            "distance_from_home_km": 25.0,
            "merchant_category": "electronics",
            "transaction_type": "online",
            "device_type": "web_desktop",
            "card_present": 0,
            "is_night": 1,
            "is_foreign_transaction": 0,
        },
    },
    "fraud_crypto": {
        "title": "🔴 Фрод: криптобиржа ночью",
        "data": {
            "amount": 1850.0,
            "avg_amount_30d": 80.0,
            "ip_address_risk_score": 0.92,
            "failed_pin_attempts_24h": 2,
            "customer_tenure_days": 15,
            "account_balance": 1900.0,
            "num_transactions_last_1h": 5,
            "distance_from_home_km": 420.0,
            "merchant_category": "crypto_exchange",
            "transaction_type": "online",
            "device_type": "unknown",
            "card_present": 0,
            "is_night": 1,
            "is_foreign_transaction": 1,
        },
    },
    "fraud_transfer": {
        "title": "🔴 Фрод: крупный перевод + ошибки PIN",
        "data": {
            "amount": 2500.0,
            "avg_amount_30d": 95.0,
            "ip_address_risk_score": 0.88,
            "failed_pin_attempts_24h": 3,
            "customer_tenure_days": 30,
            "account_balance": 2600.0,
            "num_transactions_last_1h": 4,
            "distance_from_home_km": 1500.0,
            "merchant_category": "money_transfer",
            "transaction_type": "manual_entry",
            "device_type": "unknown",
            "card_present": 0,
            "is_night": 1,
            "is_foreign_transaction": 1,
        },
    },
}


def main_menu() -> types.ReplyKeyboardMarkup:
    kb = types.ReplyKeyboardMarkup(resize_keyboard=True, row_width=2)
    kb.add(
        types.KeyboardButton("⚡ Пресеты"),
        types.KeyboardButton("🔍 Проверить транзакцию"),
        types.KeyboardButton("📂 Пакетная проверка CSV"),
        types.KeyboardButton("🤖 Сменить модель"),
        types.KeyboardButton("📊 Параметры модели"),
        types.KeyboardButton("❓ Справка"),
    )
    return kb


def validate_and_build(raw: dict) -> dict:
    amount = float(str(raw["amount"]).replace(",", "."))
    if amount <= 0:
        raise ValueError("Сумма операции (amount) должна быть больше 0.")

    avg_amount = float(str(raw["avg_amount_30d"]).replace(",", "."))
    if avg_amount <= 0:
        raise ValueError("Средняя сумма за 30 дней (avg_amount_30d) должна быть больше 0.")

    ip_risk = float(str(raw["ip_address_risk_score"]).replace(",", "."))
    if not (0.0 <= ip_risk <= 1.0):
        raise ValueError("Риск IP-адреса (ip_address_risk_score) должен быть от 0.0 до 1.0.")

    failed_pin = int(raw["failed_pin_attempts_24h"])
    if failed_pin < 0:
        raise ValueError("Неверных попыток PIN (failed_pin_attempts_24h) не может быть меньше 0.")

    tenure = int(raw["customer_tenure_days"])
    if tenure < 0:
        raise ValueError("Стаж клиента (customer_tenure_days) не может быть меньше 0.")

    account_balance = float(str(raw["account_balance"]).replace(",", "."))

    tx_1h = int(raw["num_transactions_last_1h"])
    if tx_1h < 0:
        raise ValueError("Транзакций за час (num_transactions_last_1h) не может быть меньше 0.")

    distance = float(str(raw["distance_from_home_km"]).replace(",", "."))
    if distance < 0:
        raise ValueError("Расстояние от дома (distance_from_home_km) не может быть меньше 0.")

    return {
        "amount": amount,
        "avg_amount_30d": avg_amount,
        "amount_to_avg_ratio": amount / avg_amount,
        "ip_address_risk_score": ip_risk,
        "failed_pin_attempts_24h": failed_pin,
        "customer_tenure_days": tenure,
        "account_balance": account_balance,
        "num_transactions_last_1h": tx_1h,
        "distance_from_home_km": distance,
        "merchant_category": str(raw["merchant_category"]).strip(),
        "transaction_type": str(raw["transaction_type"]).strip(),
        "device_type": str(raw["device_type"]).strip(),
        "card_present": int(raw["card_present"]),
        "is_night": int(raw["is_night"]),
        "is_foreign_transaction": int(raw["is_foreign_transaction"]),
    }


def format_result(res: dict, title: str = "Результат проверки") -> str:
    icon = "🚨" if res["is_fraud"] == 1 else "✅"
    return (
        f"<b>{title}</b>\n\n"
        f"{icon} <b>Вердикт:</b> {res['verdict']}\n"
        f"📈 <b>Вероятность мошенничества:</b> {res['probability'] * 100:.2f}%\n"
        f"🎯 <b>Порог модели:</b> {res['threshold'] * 100:.2f}%\n"
        f"🤖 <b>Модель:</b> {predictor.metadata.get('model_file')} ({predictor.feature_set_name})"
    )


@bot.message_handler(commands=["start"])
def cmd_start(message):
    user_states.pop(message.chat.id, None)
    text = (
        "👋 <b>Система выявления мошеннических транзакций</b>\n\n"
        f"Активная модель: <code>{predictor.metadata.get('model_file')}</code>\n"
        f"Набор признаков: <b>{predictor.feature_set_name}</b> | "
        f"Порог: <b>{predictor.threshold * 100:.2f}%</b>\n\n"
        "Выберите действие в меню ниже:"
    )
    bot.send_message(message.chat.id, text, reply_markup=main_menu())


@bot.message_handler(func=lambda m: m.text == "⚡ Пресеты")
def show_presets(message):
    kb = types.InlineKeyboardMarkup(row_width=1)
    for key, preset in PRESETS.items():
        kb.add(types.InlineKeyboardButton(preset["title"], callback_data=f"preset:{key}"))
    bot.send_message(
        message.chat.id,
        "Выберите готовый сценарий транзакции для мгновенной проверки:",
        reply_markup=kb,
    )


@bot.callback_query_handler(func=lambda call: call.data.startswith("preset:"))
def on_preset_selected(call):
    key = call.data.split(":", 1)[1]
    preset = PRESETS.get(key)
    if not preset:
        bot.answer_callback_query(call.id, "Пресет не найден")
        return

    try:
        tx = validate_and_build(preset["data"])
        res = predictor.predict_single(tx)
        d = preset["data"]
        details = (
            f"Сумма: <b>{d['amount']}</b> (средняя 30д: {d['avg_amount_30d']}) | "
            f"IP-риск: <b>{d['ip_address_risk_score']}</b> | "
            f"PIN-ошибки: <b>{d['failed_pin_attempts_24h']}</b>\n"
            f"Категория: <code>{d['merchant_category']}</code> | "
            f"Тип: <code>{d['transaction_type']}</code> | "
            f"Устройство: <code>{d['device_type']}</code>"
        )
        bot.send_message(
            call.message.chat.id,
            f"{format_result(res, preset['title'])}\n\n{details}",
        )
        bot.answer_callback_query(call.id, "Готово!")
    except Exception as e:
        bot.send_message(call.message.chat.id, f"❌ Ошибка расчета: {e}")


@bot.message_handler(func=lambda m: m.text == "🤖 Сменить модель")
def show_models(message):
    models = predictor.list_available_models()
    kb = types.InlineKeyboardMarkup(row_width=1)
    for idx, item in enumerate(models):
        kb.add(types.InlineKeyboardButton(item["label"], callback_data=f"model:{idx}"))
    bot.send_message(message.chat.id, "Выберите активную модель:", reply_markup=kb)


@bot.callback_query_handler(func=lambda call: call.data.startswith("model:"))
def on_model_selected(call):
    idx = int(call.data.split(":", 1)[1])
    models = predictor.list_available_models()
    if idx < 0 or idx >= len(models):
        bot.answer_callback_query(call.id, "Модель не найдена")
        return

    try:
        chosen = models[idx]
        predictor.load_model(chosen["json_path"])
        bot.edit_message_text(
            f"✅ Активная модель переключена на:\n<b>{chosen['label']}</b>\n"
            f"Порог: <b>{predictor.threshold * 100:.2f}%</b>",
            chat_id=call.message.chat.id,
            message_id=call.message.message_id,
        )
        bot.answer_callback_query(call.id, "Модель загружена")
    except Exception as e:
        bot.send_message(call.message.chat.id, f"❌ Ошибка загрузки модели: {e}")


@bot.message_handler(func=lambda m: m.text == "📊 Параметры модели")
def show_model_info(message):
    meta = predictor.metadata
    params_str = "\n".join(f"• {k}: <code>{v}</code>" for k, v in meta.get("hyperparameters", {}).items())
    metrics_str = "\n".join(f"• {k}: <b>{v}</b>" for k, v in meta.get("metrics", {}).items())
    text = (
        f"<b>Параметры активной модели</b>\n\n"
        f"Файл: <code>{meta.get('model_file')}</code>\n"
        f"Дата создания: {meta.get('created_at')}\n"
        f"Набор признаков: {meta.get('feature_set_name')} ({len(meta.get('features', []))} шт.)\n"
        f"Порог классификации: <b>{meta.get('threshold')}</b>\n\n"
        f"<b>Гиперпараметры:</b>\n{params_str}\n\n"
        f"<b>Метрики на тесте:</b>\n{metrics_str}"
    )
    bot.send_message(message.chat.id, text)


@bot.message_handler(func=lambda m: m.text == "❓ Справка")
def show_help(message):
    text = (
        "<b>Руководство пользователя</b>\n\n"
        "1. <b>⚡ Пресеты</b> — мгновенная проверка заранее подготовленных транзакций.\n"
        "2. <b>🔍 Проверить транзакцию</b> — ручной ввод всех параметров с валидацией.\n"
        "3. <b>📂 Пакетная проверка CSV</b> — отправьте боту CSV-файл в формате исходного "
        "датасета (до 50 000 строк) и получите статистику + размеченный CSV.\n"
        "4. <b>🤖 Сменить модель</b> — переключение между моделями из <code>models/saved_models/</code>.\n"
        "5. <b>📊 Параметры модели</b> — гиперпараметры, порог и метрики из JSON.\n\n"
        "Все проверки автоматически пишутся в <code>logs/predictions.log</code>."
    )
    bot.send_message(message.chat.id, text)


@bot.message_handler(func=lambda m: m.text == "📂 Пакетная проверка CSV")
def ask_csv(message):
    user_states.pop(message.chat.id, None)
    bot.send_message(
        message.chat.id,
        "📎 Просто отправьте мне <b>CSV-файл</b> как документ.\n"
        "Я обработаю до 50 000 строк, выведу статистику и верну размеченный файл "
        "<code>predictions_output.csv</code>.",
    )


@bot.message_handler(content_types=["document"])
def handle_csv_document(message):
    doc = message.document
    if not doc.file_name.lower().endswith(".csv"):
        bot.send_message(message.chat.id, "⚠️ Пожалуйста, отправьте файл в формате <b>.csv</b>.")
        return

    wait_msg = bot.send_message(message.chat.id, "⏳ Загружаю и классифицирую файл...")
    try:
        file_info = bot.get_file(doc.file_id)
        downloaded = bot.download_file(file_info.file_path)
        df = pd.read_csv(io.BytesIO(downloaded), nrows=50_000)

        result_df = predictor.predict_batch(df)
        total = len(result_df)
        fraud_cnt = int(result_df["predicted_is_fraud"].sum())

        out_buf = io.BytesIO()
        result_df.to_csv(out_buf, index=False, encoding="utf-8-sig")
        out_buf.seek(0)
        out_buf.name = "predictions_output.csv"

        bot.delete_message(message.chat.id, wait_msg.message_id)
        bot.send_document(
            message.chat.id,
            out_buf,
            caption=(
                f"✅ <b>Пакетная проверка завершена</b>\n"
                f"Обработано строк: <b>{total}</b>\n"
                f"Выявлено мошеннических: <b>{fraud_cnt}</b> ({fraud_cnt / total * 100:.2f}%)"
            ),
        )
    except Exception as e:
        bot.send_message(message.chat.id, f"❌ Ошибка обработки CSV: {e}")


RU_TO_EN_FIELDS = {
    "сумма операции": "amount",
    "средняя сумма за 30 дней": "avg_amount_30d",
    "риск ip-адреса (0-1)": "ip_address_risk_score",
    "ошибок pin за 24ч": "failed_pin_attempts_24h",
    "стаж клиента (дней)": "customer_tenure_days",
    "баланс счета": "account_balance",
    "транзакций за час": "num_transactions_last_1h",
    "расстояние от дома (км)": "distance_from_home_km",
    "категория продавца": "merchant_category",
    "тип транзакции": "transaction_type",
    "устройство": "device_type",
    "карта предъявлена": "card_present",
    "ночное время": "is_night",
    "зарубежная операция": "is_foreign_transaction",
}

RU_TO_EN_VALUES = {
    # Категории продавца
    "криптобиржа": "crypto_exchange",
    "денежный перевод": "money_transfer",
    "ювелирные изделия": "jewelry",
    "азартные игры": "gambling",
    "электроника": "electronics",
    "интернет-магазин": "online_retail",
    "видеоигры": "gaming",
    "путешествия": "travel",
    "одежда": "clothing",
    "топливо и азс": "fuel",
    "развлечения": "entertainment",
    "рестораны и кафе": "restaurant",
    "продукты питания": "grocery",
    "здоровье и медицина": "health",
    "коммунальные услуги": "utilities",
    # Типы транзакций
    "онлайн-оплата": "online",
    "оплата чипом": "chip",
    "бесконтактная оплата": "contactless",
    "магнитная полоса": "swipe",
    "ручной ввод реквизитов": "manual_entry",
    "снятие в банкомате": "atm_withdrawal",
    # Устройства
    "неизвестное устройство": "unknown",
    "смартфон android": "android",
    "смартфон ios": "ios",
    "веб-браузер (пк)": "web_desktop",
    "веб-браузер (мобильный)": "web_mobile",
    "pos-терминал": "pos_terminal",
    # Флажки
    "да": "1",
    "нет": "0",
}


@bot.message_handler(func=lambda m: m.text == "🔍 Проверить транзакцию")
def ask_single_transaction(message):
    user_states[message.chat.id] = "awaiting_tx"
    template = (
        "Сумма операции = 250.0\n"
        "Средняя сумма за 30 дней = 80.0\n"
        "Риск IP-адреса (0-1) = 0.75\n"
        "Ошибок PIN за 24ч = 1\n"
        "Стаж клиента (дней) = 120\n"
        "Баланс счета = 1500.0\n"
        "Транзакций за час = 2\n"
        "Расстояние от дома (км) = 45.0\n"
        "Категория продавца = Криптобиржа\n"
        "Тип транзакции = Онлайн-оплата\n"
        "Устройство = Неизвестное устройство\n"
        "Карта предъявлена = нет\n"
        "Ночное время = да\n"
        "Зарубежная операция = да"
    )
    bot.send_message(
        message.chat.id,
        "Скопируйте шаблон ниже, измените нужные значения и отправьте мне:\n\n"
        f"<pre>{template}</pre>",
    )


@bot.message_handler(func=lambda m: user_states.get(m.chat.id) == "awaiting_tx")
def handle_manual_transaction(message):
    try:
        raw = {}
        for line in message.text.strip().splitlines():
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            key_clean = k.strip().lower()
            val_clean = v.strip()

            en_key = RU_TO_EN_FIELDS.get(key_clean, k.strip())
            en_val = RU_TO_EN_VALUES.get(val_clean.lower(), val_clean)
            raw[en_key] = en_val

        tx = validate_and_build(raw)
        res = predictor.predict_single(tx)
        user_states.pop(message.chat.id, None)
        bot.send_message(message.chat.id, format_result(res, "Ручная проверка"))
    except KeyError as ke:
        bot.send_message(message.chat.id, f"⚠️ Не хватает параметра: <code>{ke}</code>. Отправьте полный шаблон.")
    except ValueError as ve:
        bot.send_message(message.chat.id, f"⚠️ <b>Ошибка ввода:</b>\n{ve}")
    except Exception as e:
        bot.send_message(message.chat.id, f"❌ Ошибка: {e}")


if __name__ == "__main__":
    print("Telegram-бот запущен...")
    bot.infinity_polling(skip_pending=True)