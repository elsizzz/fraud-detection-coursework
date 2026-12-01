import sys
import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from predictor import FraudPredictor


# Словари
MERCHANT_CATEGORIES = [
    ("Криптобиржа", "crypto_exchange"),
    ("Денежный перевод", "money_transfer"),
    ("Ювелирные изделия", "jewelry"),
    ("Азартные игры", "gambling"),
    ("Электроника", "electronics"),
    ("Интернет-магазин", "online_retail"),
    ("Видеоигры", "gaming"),
    ("Путешествия", "travel"),
    ("Одежда", "clothing"),
    ("Топливо и АЗС", "fuel"),
    ("Развлечения", "entertainment"),
    ("Рестораны и кафе", "restaurant"),
    ("Продукты питания", "grocery"),
    ("Здоровье и медицина", "health"),
    ("Коммунальные услуги", "utilities"),
]

TRANSACTION_TYPES = [
    ("Онлайн-оплата", "online"),
    ("Оплата чипом", "chip"),
    ("Бесконтактная оплата", "contactless"),
    ("Магнитная полоса", "swipe"),
    ("Ручной ввод реквизитов", "manual_entry"),
    ("Снятие в банкомате", "atm_withdrawal"),
]

DEVICE_TYPES = [
    ("Неизвестное устройство", "unknown"),
    ("Смартфон Android", "android"),
    ("Смартфон iOS", "ios"),
    ("Веб-браузер (ПК)", "web_desktop"),
    ("Веб-браузер (мобильный)", "web_mobile"),
    ("POS-терминал", "pos_terminal"),
]


class FraudDetectionApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Классификация мошеннических финансовых операций")
        self.resize(880, 720)
        self.setMinimumSize(780, 680)

        try:
            self.predictor = FraudPredictor()
        except Exception as e:
            QMessageBox.critical(self, "Ошибка загрузки модели", str(e))
            sys.exit(1)

        self._apply_styles()
        self._build_ui()

    def _apply_styles(self):
        self.setStyleSheet("""
            QMainWindow {
                background-color: #f5f7fa;
            }
            QLabel#HeaderTitle {
                font-size: 18px;
                font-weight: bold;
                color: #1f2937;
            }
            QLabel#HeaderSub {
                font-size: 12px;
                color: #6b7280;
            }
            QLineEdit {
                padding: 4px 10px;
                min-height: 28px;
                border: 1px solid #cbd5e1;
                border-radius: 6px;
                background-color: #ffffff;
            }
            QLineEdit:focus, QComboBox:focus {
                border: 1px solid #2563eb;
            }
            QPushButton {
                background-color: #2563eb;
                color: white;
                font-size: 13px;
                font-weight: bold;
                padding: 9px 18px;
                border: none;
                border-radius: 6px;
            }
            QPushButton:hover {
                background-color: #1d4ed8;
            }
            QPushButton:pressed {
                background-color: #1e40af;
            }
            QFrame#ResultBox {
                background-color: #ffffff;
                border: 1px solid #e2e8f0;
                border-radius: 8px;
                padding: 12px;
            }
            QTextEdit {
                background-color: #ffffff;
                border: 1px solid #cbd5e1;
                border-radius: 6px;
                font-family: Consolas, monospace;
                font-size: 12px;
            }
            QPushButton#HelpBtn {
                background-color: #64748b;
            }
            QPushButton#HelpBtn:hover {
                background-color: #475569;
            }
        """)

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(16, 14, 16, 14)
        main_layout.setSpacing(10)

        # Заголовок
        title_label = QLabel("Система выявления мошеннических транзакций")
        title_label.setObjectName("HeaderTitle")
        main_layout.addWidget(title_label)

        # Панель выбора модели из models/saved_models/
        model_bar = QHBoxLayout()
        model_bar.addWidget(QLabel("Активная модель:"))

        self.model_combo = QComboBox()
        self.model_combo.setMinimumWidth(380)
        for item in self.predictor.list_available_models():
            self.model_combo.addItem(item["label"], userData=item["json_path"])
        # Выбираем последнюю (текущую загруженную)
        self.model_combo.setCurrentIndex(self.model_combo.count() - 1)
        self.model_combo.currentIndexChanged.connect(self._on_model_changed)
        model_bar.addWidget(self.model_combo)

        btn_info = QPushButton("Параметры модели")
        btn_info.clicked.connect(self._show_model_info)
        model_bar.addWidget(btn_info)
        model_bar.addStretch()
        main_layout.addLayout(model_bar)

    

        btn_help = QPushButton("Справка")
        btn_help.setObjectName("HelpBtn")
        btn_help.clicked.connect(self._show_help)
        model_bar.addWidget(btn_help)

        model_bar.addStretch()
        main_layout.addLayout(model_bar)

        self.sub_label = QLabel()
        self.sub_label.setObjectName("HeaderSub")
        self._update_status_label()
        main_layout.addWidget(self.sub_label)

        # Вкладки
        tabs = QTabWidget()
        tabs.addTab(self._create_single_tab(), "Проверка одной транзакции")
        tabs.addTab(self._create_batch_tab(), "Пакетная проверка CSV")
        main_layout.addWidget(tabs)

    def _update_status_label(self):
        metrics = self.predictor.metadata.get("metrics", {})
        self.sub_label.setText(
            f"Набор признаков: {self.predictor.feature_set_name}  |  "
            f"Порог: {self.predictor.threshold * 100:.2f}%  |  "
            f"ROC-AUC: {metrics.get('ROC-AUC', '-')}  |  "
            f"PR-AUC: {metrics.get('PR-AUC', '-')}  |  "
            f"F1: {metrics.get('F1', '-')}"
        )

    def _on_model_changed(self):
        json_path = self.model_combo.currentData()
        if not json_path:
            return
        try:
            self.predictor.load_model(json_path)
            self._update_status_label()
        except Exception as e:
            QMessageBox.critical(self, "Ошибка загрузки модели", str(e))

    def _show_model_info(self):
        meta = self.predictor.metadata
        params_str = "\n".join(f"  • {k}: {v}" for k, v in meta.get("hyperparameters", {}).items())
        metrics_str = "\n".join(f"  • {k}: {v}" for k, v in meta.get("metrics", {}).items())
        text = (
            f"Файл модели: {meta.get('model_file')}\n"
            f"Дата создания: {meta.get('created_at')}\n"
            f"Набор признаков: {meta.get('feature_set_name')} ({len(meta.get('features', []))} шт.)\n"
            f"Порог классификации: {meta.get('threshold')}\n\n"
            f"Гиперпараметры:\n{params_str}\n\n"
            f"Метрики на тесте:\n{metrics_str}"
        )
        QMessageBox.information(self, "Параметры выбранной модели", text)

    def _show_help(self):
        help_text = (
            "Руководство пользователя\n\n"
            "1. Выбор активной модели:\n"
            "   В выпадающем списке сверху можно переключаться между обученными "
            "моделями из папки models/saved_models/. Кнопка «Параметры модели» "
            "показывает гиперпараметры, порог и метрики из JSON-файла.\n\n"
            "2. Проверка одной транзакции:\n"
            "   • Заполните числовые параметры операции.\n"
            "   • Средняя сумма за 30 дней должна быть больше 0.\n"
            "   • Оценка риска IP-адреса задается в диапазоне от 0.0 до 1.0.\n"
            "   • Выберите категорию продавца, тип транзакции, устройство и флажки.\n"
            "   • Нажмите «Проверить транзакцию» — система рассчитает вероятность "
            "мошенничества и сравнит ее с оптимальным порогом модели.\n\n"
            "3. Пакетная проверка CSV:\n"
            "   Перейдите на вторую вкладку, выберите CSV-файл в формате исходного "
            "датасета и сохраните итоговый файл с добавленными столбцами "
            "fraud_probability и predicted_is_fraud.\n\n"
            "4. Журнал работы:\n"
            "   Все проверки автоматически записываются в файл logs/predictions.log."
        )
        QMessageBox.information(self, "Справка", help_text)

    def _create_single_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(14)

        # Сетка числовых полей
        grid = QGridLayout()
        grid.setHorizontalSpacing(20)
        grid.setVerticalSpacing(8)

        self.entries = {}
        numeric_fields = [
            ("Сумма операции", "amount", "250.0"),
            ("Средняя сумма за 30 дней", "avg_amount_30d", "80.0"),
            ("Оценка риска IP-адреса (от 0.0 до 1.0)", "ip_address_risk_score", "0.75"),
            ("Неверных попыток ввода PIN за 24 ч", "failed_pin_attempts_24h", "1"),
            ("Стаж клиента (дней)", "customer_tenure_days", "120"),
            ("Баланс счета", "account_balance", "1500.0"),
            ("Количество транзакций за последний час", "num_transactions_last_1h", "2"),
            ("Расстояние от дома (км)", "distance_from_home_km", "45.0"),
        ]

        for i, (label_text, key, default_val) in enumerate(numeric_fields):
            row, col = divmod(i, 2)
            lbl = QLabel(label_text)
            edit = QLineEdit(default_val)
            grid.addWidget(lbl, row * 2, col)
            grid.addWidget(edit, row * 2 + 1, col)
            self.entries[key] = edit

        layout.addLayout(grid)

        # Выпадающие списки
        combos_layout = QHBoxLayout()
        combos_layout.setSpacing(14)

        self.combos = {}
        combo_specs = [
            ("Категория продавца", "merchant_category", MERCHANT_CATEGORIES),
            ("Тип транзакции", "transaction_type", TRANSACTION_TYPES),
            ("Устройство", "device_type", DEVICE_TYPES),
        ]

        for label_text, key, items in combo_specs:
            box = QVBoxLayout()
            box.setSpacing(4)
            box.addWidget(QLabel(label_text))
            cb = QComboBox()
            for ru_name, en_key in items:
                cb.addItem(ru_name, userData=en_key)
            box.addWidget(cb)
            combos_layout.addLayout(box)
            self.combos[key] = cb

        layout.addLayout(combos_layout)

        # Флажки
        flags_layout = QHBoxLayout()
        flags_layout.setSpacing(20)

        self.cb_card_present = QCheckBox("Карта физически предъявлена")
        self.cb_is_night = QCheckBox("Ночное время")
        self.cb_is_night.setChecked(True)
        self.cb_is_foreign = QCheckBox("Зарубежная операция")
        self.cb_is_foreign.setChecked(True)

        flags_layout.addWidget(self.cb_card_present)
        flags_layout.addWidget(self.cb_is_night)
        flags_layout.addWidget(self.cb_is_foreign)
        flags_layout.addStretch()
        layout.addLayout(flags_layout)

        # Кнопка проверки
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        btn_check = QPushButton("Проверить транзакцию")
        btn_check.setMinimumWidth(220)
        btn_check.clicked.connect(self._on_predict_single)
        btn_row.addWidget(btn_check)
        btn_row.addStretch()
        layout.addLayout(btn_row)

        # Блок результата
        result_frame = QFrame()
        result_frame.setObjectName("ResultBox")
        res_layout = QVBoxLayout(result_frame)

        self.result_label = QLabel("Введите параметры и нажмите «Проверить транзакцию»")
        self.result_label.setAlignment(Qt.AlignCenter)
        self.result_label.setStyleSheet("font-size: 14px; font-weight: bold; color: #374151;")
        res_layout.addWidget(self.result_label)

        layout.addWidget(result_frame)
        layout.addStretch()
        return tab

    def _on_predict_single(self):
        try:
            amount = float(self.entries["amount"].text().replace(",", "."))
            if amount <= 0:
                raise ValueError("Сумма операции должна быть больше 0.")

            avg_amount = float(self.entries["avg_amount_30d"].text().replace(",", "."))
            if avg_amount <= 0:
                raise ValueError("Средняя сумма за 30 дней должна быть больше 0.")

            ip_risk = float(self.entries["ip_address_risk_score"].text().replace(",", "."))
            if not (0.0 <= ip_risk <= 1.0):
                raise ValueError("Оценка риска IP-адреса должна быть в диапазоне от 0.0 до 1.0.")

            failed_pin = int(self.entries["failed_pin_attempts_24h"].text())
            if failed_pin < 0:
                raise ValueError("Количество неверных попыток ввода PIN не может быть отрицательным.")

            tenure = int(self.entries["customer_tenure_days"].text())
            if tenure < 0:
                raise ValueError("Стаж клиента не может быть отрицательным.")

            account_balance = float(self.entries["account_balance"].text().replace(",", "."))

            tx_1h = int(self.entries["num_transactions_last_1h"].text())
            if tx_1h < 0:
                raise ValueError("Количество транзакций за последний час не может быть отрицательным.")

            distance = float(self.entries["distance_from_home_km"].text().replace(",", "."))
            if distance < 0:
                raise ValueError("Расстояние от дома не может быть отрицательным.")

            transaction = {
                "amount": amount,
                "avg_amount_30d": avg_amount,
                "amount_to_avg_ratio": amount / avg_amount,
                "ip_address_risk_score": ip_risk,
                "failed_pin_attempts_24h": failed_pin,
                "customer_tenure_days": tenure,
                "account_balance": account_balance,
                "num_transactions_last_1h": tx_1h,
                "distance_from_home_km": distance,
                "merchant_category": self.combos["merchant_category"].currentData(),
                "transaction_type": self.combos["transaction_type"].currentData(),
                "device_type": self.combos["device_type"].currentData(),
                "card_present": int(self.cb_card_present.isChecked()),
                "is_night": int(self.cb_is_night.isChecked()),
                "is_foreign_transaction": int(self.cb_is_foreign.isChecked()),
            }

            res = self.predictor.predict_single(transaction)
            color = "#dc2626" if res["is_fraud"] == 1 else "#16a34a"
            self.result_label.setStyleSheet(f"font-size: 14px; font-weight: bold; color: {color};")
            self.result_label.setText(
                f"Вердикт: {res['verdict']}\n"
                f"Вероятность мошенничества: {res['probability'] * 100:.2f}% "
                f"(порог: {res['threshold'] * 100:.2f}%)"
            )
        except ValueError as ve:
            QMessageBox.warning(
                self, "Ошибка ввода", f"Проверьте корректность числовых полей:\n{ve}"
            )
        except Exception as e:
            QMessageBox.critical(self, "Ошибка", str(e))

    def _create_batch_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        info = QLabel(
            "Выберите CSV-файл с транзакциями (в формате исходного датасета) для массовой проверки:"
        )
        info.setWordWrap(True)
        layout.addWidget(info)

        btn_batch = QPushButton("Выбрать CSV и выполнить классификацию")
        btn_batch.setMaximumWidth(320)
        btn_batch.clicked.connect(self._on_predict_batch)
        layout.addWidget(btn_batch)

        self.batch_log = QTextEdit()
        self.batch_log.setReadOnly(True)
        self.batch_log.setPlaceholderText("Здесь будет отображаться журнал пакетной обработки...")
        layout.addWidget(self.batch_log)

        return tab

    def _on_predict_batch(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Выберите CSV-файл", "", "Файлы CSV (*.csv)"
        )
        if not file_path:
            return

        try:
            self.batch_log.append(f"Загрузка файла: {file_path}...")
            QApplication.processEvents()

            df = pd.read_csv(file_path, nrows=50_000)
            result_df = self.predictor.predict_batch(df)

            total = len(result_df)
            fraud_cnt = int(result_df["predicted_is_fraud"].sum())
            self.batch_log.append(
                f"Обработано строк: {total} | Выявлено мошеннических: {fraud_cnt} "
                f"({fraud_cnt / total * 100:.2f}%)"
            )

            save_path, _ = QFileDialog.getSaveFileName(
                self,
                "Сохранить результаты классификации",
                "predictions_output.csv",
                "Файлы CSV (*.csv)",
            )
            if save_path:
                result_df.to_csv(save_path, index=False, encoding="utf-8-sig")
                self.batch_log.append(f"Результаты сохранены в: {save_path}\n")
                QMessageBox.information(self, "Готово", f"Файл успешно сохранен:\n{save_path}")
        except Exception as e:
            QMessageBox.critical(self, "Ошибка обработки файла", str(e))


def main():
    app = QApplication(sys.argv)
    window = FraudDetectionApp()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()