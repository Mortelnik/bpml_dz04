# Система мониторинга модели кредитного скоринга (`credit-g`)

Реализация контура мониторинга качества, дрифта данных и справедливости (fairness) для модели кредитного скоринга на датасете OpenML `credit-g`. В качестве базового классификатора используется `CatBoostClassifier`, диагностика сдвигов построена на `Evidently`, аудит демографического паритета — на `Fairlearn`, а сбор эксплуатационных метрик и оповещений — на связке `Prometheus` + `Alertmanager`.

## Архитектура и инженерные решения по этапам

1. **Подготовка данных (`src/dz04/data.py`)**
   - Датасет `credit-g` (версия 1, 1000 анкет, 20 признаков) загружается через `fetch_openml` с локальным кешированием в `data/openml_cache/`, чтобы повторные запуски и тесты не зависели от сети.
   - В исходной таблице OpenML нет отдельного столбца `sex`: пол заёмщика склеен с семейным положением в признаке `personal_status` (`male single`, `female div/dep/mar`, `male mar/wid`, `male div/sep`). При загрузке первый токен выносится в отдельный чувствительный атрибут `sex` (`male` / `female`) с валидацией допустимых значений.
   - Выборка стратифицированно делится в пропорции `70/30` на эталонную `reference` (`700` анкет, обучение и базовый профиль распределений) и отложенную `current` (`300` анкет, имитация продуктового батча).

2. **Обучение модели (`src/dz04/model.py`)**
   - Обучается `CatBoostClassifier` (`400` деревьев, `depth=6`, `learning_rate=0.05`) с нативной передачей 13 категориальных признаков. Артефакт модели сохраняется в `artifacts/catboost_credit_g.cbm`.
   - На чистой отложенной выборке (`clean`) модель показывает `F1 = 0.8333`, `Precision = 0.7906`, `Recall = 0.8810`, `ROC-AUC = 0.7821`.

3. **Имитация дрифта (`src/dz04/drift.py`)**
   - На тестовом батче моделируются два одновременных сдвига:
     - ковариатный сдвиг возраста: `age + 5` лет (средний возраст смещается с `35.88` до `40.88` лет);
     - изменение распределения целевых классов: доля кредитоспособных заёмщиков (`good`) снижается с `70.0%` до `35.0%` (реализованы режимы `label_flip` и `prior_resample`).
   - На фоне роста доли дефолтов модель продолжает выдавать высокий процент одобрений (`Recall = 0.8762`), из-за чего `Precision` падает до `0.3915`, а итоговый `F1` проседает с `0.8333` до `0.5412`.

4. **Детекция дрифта в Evidently (`src/dz04/drift.py`)**
   - На батчах по `300` наблюдений классический критерий хи-квадрат склонен к ложным срабатываниям на редких категориях, поэтому в качестве основного критерия в `DataDriftPreset` выбран индекс стабильности популяции **PSI** с принятым в скоринге порогом `0.10` (и порогом доли смещённых колонок `0.08`). Дополнительно для ключевых колонок считаются `p-value` двухвыборочного критерия Колмогорова–Смирнова (`age`) и Z-теста долей (`target`, `sex`).
   - На чистом батче (`clean`) ложных срабатываний нет (`dataset_drift = False`, смещённых признаков `0` из `22`).
   - На батче со сдвигом (`drifted`) `Evidently` фиксирует дрифт датасета и выделяет ровно две изменённые колонки:
     - `age`: `PSI = 0.5645`, `KS p-value = 1.13e-10`;
     - `target`: `PSI = 0.5132`, `Z-test p-value < 1e-15`.
   - Полные HTML- и JSON-отчёты сохраняются в `artifacts/evidently_clean_report.html` и `artifacts/evidently_drift_report.html`.

5. **Оценка справедливости по признаку `sex` (`src/dz04/fairness.py`)**
   - Через `fairlearn.metrics.MetricFrame` рассчитываются групповые метрики для `female` (`n = 96`) и `male` (`n = 204`): `selection_rate`, `Accuracy`, `F1`, `Precision`, `TPR`, `FPR`.
   - На чистом тесте расхождение доли одобрений между группами минимально: `Demographic Parity Difference = 0.0135`, `Disparate Impact Ratio = 0.9828` (правило четырёх пятых `>= 0.80` уверенно выполняется), `Equalized Odds Difference = 0.0463`, `Equal Opportunity Difference = 0.0340`.

6. **Экспорт метрик в Prometheus и правила алертов (`src/dz04/prometheus_export.py`, `monitoring/`)**
   - HTTP-сервис отдаёт метрики в текстовом формате Prometheus на `/metrics` (с русскоязычными `# HELP`-описаниями), JSON-статус на `/health` и русскоязычную панель оперативного мониторинга на `/` с кнопками переключения режима `clean` / `drifted`.
   - В `monitoring/alert_rules.yml` настроены три правила с корректной подстановкой численных значений через `{{ printf "%.4f" $value }}`:
     - `CreditModelLowF1Score`: `credit_model_current_f1_score < 0.75` (`severity: critical`, выдержка `1m`);
     - `CreditModelDataDriftDetected`: `credit_data_drift_detected == 1` (`severity: warning`, выдержка `1m`);
     - `CreditModelFairnessViolation`: `credit_fairness_disparate_impact_ratio < 0.80` (`severity: warning`, выдержка `2m`).
   - Уведомления из `Alertmanager` маршрутизируются на встроенный приёмник `POST /alerts/webhook` внутри сервиса мониторинга.

## Сводка результатов эксперимента

| Показатель | Чистый поток (`clean`, n=300) | Поток с дрифтом (`drifted`, n=300) |
| --- | --- | --- |
| Средний возраст (`age`), лет | `35.88` (эталон: `35.40`) | `40.88` (`+5` лет) |
| Доля класса `good` | `70.00%` | `35.00%` |
| `F1` / `Precision` / `Recall` | `0.8333` / `0.7906` / `0.8810` | `0.5412` / `0.3915` / `0.8762` |
| `ROC-AUC` | `0.7821` | `0.6483` |
| Дрифт в `Evidently` (`PSI >= 0.10`) | `False` (`[]`) | `True` (`['age', 'target']`) |
| `Disparate Impact` по `sex` | `0.9828` (норма `>= 0.80`) | `0.9767` (норма `>= 0.80`) |
| Активные алерты `Prometheus` | Нет | `CreditModelLowF1Score`, `CreditModelDataDriftDetected` |

## Структура проекта

```text
.
├── Dockerfile
├── docker-compose.yml
├── monitoring/
│   ├── alert_rules.yml        # Правила алертов Prometheus (F1 < 0.75, Drift, Fairness)
│   ├── alertmanager.yml       # Маршрутизация уведомлений в webhook сервиса
│   └── prometheus.yml         # Конфигурация скрейпа /metrics и подключения правил
├── src/dz04/
│   ├── data.py                # Загрузка credit-g и выделение признака sex
│   ├── model.py               # Обучение и оценка CatBoostClassifier
│   ├── drift.py               # Имитация сдвига данных и генерация отчётов Evidently
│   ├── fairness.py            # Метрики справедливости Fairlearn по sex
│   ├── prometheus_export.py   # Экспортер /metrics, веб-панель мониторинга и проверка правил
│   └── pipeline.py            # Сквозной запуск пайплайна и CLI
└── tests/
    └── test_monitoring_pipeline.py
```

## Локальный запуск (`uv`)

Установка окружения и разовый прогон всех шести этапов (с генерацией артефактов в `artifacts/` и самопроверкой HTTP-скрейпа):

```powershell
uv sync
uv run dz04
```

Запуск HTTP-сервиса мониторинга на порту `8000`:

```powershell
uv run dz04 --serve --port 8000 --initial-mode drifted
```

Маршруты сервиса:

- `GET http://localhost:8000/` — веб-панель мониторинга на русском языке (сводка метрик, статус правил и кнопки переключения режима `clean` / `drifted`)
- `GET http://localhost:8000/metrics` — экспозиция метрик для Prometheus
- `GET http://localhost:8000/health` — JSON-статус сервиса с отрендеренными текстами сработавших алертов
- `POST http://localhost:8000/mode/clean` и `POST http://localhost:8000/mode/drifted` — программное переключение режима потока
- `GET / POST http://localhost:8000/alerts/webhook` — приёмник и журнал уведомлений от Alertmanager

Запуск тестов:

```powershell
uv run pytest -v
```

## Запуск в Docker Compose (`Prometheus + Alertmanager`)

```powershell
docker compose up -d --build
```

- Веб-панель мониторинга модели: `http://localhost:8000/`
- Интерфейс Prometheus (вкладка **Alerts**): `http://localhost:9090/alerts`
- Alertmanager UI: `http://localhost:9093`

На веб-панели `http://localhost:8000/` условия правил проверяются мгновенно при обращении, а в самом `Prometheus` алерты `CreditModelLowF1Score` и `CreditModelDataDriftDetected` переходят из `Pending` в `Firing` после выдержки `for: 1m`, подставляя фактическое значение `F1` с точностью до четырёх знаков.
