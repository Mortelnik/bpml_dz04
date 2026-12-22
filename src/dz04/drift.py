from __future__ import annotations

# Имитация продуктового дрифта и расчёт отчётов Evidently по сдвигу распределений
from dataclasses import asdict, dataclass
import os
from pathlib import Path
from typing import Literal

# Отключаем фоновую телеметрию Evidently при запуске в контейнере и тестах
os.environ.setdefault("DO_NOT_TRACK", "1")
os.environ.setdefault("ITERATIVE_DO_NOT_TRACK", "1")

import pandas as pd
from evidently import BinaryClassification, DataDefinition, Dataset, Report
from evidently.presets import ClassificationPreset, DataDriftPreset


# Параметры синтетического дрифта: сдвиг возраста и изменение баланса целевых классов
@dataclass(frozen=True)
class DriftSimulationConfig:
    age_shift_years: int = 5
    mode: Literal["label_flip", "prior_resample"] = "label_flip"
    good_to_bad_flip_fraction: float = 0.50
    resampled_good_share: float = 0.35
    random_state: int = 42


# Результат проверки дрифта по отдельному признаку или таргету
@dataclass(frozen=True)
class ColumnDriftResult:
    column: str
    drift_score: float
    method: str
    threshold: float
    drift_detected: bool
    stattest_pvalue: float | None = None

    def to_dict(self) -> dict[str, float | str | bool | None]:
        return asdict(self)


# Агрегированная сводка по отчёту Evidently (дрифт датасета, статистики колонок и пути к файлам)
@dataclass(frozen=True)
class DriftReportSummary:
    dataset_drift_detected: bool
    drifted_columns_count: int
    drifted_columns_share: float
    drifted_columns: list[str]
    age_drift_detected: bool
    target_drift_detected: bool
    age_mean_reference: float
    age_mean_current: float
    target_good_share_reference: float
    target_good_share_current: float
    column_results: dict[str, ColumnDriftResult]
    evidently_f1: float | None
    html_report_path: str | None = None
    json_report_path: str | None = None

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["column_results"] = {
            col: res.to_dict() for col, res in self.column_results.items()
        }
        return payload


# Имитируем дрифт по условию задания:
# 1) ковариатный сдвиг — прибавляем +5 лет к возрасту заёмщиков (age);
# 2) сдвиг целевой переменной — меняем пропорцию классов good/bad (инверсия части меток или ресемплинг)
def simulate_drift(
    df: pd.DataFrame,
    config: DriftSimulationConfig | None = None,
    target_column: str = "target",
) -> pd.DataFrame:
    cfg = config or DriftSimulationConfig()
    if "age" not in df.columns:
        raise KeyError("В датафрейме отсутствует столбец 'age' для имитации дрифта.")
    if target_column not in df.columns:
        raise KeyError(f"В датафрейме отсутствует целевой столбец '{target_column}'.")

    if cfg.mode == "prior_resample":
        # Ресемплинг с новой априорной долей положительного класса P(Y) при сохранении P(X|Y)
        n_total = len(df)
        n_good = max(1, min(n_total - 1, round(n_total * cfg.resampled_good_share)))
        n_bad = n_total - n_good
        good_pool = df[df[target_column] == 1]
        bad_pool = df[df[target_column] == 0]
        if good_pool.empty or bad_pool.empty:
            raise ValueError("Для режима prior_resample в выборке должны присутствовать оба класса.")
        drifted = pd.concat(
            [
                good_pool.sample(n=n_good, replace=True, random_state=cfg.random_state),
                bad_pool.sample(n=n_bad, replace=True, random_state=cfg.random_state + 1),
            ],
            ignore_index=True,
        )
        drifted = drifted.sample(frac=1.0, random_state=cfg.random_state).reset_index(
            drop=True
        )
    elif cfg.mode == "label_flip":
        # Имитация волны дефолтов: часть ранее одобряемых анкет переходит в класс 'bad' (0)
        drifted = df.copy().reset_index(drop=True)
        good_indices = drifted.index[drifted[target_column] == 1]
        n_flip = round(len(good_indices) * cfg.good_to_bad_flip_fraction)
        if n_flip > 0:
            flipped_idx = (
                pd.Series(good_indices)
                .sample(n=n_flip, random_state=cfg.random_state)
                .tolist()
            )
            drifted.loc[flipped_idx, target_column] = 0
    else:
        raise ValueError(f"Неподдерживаемый режим имитации дрифта: {cfg.mode}")

    drifted["age"] = drifted["age"] + cfg.age_shift_years
    if "class" in drifted.columns:
        drifted["class"] = drifted[target_column].map({1: "good", 0: "bad"})
    return drifted


# Запуск анализа Evidently: используем PSI (порог 0.10 стандартно для кредитного скоринга),
# чтобы избежать ложных срабатываний хи-квадрат на малых категориях в выборке из 300 строк
def run_evidently_drift_analysis(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    numerical_columns: list[str],
    categorical_columns: list[str],
    sensitive_column: str = "sex",
    target_column: str = "target",
    prediction_column: str = "prediction",
    proba_column: str = "prediction_proba",
    psi_threshold: float = 0.10,
    drift_share: float = 0.08,
    html_output_path: Path | None = None,
    json_output_path: Path | None = None,
) -> DriftReportSummary:
    cat_cols = list(dict.fromkeys([*categorical_columns, sensitive_column]))
    eval_cat_cols = [*cat_cols, target_column, prediction_column]
    selected_columns = [*numerical_columns, *eval_cat_cols, proba_column]

    definition = DataDefinition(
        numerical_columns=[*numerical_columns, proba_column],
        categorical_columns=eval_cat_cols,
        classification=[
            BinaryClassification(
                target=target_column,
                prediction_labels=prediction_column,
                prediction_probas=proba_column,
                pos_label=1,
            )
        ],
    )

    ref_ds = Dataset.from_pandas(
        reference_df[selected_columns], data_definition=definition
    )
    cur_ds = Dataset.from_pandas(
        current_df[selected_columns], data_definition=definition
    )

    drift_columns = [*numerical_columns, *cat_cols, target_column]
    report = Report(
        [
            DataDriftPreset(
                columns=drift_columns,
                method="psi",
                threshold=psi_threshold,
                drift_share=drift_share,
            ),
            ClassificationPreset(),
        ],
        include_tests=True,
    )
    snapshot = report.run(current_data=cur_ds, reference_data=ref_ds)

    saved_html: str | None = None
    saved_json: str | None = None
    if html_output_path is not None:
        html_output_path.parent.mkdir(parents=True, exist_ok=True)
        snapshot.save_html(str(html_output_path))
        saved_html = str(html_output_path)
    if json_output_path is not None:
        json_output_path.parent.mkdir(parents=True, exist_ok=True)
        snapshot.save_json(str(json_output_path))
        saved_json = str(json_output_path)

    # Дополнительно считаем классические p-value (тест Колмогорова-Смирнова для age и Z-тест для target/sex)
    stat_columns = [
        col for col in ("age", target_column, sensitive_column) if col in drift_columns
    ]
    stat_snapshot = Report(
        [DataDriftPreset(columns=stat_columns)],
        include_tests=False,
    ).run(current_data=cur_ds, reference_data=ref_ds)
    stat_pvalues: dict[str, float] = {}
    for metric in stat_snapshot.dict().get("metrics", []):
        cfg = metric.get("config", {})
        if cfg.get("type") == "evidently:metric_v2:ValueDrift" and cfg.get("column"):
            stat_pvalues[str(cfg["column"])] = float(metric["value"])

    raw = snapshot.dict()
    failed_columns: set[str] = set()
    dataset_test_failed = False
    for test_item in raw.get("tests", []):
        status_str = str(test_item.get("status", ""))
        params = test_item.get("metric_config", {}).get("params", {})
        col_name = params.get("column")
        metric_type = params.get("type", "")
        if status_str.endswith("FAIL"):
            if col_name:
                failed_columns.add(str(col_name))
            elif metric_type == "evidently:metric_v2:DriftedColumnsCount":
                dataset_test_failed = True

    drifted_count = 0
    drifted_share_val = 0.0
    evidently_f1: float | None = None
    column_results: dict[str, ColumnDriftResult] = {}

    for metric in raw.get("metrics", []):
        cfg = metric.get("config", {})
        m_type = cfg.get("type", "")
        if m_type == "evidently:metric_v2:DriftedColumnsCount":
            val = metric.get("value", {})
            drifted_count = int(round(float(val.get("count", 0.0))))
            drifted_share_val = float(val.get("share", 0.0))
        elif m_type == "evidently:metric_v2:ValueDrift":
            col = str(cfg["column"])
            score = float(metric["value"])
            threshold = float(cfg.get("threshold", psi_threshold))
            method = str(cfg.get("method", "psi"))
            detected = col in failed_columns or (
                score >= threshold if "p_value" not in method else score < threshold
            )
            column_results[col] = ColumnDriftResult(
                column=col,
                drift_score=score,
                method=method,
                threshold=threshold,
                drift_detected=detected,
                stattest_pvalue=stat_pvalues.get(col),
            )
        elif m_type == "evidently:metric_v2:F1Score":
            evidently_f1 = float(metric["value"])

    drifted_columns = [
        col for col, res in column_results.items() if res.drift_detected
    ]
    dataset_drift_detected = dataset_test_failed or (
        drifted_share_val >= drift_share
    )

    return DriftReportSummary(
        dataset_drift_detected=dataset_drift_detected,
        drifted_columns_count=drifted_count,
        drifted_columns_share=drifted_share_val,
        drifted_columns=drifted_columns,
        age_drift_detected=bool(
            column_results.get("age") and column_results["age"].drift_detected
        ),
        target_drift_detected=bool(
            column_results.get(target_column)
            and column_results[target_column].drift_detected
        ),
        age_mean_reference=float(reference_df["age"].mean()),
        age_mean_current=float(current_df["age"].mean()),
        target_good_share_reference=float(reference_df[target_column].mean()),
        target_good_share_current=float(current_df[target_column].mean()),
        column_results=column_results,
        evidently_f1=evidently_f1,
        html_report_path=saved_html,
        json_report_path=saved_json,
    )
