from __future__ import annotations

# Сквозной сценарий системы мониторинга: обучение, имитация дрифта, Evidently, Fairlearn и Prometheus
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Literal

from dz04.data import load_credit_g_dataset
from dz04.drift import (
    DriftReportSummary,
    DriftSimulationConfig,
    run_evidently_drift_analysis,
    simulate_drift,
)
from dz04.fairness import FairnessReport, evaluate_sex_fairness
from dz04.model import (
    ModelMetrics,
    evaluate_classification,
    predict_with_model,
    save_catboost_model,
    train_catboost_model,
)
from dz04.prometheus_export import (
    AlertEvaluationResult,
    BatchMonitoringState,
    DEFAULT_RULES_PATH,
    PrometheusMonitoringExporter,
    create_http_server,
    verify_live_http_scrape,
)


DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parents[2] / "artifacts"


# Собранные результаты всех этапов пайплайна и пути к сохранённым артефактам
@dataclass(frozen=True)
class PipelineArtifacts:
    reference_metrics: ModelMetrics
    clean_metrics: ModelMetrics
    drifted_metrics: ModelMetrics
    clean_drift: DriftReportSummary
    drifted_drift: DriftReportSummary
    clean_fairness: FairnessReport
    drifted_fairness: FairnessReport
    alert_evaluations: dict[str, list[AlertEvaluationResult]]
    exporter: PrometheusMonitoringExporter
    summary_json_path: Path
    metrics_prom_path: Path
    model_path: Path

    def to_summary_dict(self) -> dict[str, object]:
        return {
            "dataset": {
                "name": "credit-g (OpenML v1)",
                "reference_rows": self.reference_metrics.sample_size,
                "current_rows": self.clean_metrics.sample_size,
            },
            "model_quality": {
                "reference": self.reference_metrics.to_dict(),
                "current_clean": self.clean_metrics.to_dict(),
                "current_drifted": self.drifted_metrics.to_dict(),
            },
            "evidently_drift": {
                "clean": self.clean_drift.to_dict(),
                "drifted": self.drifted_drift.to_dict(),
            },
            "sex_fairness": {
                "clean": self.clean_fairness.to_dict(),
                "drifted": self.drifted_fairness.to_dict(),
            },
            "prometheus_alerts": {
                mode: [item.to_dict() for item in alerts]
                for mode, alerts in self.alert_evaluations.items()
            },
            "files": {
                "model_cbm": str(self.model_path),
                "evidently_clean_html": self.clean_drift.html_report_path,
                "evidently_drift_html": self.drifted_drift.html_report_path,
                "prometheus_snapshot": str(self.metrics_prom_path),
                "summary_json": str(self.summary_json_path),
            },
        }


# Запуск всех шести этапов задания с записью отчётов и проверкой HTTP-скрейпа метрик
def run_monitoring_pipeline(
    artifacts_dir: Path | None = None,
    cache_dir: Path | None = None,
    rules_path: Path | None = None,
    drift_config: DriftSimulationConfig | None = None,
    catboost_iterations: int = 400,
    initial_exporter_mode: Literal["clean", "drifted"] = "drifted",
) -> PipelineArtifacts:
    out_dir = Path(artifacts_dir) if artifacts_dir is not None else DEFAULT_ARTIFACTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    # Шаг 1: загружаем датасет credit-g и делим на эталонную (reference) и текущую (current) выборки
    dataset = load_credit_g_dataset(cache_dir=cache_dir)

    # Шаг 2: обучаем классификатор CatBoost и сохраняем модель
    model = train_catboost_model(
        train_df=dataset.reference_df,
        feature_columns=dataset.feature_columns,
        categorical_columns=dataset.categorical_columns,
        target_column=dataset.target_column,
        iterations=catboost_iterations,
    )
    model_path = save_catboost_model(model, out_dir / "catboost_credit_g.cbm")

    # Шаг 3: имитируем дрифт на отложенном батче (+5 лет к age и сдвиг баланса целевых классов)
    drifted_raw_df = simulate_drift(
        dataset.current_df,
        config=drift_config,
        target_column=dataset.target_column,
    )

    ref_scored = predict_with_model(model, dataset.reference_df, dataset.feature_columns)
    clean_scored = predict_with_model(model, dataset.current_df, dataset.feature_columns)
    drifted_scored = predict_with_model(model, drifted_raw_df, dataset.feature_columns)

    reference_metrics = evaluate_classification(ref_scored)
    clean_metrics = evaluate_classification(clean_scored)
    drifted_metrics = evaluate_classification(drifted_scored)

    # Шаг 4: запускаем Evidently на чистом и сдвинутом батчах относительно reference
    clean_drift = run_evidently_drift_analysis(
        reference_df=ref_scored,
        current_df=clean_scored,
        numerical_columns=dataset.numerical_columns,
        categorical_columns=dataset.categorical_columns,
        sensitive_column=dataset.sensitive_column,
        target_column=dataset.target_column,
        html_output_path=out_dir / "evidently_clean_report.html",
        json_output_path=out_dir / "evidently_clean_report.json",
    )
    drifted_drift = run_evidently_drift_analysis(
        reference_df=ref_scored,
        current_df=drifted_scored,
        numerical_columns=dataset.numerical_columns,
        categorical_columns=dataset.categorical_columns,
        sensitive_column=dataset.sensitive_column,
        target_column=dataset.target_column,
        html_output_path=out_dir / "evidently_drift_report.html",
        json_output_path=out_dir / "evidently_drift_report.json",
    )

    # Шаг 5: оцениваем метрики справедливости (fairness) по признаку пола
    clean_fairness = evaluate_sex_fairness(
        clean_scored,
        target_column=dataset.target_column,
        sensitive_column=dataset.sensitive_column,
    )
    drifted_fairness = evaluate_sex_fairness(
        drifted_scored,
        target_column=dataset.target_column,
        sensitive_column=dataset.sensitive_column,
    )

    # Шаг 6: экспортируем F1 и сопутствующие метрики в Prometheus и проверяем срабатывание алертов
    exporter = PrometheusMonitoringExporter(
        reference_metrics=reference_metrics,
        clean_state=BatchMonitoringState(
            metrics=clean_metrics,
            drift=clean_drift,
            fairness=clean_fairness,
        ),
        drifted_state=BatchMonitoringState(
            metrics=drifted_metrics,
            drift=drifted_drift,
            fairness=drifted_fairness,
        ),
        initial_mode=initial_exporter_mode,
    )
    metrics_prom_path = exporter.save_snapshot(out_dir / "metrics.prom")
    alert_evaluations = verify_live_http_scrape(
        exporter, rules_path=rules_path or DEFAULT_RULES_PATH
    )

    summary_json_path = out_dir / "monitoring_summary.json"
    result = PipelineArtifacts(
        reference_metrics=reference_metrics,
        clean_metrics=clean_metrics,
        drifted_metrics=drifted_metrics,
        clean_drift=clean_drift,
        drifted_drift=drifted_drift,
        clean_fairness=clean_fairness,
        drifted_fairness=drifted_fairness,
        alert_evaluations=alert_evaluations,
        exporter=exporter,
        summary_json_path=summary_json_path,
        metrics_prom_path=metrics_prom_path,
        model_path=model_path,
    )
    summary_json_path.write_text(
        json.dumps(result.to_summary_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return result


# Форматирование читаемого консольного отчёта по результатам прогона пайплайна
def format_console_report(artifacts: PipelineArtifacts) -> str:
    age_res = artifacts.drifted_drift.column_results["age"]
    target_res = artifacts.drifted_drift.column_results["target"]
    rule_80_status = (
        "выполняется" if artifacts.clean_fairness.passes_four_fifths_rule else "нарушено"
    )
    lines = [
        "=== Система мониторинга ML-модели (credit-g / CatBoost) ===",
        "",
        f"[01] Датасет credit-g загружен: эталонная выборка = {artifacts.reference_metrics.sample_size}, "
        f"текущая выборка = {artifacts.clean_metrics.sample_size}",
        f"[02] Модель CatBoost обучена: F1 (чистый тест) = {artifacts.clean_metrics.f1:.4f}, "
        f"ROC-AUC={artifacts.clean_metrics.roc_auc:.4f}",
        f"[03] Сымитирован дрифт: средний возраст {artifacts.drifted_drift.age_mean_reference:.2f} -> "
        f"{artifacts.drifted_drift.age_mean_current:.2f} (+5 лет к тестовому батчу), "
        f"доля класса 'good' {artifacts.drifted_drift.target_good_share_reference:.2%} -> "
        f"{artifacts.drifted_drift.target_good_share_current:.2%}",
        f"     Качество на потоке с дрифтом: F1 = {artifacts.drifted_metrics.f1:.4f} "
        f"(Precision={artifacts.drifted_metrics.precision:.4f}, Recall={artifacts.drifted_metrics.recall:.4f})",
        "[04] Проверка дрифта в Evidently:",
        f"     - Чистый батч: дрифт датасета = {artifacts.clean_drift.dataset_drift_detected}, "
        f"смещённые столбцы = {artifacts.clean_drift.drifted_columns}",
        f"     - Батч с дрифтом: дрифт датасета = {artifacts.drifted_drift.dataset_drift_detected}, "
        f"смещённые столбцы = {artifacts.drifted_drift.drifted_columns}",
        f"     - age: PSI={age_res.drift_score:.4f} (KS p-value={age_res.stattest_pvalue:.2e}), "
        f"сдвиг={age_res.drift_detected}",
        f"     - target: PSI={target_res.drift_score:.4f} (Z-test p-value={target_res.stattest_pvalue:.2e}), "
        f"сдвиг={target_res.drift_detected}",
        "[05] Аудит справедливости (fairness) по признаку sex (чистый -> с дрифтом):",
    ]
    for group_name, gm in artifacts.clean_fairness.by_group.items():
        gm_d = artifacts.drifted_fairness.by_group[group_name]
        lines.append(
            f"     - {group_name:<6} (n={gm.count}): selection_rate={gm.selection_rate:.4f} -> "
            f"{gm_d.selection_rate:.4f}, F1={gm.f1:.4f} -> {gm_d.f1:.4f}, TPR={gm.tpr:.4f}"
        )
    lines.extend(
        [
            f"     - Demographic Parity Diff: {artifacts.clean_fairness.demographic_parity_difference:.4f} "
            f"(Disparate Impact Ratio: {artifacts.clean_fairness.demographic_parity_ratio:.4f}, "
            f"правило 80%: {rule_80_status})",
            f"     - Equalized Odds Diff:     {artifacts.clean_fairness.equalized_odds_difference:.4f}, "
            f"Equal Opportunity Diff: {artifacts.clean_fairness.equal_opportunity_difference:.4f}",
            "[06] Экспорт метрик в Prometheus и проверка правил (monitoring/alert_rules.yml):",
        ]
    )
    mode_names = {"clean": "без дрифта", "drifted": "с дрифтом"}
    for mode in ("clean", "drifted"):
        firing = [a.alert for a in artifacts.alert_evaluations[mode] if a.firing]
        lines.append(
            f"     - Режим {mode_names[mode]:<10}: активные алерты = {firing if firing else 'нет (все метрики в норме)'}"
        )
    lines.extend(
        [
            "",
            "Артефакты сохранены:",
            f"  - HTML-отчёт Evidently (дрифт): {artifacts.drifted_drift.html_report_path}",
            f"  - HTML-отчёт Evidently (чистый): {artifacts.clean_drift.html_report_path}",
            f"  - Снимок метрик Prometheus:     {artifacts.metrics_prom_path}",
            f"  - Сводный JSON-отчёт:           {artifacts.summary_json_path}",
        ]
    )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ДЗ 4: Система мониторинга ML-модели (credit-g, CatBoost, Evidently, Fairness, Prometheus)"
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=DEFAULT_ARTIFACTS_DIR,
        help="Директория для сохранения отчётов Evidently, модели и метрик Prometheus",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Оставить запущенным HTTP-сервер Prometheus экспортера (/metrics, /health, /alerts/webhook)",
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Хост для HTTP-сервера Prometheus экспортера (по умолчанию 0.0.0.0)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Порт для HTTP-сервера Prometheus экспортера (по умолчанию 8000)",
    )
    parser.add_argument(
        "--initial-mode",
        choices=("clean", "drifted"),
        default="drifted",
        help="Начальный режим экспортируемых метрик в Prometheus (clean или drifted)",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = build_arg_parser().parse_args(argv)
    artifacts = run_monitoring_pipeline(
        artifacts_dir=args.artifacts_dir,
        initial_exporter_mode=args.initial_mode,
    )
    print(format_console_report(artifacts))

    if args.serve:
        server = create_http_server(
            artifacts.exporter,
            host=args.host,
            port=args.port,
        )
        print(
            f"\nСервис мониторинга запущен: http://{args.host}:{args.port}/ "
            f"(метрики: /metrics, активный режим: {artifacts.exporter.active_mode}). "
            "Нажмите Ctrl+C для остановки."
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nОстановка HTTP-сервера мониторинга...")
        finally:
            server.server_close()
