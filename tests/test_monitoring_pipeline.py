from __future__ import annotations

# Интеграционные и модульные тесты всех шести этапов системы мониторинга
from collections.abc import Iterator
import json
from pathlib import Path
import tempfile
import threading
import urllib.request

import pytest
import yaml

from dz04.data import CreditDatasetBundle, extract_sex_from_personal_status, load_credit_g_dataset
from dz04.drift import DriftSimulationConfig, simulate_drift
from dz04.pipeline import PipelineArtifacts, run_monitoring_pipeline
from dz04.prometheus_export import _render_alert_annotation, create_http_server


PROJECT_ROOT = Path(__file__).resolve().parents[1]


# Загружаем датасет один раз на тестовый модуль, используя локальный кеш OpenML
@pytest.fixture(scope="module")
def credit_dataset() -> CreditDatasetBundle:
    return load_credit_g_dataset()


# Сквозной прогон пайплайна во временную директорию артефактов
@pytest.fixture(scope="module")
def pipeline_run() -> Iterator[PipelineArtifacts]:
    with tempfile.TemporaryDirectory(prefix="dz04_test_") as tmp_dir:
        yield run_monitoring_pipeline(
            artifacts_dir=Path(tmp_dir),
            catboost_iterations=250,
            initial_exporter_mode="drifted",
        )


# Шаг 1: проверка структуры credit-g, стратификации 70/30 и выделения пола из personal_status
def test_step01_credit_g_dataset_and_sex_extraction(
    credit_dataset: CreditDatasetBundle,
) -> None:
    assert len(credit_dataset.full_df) == 1000
    assert len(credit_dataset.feature_columns) == 20
    assert len(credit_dataset.reference_df) == 700
    assert len(credit_dataset.current_df) == 300
    assert set(credit_dataset.full_df["sex"].unique()) == {"male", "female"}
    assert set(credit_dataset.full_df["target"].unique()) == {0, 1}
    assert pytest.approx(credit_dataset.reference_df["target"].mean(), abs=0.01) == 0.70
    assert pytest.approx(credit_dataset.current_df["target"].mean(), abs=0.01) == 0.70

    with pytest.raises(ValueError, match="Неожиданные значения"):
        extract_sex_from_personal_status(credit_dataset.full_df["class"])


# Шаг 2: проверка качества CatBoost на чистой отложенной выборке и сохранения .cbm
def test_step02_catboost_quality_on_clean_holdout(
    pipeline_run: PipelineArtifacts,
) -> None:
    assert pipeline_run.clean_metrics.f1 >= 0.78
    assert pipeline_run.clean_metrics.roc_auc >= 0.72
    assert pipeline_run.model_path.exists()
    assert pipeline_run.model_path.stat().st_size > 10_000


# Шаг 3: проверка обоих режимов имитации дрифта (инверсия части меток и ресемплинг классов)
def test_step03_drift_simulation_modes(credit_dataset: CreditDatasetBundle) -> None:
    base_df = credit_dataset.current_df

    drifted_flip = simulate_drift(
        base_df,
        DriftSimulationConfig(
            age_shift_years=5,
            mode="label_flip",
            good_to_bad_flip_fraction=0.50,
        ),
    )
    assert (drifted_flip["age"].to_numpy() - base_df["age"].to_numpy() == 5).all()
    assert drifted_flip["target"].mean() == pytest.approx(0.35, abs=0.02)
    assert set(drifted_flip.loc[drifted_flip["target"] == 0, "class"].unique()) == {"bad"}

    drifted_resample = simulate_drift(
        base_df,
        DriftSimulationConfig(
            age_shift_years=5,
            mode="prior_resample",
            resampled_good_share=0.35,
        ),
    )
    assert len(drifted_resample) == len(base_df)
    assert drifted_resample["age"].mean() > base_df["age"].mean() + 3.0
    assert drifted_resample["target"].mean() == pytest.approx(0.35, abs=0.01)


# Шаг 4: Evidently не должен шуметь на чистом сплите и обязан находить сдвиг в age и target
def test_step04_evidently_detects_age_and_target_drift(
    pipeline_run: PipelineArtifacts,
) -> None:
    assert pipeline_run.clean_drift.dataset_drift_detected is False
    assert pipeline_run.clean_drift.age_drift_detected is False
    assert pipeline_run.clean_drift.target_drift_detected is False

    assert pipeline_run.drifted_drift.dataset_drift_detected is True
    assert pipeline_run.drifted_drift.age_drift_detected is True
    assert pipeline_run.drifted_drift.target_drift_detected is True
    assert "age" in pipeline_run.drifted_drift.drifted_columns
    assert "target" in pipeline_run.drifted_drift.drifted_columns

    age_col_drift = pipeline_run.drifted_drift.column_results["age"]
    target_col_drift = pipeline_run.drifted_drift.column_results["target"]
    assert age_col_drift.drift_score > 0.10
    assert age_col_drift.stattest_pvalue is not None and age_col_drift.stattest_pvalue < 1e-5
    assert target_col_drift.drift_score > 0.10
    assert target_col_drift.stattest_pvalue is not None and target_col_drift.stattest_pvalue < 1e-5

    assert pipeline_run.drifted_drift.html_report_path is not None
    assert Path(pipeline_run.drifted_drift.html_report_path).exists()


# Шаг 5: проверка расчёта групповых метрик Fairlearn по признаку sex
def test_step05_sex_fairness_metrics(pipeline_run: PipelineArtifacts) -> None:
    fairness = pipeline_run.clean_fairness
    assert fairness.sensitive_attribute == "sex"
    assert set(fairness.by_group.keys()) == {"female", "male"}
    total_count = sum(g.count for g in fairness.by_group.values())
    assert total_count == 300
    assert 0.0 <= fairness.demographic_parity_difference <= 1.0
    assert fairness.demographic_parity_ratio > 0.0
    assert 0.0 <= fairness.equalized_odds_difference <= 1.0


# Шаг 6: проверка YAML-конфигов, подстановки шаблонов $value, страницы мониторинга и вебхука
def test_step06_prometheus_exporter_http_and_alerts(
    pipeline_run: PipelineArtifacts,
) -> None:
    # Проверяем оба варианта шаблонов Go text/template для аннотаций Prometheus
    assert _render_alert_annotation('F1={{ printf "%.4f" $value }}', 0.541176) == "F1=0.5412"
    assert _render_alert_annotation('F1={{ $value | printf "%.4f" }}', 0.541176) == "F1=0.5412"
    assert _render_alert_annotation("Флаг={{ $value }}", 1.0) == "Флаг=1"

    clean_firing = [a.alert for a in pipeline_run.alert_evaluations["clean"] if a.firing]
    drifted_firing = [a.alert for a in pipeline_run.alert_evaluations["drifted"] if a.firing]

    assert "CreditModelLowF1Score" not in clean_firing
    assert "CreditModelDataDriftDetected" not in clean_firing
    assert "CreditModelLowF1Score" in drifted_firing
    assert "CreditModelDataDriftDetected" in drifted_firing
    assert pipeline_run.drifted_metrics.f1 < 0.75

    # Проверяем согласованность конфигураций Prometheus и Alertmanager
    prom_cfg = yaml.safe_load(
        (PROJECT_ROOT / "monitoring" / "prometheus.yml").read_text(encoding="utf-8")
    )
    assert "alert_rules.yml" in prom_cfg["rule_files"]
    assert prom_cfg["scrape_configs"][0]["metrics_path"] == "/metrics"

    am_cfg = yaml.safe_load(
        (PROJECT_ROOT / "monitoring" / "alertmanager.yml").read_text(encoding="utf-8")
    )
    webhook_url = am_cfg["receivers"][0]["webhook_configs"][0]["url"]
    assert webhook_url.endswith("/alerts/webhook")

    # Проверяем живые HTTP-маршруты /, /health, переключение режима и приёмник вебхуков
    server = create_http_server(pipeline_run.exporter, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        pipeline_run.exporter.set_mode("drifted")
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
            health = json.loads(resp.read().decode("utf-8"))
        assert health["status"] == "ok"
        assert "CreditModelLowF1Score" in health["firing_alerts"]
        details = {alert["alert"]: alert for alert in health["active_alert_details"]}
        f1_alert = details["CreditModelLowF1Score"]
        assert f1_alert["summary"] == "F1 модели CatBoost опустился ниже порога 0.75"
        assert (
            f"Текущее значение F1 составляет {pipeline_run.drifted_metrics.f1:.4f}"
            in f1_alert["description"]
        )
        assert "{{" not in f1_alert["description"]

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
            assert resp.headers["Content-Type"] == "text/html; charset=utf-8"
            page = resp.read().decode("utf-8")
        assert '<html lang="ru">' in page
        assert "С искусственным дрифтом" in page
        assert "СРАБОТАЛ" in page
        assert f1_alert["description"] in page

        mode_request = urllib.request.Request(
            f"http://127.0.0.1:{port}/mode/clean", method="POST"
        )
        with urllib.request.urlopen(mode_request, timeout=5) as resp:
            assert resp.status == 200
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
            clean_page = resp.read().decode("utf-8")
        assert "Без искусственного дрифта" in clean_page
        assert "СРАБОТАЛ" not in clean_page
        assert f"{pipeline_run.clean_metrics.f1:.4f}" in clean_page

        sample_alert = json.dumps(
            {"status": "firing", "alerts": [{"labels": {"alertname": "CreditModelLowF1Score"}}]}
        ).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/alerts/webhook",
            data=sample_alert,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            ack = json.loads(resp.read().decode("utf-8"))
        assert ack["status"] == "received"
        assert ack["total_events"] >= 1
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
