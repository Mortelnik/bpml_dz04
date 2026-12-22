from __future__ import annotations

# Экспорт метрик модели, дрифта и fairness в Prometheus, веб-страница мониторинга и проверка правил алертов
from dataclasses import asdict, dataclass
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import threading
from typing import Literal
import urllib.request

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Gauge,
    generate_latest,
)
from prometheus_client.parser import text_string_to_metric_families
import yaml

from dz04.drift import DriftReportSummary
from dz04.fairness import FairnessReport
from dz04.model import ModelMetrics


DEFAULT_RULES_PATH = (
    Path(__file__).resolve().parents[2] / "monitoring" / "alert_rules.yml"
)
_SIMPLE_EXPR_RE = re.compile(
    r"^\s*([a-zA-Z_:][a-zA-Z0-9_:]*)\s*(<=|>=|==|!=|<|>)\s*(-?\d+(?:\.\d+)?)\s*$"
)
# Поддержка шаблонов Go text/template вида {{ printf "%.4f" $value }}, {{ $value | printf "%.4f" }} и {{ $value }}
_VALUE_TEMPLATE_RE = re.compile(
    r'{{\s*(?:printf\s+"%\.(\d+)f"\s+\$value|\$value\s*\|\s*printf\s+"%\.(\d+)f"|(\$value))\s*}}'
)
_MODE_LABELS = {"clean": "Без искусственного дрифта", "drifted": "С искусственным дрифтом"}
_SEVERITY_LABELS = {"critical": "Критический", "warning": "Предупреждение"}


# Состояние метрик качества, дрифта и справедливости для одного батча (чистого или со сдвигом)
@dataclass(frozen=True)
class BatchMonitoringState:
    metrics: ModelMetrics
    drift: DriftReportSummary
    fairness: FairnessReport


# Результат локальной проверки одного правила из monitoring/alert_rules.yml
@dataclass(frozen=True)
class AlertEvaluationResult:
    alert: str
    expr: str
    for_duration: str
    severity: str
    metric_name: str
    observed_value: float
    threshold: float
    operator: str
    firing: bool
    summary: str
    description: str = ""

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


# Реестр метрик Prometheus с потокобезопасным переключением активного режима (clean / drifted)
class PrometheusMonitoringExporter:
    def __init__(
        self,
        reference_metrics: ModelMetrics,
        clean_state: BatchMonitoringState,
        drifted_state: BatchMonitoringState,
        model_name: str = "catboost",
        initial_mode: Literal["clean", "drifted"] = "drifted",
    ) -> None:
        self.model_name = model_name
        self.reference_metrics = reference_metrics
        self.states: dict[str, BatchMonitoringState] = {
            "clean": clean_state,
            "drifted": drifted_state,
        }
        self._lock = threading.Lock()
        self.received_webhooks: list[dict[str, object]] = []
        self.registry = CollectorRegistry()

        self.current_f1 = Gauge(
            "credit_model_current_f1_score",
            "Текущее значение F1 модели CatBoost на активном потоке данных",
            ["model"],
            registry=self.registry,
        )
        self.split_f1 = Gauge(
            "credit_model_f1_score",
            "Значение F1 по выборкам (reference, clean, drifted)",
            ["model", "split"],
            registry=self.registry,
        )
        self.split_precision = Gauge(
            "credit_model_precision",
            "Точность положительного класса (Precision) по выборкам",
            ["model", "split"],
            registry=self.registry,
        )
        self.split_recall = Gauge(
            "credit_model_recall",
            "Полнота положительного класса (Recall) по выборкам",
            ["model", "split"],
            registry=self.registry,
        )
        self.split_roc_auc = Gauge(
            "credit_model_roc_auc",
            "Площадь под ROC-кривой (ROC-AUC) по выборкам",
            ["model", "split"],
            registry=self.registry,
        )
        self.drift_detected = Gauge(
            "credit_data_drift_detected",
            "Флаг обнаружения дрифта датасета в Evidently (1 - обнаружен, 0 - нет)",
            ["model"],
            registry=self.registry,
        )
        self.drifted_columns_count = Gauge(
            "credit_drifted_columns_count",
            "Количество признаков со статистически значимым сдвигом на активном батче",
            ["model"],
            registry=self.registry,
        )
        self.drifted_columns_share = Gauge(
            "credit_drifted_columns_share",
            "Доля признаков со сдвигом распределения на активном батче",
            ["model"],
            registry=self.registry,
        )
        self.column_drift_psi = Gauge(
            "credit_column_drift_psi",
            "Индекс стабильности популяции (PSI) по отдельным признакам и таргету",
            ["model", "column"],
            registry=self.registry,
        )
        self.fairness_dp_diff = Gauge(
            "credit_fairness_demographic_parity_diff",
            "Разница долей положительных решений между группами пола (Demographic Parity Diff)",
            ["model"],
            registry=self.registry,
        )
        self.fairness_di_ratio = Gauge(
            "credit_fairness_disparate_impact_ratio",
            "Отношение долей положительных решений по полу (Disparate Impact Ratio)",
            ["model"],
            registry=self.registry,
        )
        self.fairness_eodds_diff = Gauge(
            "credit_fairness_equalized_odds_diff",
            "Максимальное расхождение TPR/FPR между группами пола (Equalized Odds Diff)",
            ["model"],
            registry=self.registry,
        )
        self.fairness_group_f1 = Gauge(
            "credit_fairness_group_f1_score",
            "Значение F1 внутри демографических групп по признаку пола",
            ["model", "sex"],
            registry=self.registry,
        )
        self.fairness_group_selection_rate = Gauge(
            "credit_fairness_group_selection_rate",
            "Доля одобрений (Selection Rate) внутри групп по признаку пола",
            ["model", "sex"],
            registry=self.registry,
        )

        self._populate_static_splits()
        self.active_mode: Literal["clean", "drifted"] = initial_mode
        self.set_mode(initial_mode)

    def _populate_static_splits(self) -> None:
        split_map = {
            "reference": self.reference_metrics,
            "clean": self.states["clean"].metrics,
            "drifted": self.states["drifted"].metrics,
        }
        for split_name, m in split_map.items():
            self.split_f1.labels(model=self.model_name, split=split_name).set(m.f1)
            self.split_precision.labels(model=self.model_name, split=split_name).set(
                m.precision
            )
            self.split_recall.labels(model=self.model_name, split=split_name).set(
                m.recall
            )
            self.split_roc_auc.labels(model=self.model_name, split=split_name).set(
                m.roc_auc
            )

    def set_mode(self, mode: Literal["clean", "drifted"]) -> None:
        if mode not in self.states:
            raise ValueError(f"Неподдерживаемый режим экспортера: {mode}")
        with self._lock:
            self.active_mode = mode
            state = self.states[mode]
            self.current_f1.labels(model=self.model_name).set(state.metrics.f1)
            self.drift_detected.labels(model=self.model_name).set(
                1.0 if state.drift.dataset_drift_detected else 0.0
            )
            self.drifted_columns_count.labels(model=self.model_name).set(
                float(state.drift.drifted_columns_count)
            )
            self.drifted_columns_share.labels(model=self.model_name).set(
                state.drift.drifted_columns_share
            )
            for col_name in ("age", "target", "sex", "duration", "credit_amount"):
                if col_name in state.drift.column_results:
                    self.column_drift_psi.labels(
                        model=self.model_name, column=col_name
                    ).set(state.drift.column_results[col_name].drift_score)

            self.fairness_dp_diff.labels(model=self.model_name).set(
                state.fairness.demographic_parity_difference
            )
            self.fairness_di_ratio.labels(model=self.model_name).set(
                state.fairness.demographic_parity_ratio
            )
            self.fairness_eodds_diff.labels(model=self.model_name).set(
                state.fairness.equalized_odds_difference
            )
            for sex_group, group_metrics in state.fairness.by_group.items():
                self.fairness_group_f1.labels(
                    model=self.model_name, sex=sex_group
                ).set(group_metrics.f1)
                self.fairness_group_selection_rate.labels(
                    model=self.model_name, sex=sex_group
                ).set(group_metrics.selection_rate)

    def render_metrics_bytes(self) -> bytes:
        with self._lock:
            return generate_latest(self.registry)

    def render_metrics_text(self) -> str:
        return self.render_metrics_bytes().decode("utf-8")

    # Атомарный снимок активного состояния для веб-страницы и JSON-эндпоинта /health
    def monitoring_snapshot(self) -> tuple[str, BatchMonitoringState, str, int]:
        with self._lock:
            mode = self.active_mode
            return (
                mode,
                self.states[mode],
                generate_latest(self.registry).decode("utf-8"),
                len(self.received_webhooks),
            )

    def save_snapshot(self, output_path: Path) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(self.render_metrics_text(), encoding="utf-8")
        return output_path


# Разбор текстового ответа /metrics обратно в словарь скалярных значений для валидации правил
def parse_prometheus_text_metrics(metrics_text: str) -> dict[str, float]:
    values: dict[str, float] = {}
    for family in text_string_to_metric_families(metrics_text):
        for sample in family.samples:
            if sample.name not in values:
                values[sample.name] = float(sample.value)
    return values


def _compare(lhs: float, operator: str, rhs: float) -> bool:
    if operator == "<":
        return lhs < rhs
    if operator == "<=":
        return lhs <= rhs
    if operator == ">":
        return lhs > rhs
    if operator == ">=":
        return lhs >= rhs
    if operator == "==":
        return lhs == rhs
    if operator == "!=":
        return lhs != rhs
    raise ValueError(f"Неподдерживаемый оператор сравнения в правиле: {operator}")


# Локальная подстановка численного значения метрики в шаблоны аннотаций Prometheus
def _render_alert_annotation(template: str, value: float) -> str:
    def _replace(match: re.Match[str]) -> str:
        precision_str = match.group(1) or match.group(2)
        if precision_str is not None:
            precision = int(precision_str)
            return f"{value:.{precision}f}"
        return f"{value:g}"

    return _VALUE_TEMPLATE_RE.sub(_replace, template)


# Проверка структуры YAML-файла правил Prometheus и вычисление статуса алертов на текущих метриках
def validate_and_evaluate_alert_rules(
    metrics_text: str,
    rules_path: Path | None = None,
) -> list[AlertEvaluationResult]:
    resolved_path = Path(rules_path) if rules_path is not None else DEFAULT_RULES_PATH
    doc = yaml.safe_load(resolved_path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or "groups" not in doc or not isinstance(doc["groups"], list):
        raise ValueError(f"Некорректная структура файла правил Prometheus: {resolved_path}")

    metric_values = parse_prometheus_text_metrics(metrics_text)
    results: list[AlertEvaluationResult] = []

    for group in doc["groups"]:
        if "name" not in group or "rules" not in group:
            raise ValueError("Каждая группа правил в alert_rules.yml должна содержать 'name' и 'rules'.")
        for rule in group["rules"]:
            for required_field in ("alert", "expr", "for", "labels", "annotations"):
                if required_field not in rule:
                    raise ValueError(
                        f"В правиле алерта отсутствует обязательное поле '{required_field}': {rule}"
                    )
            expr = str(rule["expr"]).strip()
            match = _SIMPLE_EXPR_RE.match(expr)
            if not match:
                raise ValueError(
                    f"Неподдерживаемое выражение PromQL в локальном проверяющем модуле: {expr}"
                )
            metric_name, operator, threshold_str = match.groups()
            if metric_name not in metric_values:
                raise KeyError(
                    f"Метрика '{metric_name}' из правила '{rule['alert']}' отсутствует в выдаче /metrics."
                )
            observed = metric_values[metric_name]
            threshold = float(threshold_str)
            firing = _compare(observed, operator, threshold)
            annotations = rule["annotations"]
            results.append(
                AlertEvaluationResult(
                    alert=str(rule["alert"]),
                    expr=expr,
                    for_duration=str(rule["for"]),
                    severity=str(rule["labels"].get("severity", "warning")),
                    metric_name=metric_name,
                    observed_value=observed,
                    threshold=threshold,
                    operator=operator,
                    firing=firing,
                    summary=_render_alert_annotation(str(annotations.get("summary", "")), observed),
                    description=_render_alert_annotation(
                        str(annotations.get("description", "")), observed
                    ),
                )
            )
    return results


# Формирование русскоязычной HTML-страницы оперативного мониторинга на корневом маршруте /
def _monitoring_page(
    mode: str,
    state: BatchMonitoringState,
    clean_f1: float,
    alerts: list[AlertEvaluationResult],
    webhook_count: int,
) -> str:
    drift_cols = (
        ", ".join(state.drift.drifted_columns)
        if state.drift.drifted_columns
        else "не обнаружены"
    )
    age_psi = state.drift.column_results["age"].drift_score
    target_psi = state.drift.column_results["target"].drift_score
    drift_status = "Обнаружен" if state.drift.dataset_drift_detected else "Не обнаружен"
    fairness_status = (
        "Выполняется (>= 0.80)"
        if state.fairness.passes_four_fifths_rule
        else "Нарушено (< 0.80)"
    )

    items = []
    for alert in alerts:
        severity = escape(_SEVERITY_LABELS.get(alert.severity, alert.severity))
        badge_cls = "badge-fire" if alert.firing else "badge-ok"
        status = "СРАБОТАЛ" if alert.firing else "В НОРМЕ"
        detail = (
            f"<div class='alert-desc'>{escape(alert.description)}</div>"
            if alert.description
            else ""
        )
        items.append(
            f"<li class='alert-card'>"
            f"<div class='alert-head'>"
            f"<span class='badge {badge_cls}'>{status}</span> "
            f"<strong>{escape(alert.summary or alert.alert)}</strong>"
            f"</div>"
            f"<div class='alert-meta'>Уровень: {severity} · Правило: <code>{escape(alert.alert)}</code> "
            f"(выдержка в Prometheus: {escape(alert.for_duration)})</div>"
            f"{detail}</li>"
        )
    return f"""<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Мониторинг модели CatBoost</title>
  <style>
    body {{ font: 15px/1.55 system-ui, -apple-system, sans-serif; color: #111827; max-width: 56rem; margin: 2rem auto; padding: 0 1.25rem; background: #ffffff; }}
    h1 {{ font-size: 1.55rem; margin-bottom: 0.35rem; }}
    h2 {{ font-size: 1.15rem; margin-top: 1.75rem; margin-bottom: 0.65rem; }}
    .toolbar {{ display: flex; flex-wrap: wrap; gap: 0.6rem; align-items: center; margin: 1rem 0 1.25rem; }}
    button {{ cursor: pointer; padding: 0.45rem 0.85rem; border: 1px solid #d1d5db; border-radius: 6px; background: #f9fafb; font-size: 0.9rem; }}
    button:hover {{ background: #f3f4f6; }}
    table {{ width: 100%; border-collapse: collapse; margin: 0.5rem 0 1.25rem; }}
    th, td {{ text-align: left; padding: 0.5rem 0.65rem; border: 1px solid #e5e7eb; }}
    th {{ background: #f9fafb; width: 52%; font-weight: 600; }}
    ul {{ list-style: none; padding: 0; margin: 0; }}
    .alert-card {{ border: 1px solid #e5e7eb; border-radius: 6px; padding: 0.75rem 0.9rem; margin-bottom: 0.75rem; }}
    .alert-meta {{ color: #4b5563; font-size: 0.88rem; margin-top: 0.25rem; }}
    .alert-desc {{ margin-top: 0.35rem; color: #1f2937; }}
    .badge {{ display: inline-block; padding: 0.12rem 0.45rem; border-radius: 4px; font-size: 0.78rem; font-weight: 700; margin-right: 0.35rem; }}
    .badge-fire {{ background: #fee2e2; color: #991b1b; }}
    .badge-ok {{ background: #dcfce7; color: #166534; }}
    .links {{ margin-top: 1.5rem; color: #4b5563; font-size: 0.92rem; }}
  </style>
</head>
<body>
<main>
  <h1>Мониторинг скоринговой модели CatBoost (credit-g)</h1>
  <p>Активный режим потока: <strong>{escape(_MODE_LABELS[mode])}</strong>.</p>
  <div class="toolbar">
    <button onclick="fetch('/mode/clean', {{method: 'POST'}}).then(() => location.reload())">Режим без дрифта (clean)</button>
    <button onclick="fetch('/mode/drifted', {{method: 'POST'}}).then(() => location.reload())">Режим с дрифтом (drifted)</button>
  </div>
  <h2>Ключевые показатели текущего батча</h2>
  <table>
    <tr><th>Текущий F1 (активный поток)</th><td><strong>{state.metrics.f1:.4f}</strong> (порог алерта: 0.7500)</td></tr>
    <tr><th>Эталонный F1 на чистой отложенной выборке</th><td>{clean_f1:.4f}</td></tr>
    <tr><th>Precision / Recall / ROC-AUC</th><td>{state.metrics.precision:.4f} / {state.metrics.recall:.4f} / {state.metrics.roc_auc:.4f}</td></tr>
    <tr><th>Дрифт датасета (Evidently, метод PSI)</th><td>{drift_status} (смещённые столбцы: {escape(drift_cols)})</td></tr>
    <tr><th>Индекс PSI по age / target</th><td>{age_psi:.4f} / {target_psi:.4f} (порог: 0.1000)</td></tr>
    <tr><th>Справедливость по полу (Disparate Impact)</th><td>{state.fairness.demographic_parity_ratio:.4f} — {fairness_status}</td></tr>
    <tr><th>Получено уведомлений от Alertmanager</th><td>{webhook_count}</td></tr>
  </table>
  <h2>Статус правил алертов</h2>
  <p>Ниже показана мгновенная проверка условий на текущих метриках. В Prometheus переход в статус FIRING происходит после выдержки интервала <code>for</code>.</p>
  <ul>{"".join(items)}</ul>
  <p class="links"><a href="/metrics">Метрики Prometheus (/metrics)</a> · <a href="/health">JSON-статус (/health)</a> · <a href="/alerts/webhook">Журнал webhook Alertmanager</a></p>
</main>
</body>
</html>"""


# Инициализация многопоточного HTTP-сервера экспортера и встроенного приёмника вебхуков
def create_http_server(
    exporter: PrometheusMonitoringExporter,
    host: str = "0.0.0.0",
    port: int = 8000,
    rules_path: Path | None = None,
) -> ThreadingHTTPServer:
    class MonitoringHandler(BaseHTTPRequestHandler):
        # Подавляем стандартный вывод каждого HTTP-скрейпа в stderr
        def log_message(self, fmt: str, *args: object) -> None:
            return

        def _send_body(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, payload: dict[str, object]) -> None:
            body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
            self._send_body(status, "application/json; charset=utf-8", body)

        def do_GET(self) -> None:
            if self.path.startswith("/metrics"):
                self._send_body(200, CONTENT_TYPE_LATEST, exporter.render_metrics_bytes())
                return

            if self.path == "/" or self.path.startswith("/health"):
                mode, state, metrics_txt, webhook_count = exporter.monitoring_snapshot()
                alerts = validate_and_evaluate_alert_rules(metrics_txt, rules_path)
                if self.path == "/":
                    page = _monitoring_page(
                        mode=mode,
                        state=state,
                        clean_f1=exporter.states["clean"].metrics.f1,
                        alerts=alerts,
                        webhook_count=webhook_count,
                    )
                    self._send_body(200, "text/html; charset=utf-8", page.encode("utf-8"))
                    return

                active_alerts = [alert for alert in alerts if alert.firing]
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "active_mode": mode,
                        "mode_label": _MODE_LABELS[mode],
                        "current_f1": state.metrics.f1,
                        "firing_alerts": [alert.alert for alert in active_alerts],
                        "active_alert_details": [
                            {
                                "alert": alert.alert,
                                "summary": alert.summary,
                                "description": alert.description,
                            }
                            for alert in active_alerts
                        ],
                    },
                )
                return

            if self.path.startswith("/alerts/webhook"):
                self._send_json(
                    200,
                    {
                        "received_count": len(exporter.received_webhooks),
                        "events": exporter.received_webhooks[-10:],
                    },
                )
                return

            self._send_json(404, {"error": "not_found", "path": self.path})

        def do_POST(self) -> None:
            if self.path in ("/mode/clean", "/mode/drifted"):
                target_mode: Literal["clean", "drifted"] = (
                    "clean" if self.path.endswith("clean") else "drifted"
                )
                exporter.set_mode(target_mode)
                self._send_json(
                    200,
                    {
                        "status": "updated",
                        "active_mode": exporter.active_mode,
                        "mode_label": _MODE_LABELS[exporter.active_mode],
                        "current_f1": exporter.states[target_mode].metrics.f1,
                    },
                )
                return

            if self.path.startswith("/alerts/webhook"):
                content_length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(content_length).decode("utf-8") if content_length else "{}"
                try:
                    parsed = json.loads(raw_body)
                except json.JSONDecodeError:
                    parsed = {"raw": raw_body}
                exporter.received_webhooks.append(parsed)
                self._send_json(
                    200,
                    {"status": "received", "total_events": len(exporter.received_webhooks)},
                )
                return

            self._send_json(404, {"error": "not_found", "path": self.path})

    return ThreadingHTTPServer((host, port), MonitoringHandler)


# Самопроверка пайплайна: поднимаем сервер на свободном локальном порту и проверяем /metrics в обоих режимах
def verify_live_http_scrape(
    exporter: PrometheusMonitoringExporter,
    rules_path: Path | None = None,
) -> dict[str, list[AlertEvaluationResult]]:
    original_mode = exporter.active_mode
    server = create_http_server(exporter, host="127.0.0.1", port=0, rules_path=rules_path)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    evaluations: dict[str, list[AlertEvaluationResult]] = {}
    try:
        for mode in ("clean", "drifted"):
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/mode/{mode}", method="POST"
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"Не удалось переключить экспортер в режим {mode}")

            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/metrics", timeout=5
            ) as resp:
                scraped_text = resp.read().decode("utf-8")
            evaluations[mode] = validate_and_evaluate_alert_rules(
                scraped_text, rules_path=rules_path
            )
    finally:
        exporter.set_mode(original_mode)
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)

    return evaluations
