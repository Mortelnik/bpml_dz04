from __future__ import annotations

# Оценка групповой справедливости (fairness) модели по чувствительному признаку пола через Fairlearn
from dataclasses import asdict, dataclass
from functools import partial
import pandas as pd
from fairlearn.metrics import (
    MetricFrame,
    count,
    demographic_parity_difference,
    demographic_parity_ratio,
    equal_opportunity_difference,
    equalized_odds_difference,
    equalized_odds_ratio,
    false_positive_rate,
    selection_rate,
    true_positive_rate,
)
from sklearn.metrics import accuracy_score, f1_score, precision_score


# Метрики качества и доли положительных решений внутри одной демографической группы
@dataclass(frozen=True)
class GroupFairnessMetrics:
    count: int
    positive_target_rate: float
    selection_rate: float
    accuracy: float
    f1: float
    precision: float
    tpr: float
    fpr: float

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


# Итоговый отчёт по справедливости прогнозов между группами (включая проверку правила четырёх пятых)
@dataclass(frozen=True)
class FairnessReport:
    sensitive_attribute: str
    by_group: dict[str, GroupFairnessMetrics]
    demographic_parity_difference: float
    demographic_parity_ratio: float
    equalized_odds_difference: float
    equalized_odds_ratio: float
    equal_opportunity_difference: float
    f1_difference: float
    passes_four_fifths_rule: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "sensitive_attribute": self.sensitive_attribute,
            "by_group": {
                group: metrics.to_dict() for group, metrics in self.by_group.items()
            },
            "demographic_parity_difference": self.demographic_parity_difference,
            "demographic_parity_ratio": self.demographic_parity_ratio,
            "equalized_odds_difference": self.equalized_odds_difference,
            "equalized_odds_ratio": self.equalized_odds_ratio,
            "equal_opportunity_difference": self.equal_opportunity_difference,
            "f1_difference": self.f1_difference,
            "passes_four_fifths_rule": self.passes_four_fifths_rule,
        }


# Расчёт групповых метрик Fairlearn по признаку sex ('female' и 'male')
def evaluate_sex_fairness(
    df: pd.DataFrame,
    target_column: str = "target",
    prediction_column: str = "prediction",
    sensitive_column: str = "sex",
) -> FairnessReport:
    if sensitive_column not in df.columns:
        raise KeyError(f"Чувствительный признак '{sensitive_column}' не найден в датафрейме.")

    y_true = df[target_column].astype(int)
    y_pred = df[prediction_column].astype(int)
    sensitive = df[sensitive_column].astype(str)

    frame = MetricFrame(
        metrics={
            "count": count,
            "selection_rate": selection_rate,
            "accuracy": accuracy_score,
            "f1": partial(f1_score, zero_division=0),
            "precision": partial(precision_score, zero_division=0),
            "tpr": true_positive_rate,
            "fpr": false_positive_rate,
        },
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=sensitive,
    )

    target_rates = y_true.groupby(sensitive).mean().to_dict()
    by_group: dict[str, GroupFairnessMetrics] = {}
    for group_name, row in frame.by_group.iterrows():
        key = str(group_name)
        by_group[key] = GroupFairnessMetrics(
            count=int(round(float(row["count"]))),
            positive_target_rate=float(target_rates.get(key, 0.0)),
            selection_rate=float(row["selection_rate"]),
            accuracy=float(row["accuracy"]),
            f1=float(row["f1"]),
            precision=float(row["precision"]),
            tpr=float(row["tpr"]),
            fpr=float(row["fpr"]),
        )

    dp_diff = float(
        demographic_parity_difference(y_true, y_pred, sensitive_features=sensitive)
    )
    dp_ratio = float(
        demographic_parity_ratio(y_true, y_pred, sensitive_features=sensitive)
    )
    eodds_diff = float(
        equalized_odds_difference(y_true, y_pred, sensitive_features=sensitive)
    )
    eodds_ratio = float(
        equalized_odds_ratio(y_true, y_pred, sensitive_features=sensitive)
    )
    eopp_diff = float(
        equal_opportunity_difference(y_true, y_pred, sensitive_features=sensitive)
    )
    f1_diff = float(frame.difference(method="between_groups")["f1"])

    # Правило четырёх пятых (80% rule): Disparate Impact Ratio не должен быть ниже 0.80
    return FairnessReport(
        sensitive_attribute=sensitive_column,
        by_group=by_group,
        demographic_parity_difference=dp_diff,
        demographic_parity_ratio=dp_ratio,
        equalized_odds_difference=eodds_diff,
        equalized_odds_ratio=eodds_ratio,
        equal_opportunity_difference=eopp_diff,
        f1_difference=f1_diff,
        passes_four_fifths_rule=bool(dp_ratio >= 0.80),
    )
