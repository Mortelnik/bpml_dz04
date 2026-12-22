from __future__ import annotations

# Обучение классификатора CatBoost и расчёт метрик качества бинарной классификации
from dataclasses import asdict, dataclass
from pathlib import Path
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


# Сводка метрик качества модели на конкретной выборке
@dataclass(frozen=True)
class ModelMetrics:
    f1: float
    precision: float
    recall: float
    accuracy: float
    roc_auc: float
    positive_target_rate: float
    predicted_positive_rate: float
    sample_size: int

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


# Обучаем CatBoost с нативной поддержкой категориальных признаков
# allow_writing_files=False отключает создание служебной папки catboost_info в корне репозитория
def train_catboost_model(
    train_df: pd.DataFrame,
    feature_columns: list[str],
    categorical_columns: list[str],
    target_column: str = "target",
    iterations: int = 400,
    depth: int = 6,
    learning_rate: float = 0.05,
    random_seed: int = 42,
) -> CatBoostClassifier:
    model = CatBoostClassifier(
        iterations=iterations,
        depth=depth,
        learning_rate=learning_rate,
        loss_function="Logloss",
        eval_metric="F1",
        random_seed=random_seed,
        verbose=0,
        allow_writing_files=False,
    )
    model.fit(
        train_df[feature_columns],
        train_df[target_column],
        cat_features=categorical_columns,
    )
    return model


# Сохранение обученной модели в бинарный формат .cbm
def save_catboost_model(model: CatBoostClassifier, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(path))
    return path


# Возвращаем копию датафрейма с предсказанными метками и вероятностями положительного класса
def predict_with_model(
    model: CatBoostClassifier,
    df: pd.DataFrame,
    feature_columns: list[str],
    prediction_column: str = "prediction",
    proba_column: str = "prediction_proba",
) -> pd.DataFrame:
    scored = df.copy()
    preds = model.predict(scored[feature_columns])
    probas = model.predict_proba(scored[feature_columns])[:, 1]
    scored[prediction_column] = pd.Series(preds, index=scored.index).astype(int)
    scored[proba_column] = pd.Series(probas, index=scored.index).astype(float)
    return scored


# Расчёт основных метрик скоринга (F1, Precision, Recall, Accuracy, ROC-AUC и долей классов)
def evaluate_classification(
    df: pd.DataFrame,
    target_column: str = "target",
    prediction_column: str = "prediction",
    proba_column: str = "prediction_proba",
) -> ModelMetrics:
    y_true = df[target_column].astype(int)
    y_pred = df[prediction_column].astype(int)
    y_proba = df[proba_column].astype(float)

    roc_auc = (
        float(roc_auc_score(y_true, y_proba))
        if y_true.nunique() > 1
        else 0.0
    )
    return ModelMetrics(
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        accuracy=float(accuracy_score(y_true, y_pred)),
        roc_auc=roc_auc,
        positive_target_rate=float(y_true.mean()),
        predicted_positive_rate=float(y_pred.mean()),
        sample_size=int(len(df)),
    )
