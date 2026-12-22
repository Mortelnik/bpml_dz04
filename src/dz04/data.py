from __future__ import annotations

# Загрузка датасета German Credit (credit-g) из OpenML и подготовка сплитов для мониторинга
from dataclasses import dataclass
from pathlib import Path
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split


DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "openml_cache"
VALID_SEX_VALUES = {"male", "female"}


# Контейнер с исходной выборкой, эталонным/текущим сплитами и списками признаков по типам
@dataclass(frozen=True)
class CreditDatasetBundle:
    full_df: pd.DataFrame
    reference_df: pd.DataFrame
    current_df: pd.DataFrame
    feature_columns: list[str]
    numerical_columns: list[str]
    categorical_columns: list[str]
    target_column: str = "target"
    sensitive_column: str = "sex"


# В credit-g нет отдельного столбца sex: пол склеен с семейным статусом в personal_status
# (например, 'male single' или 'female div/dep/mar'), поэтому выделяем первый токен
def extract_sex_from_personal_status(personal_status: pd.Series) -> pd.Series:
    sex = personal_status.astype(str).str.strip().str.split().str[0].str.lower()
    invalid = set(sex.unique()) - VALID_SEX_VALUES
    if invalid:
        raise ValueError(
            f"Неожиданные значения при разборе признака пола из personal_status: {sorted(invalid)}"
        )
    return sex


# Загружаем credit-g (версия 1) с локальным кешем, приводим типы и делаем стратифицированное разбиение 70/30
def load_credit_g_dataset(
    cache_dir: Path | None = None,
    test_size: float = 0.30,
    random_state: int = 42,
) -> CreditDatasetBundle:
    resolved_cache = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
    resolved_cache.mkdir(parents=True, exist_ok=True)

    bunch = fetch_openml(
        "credit-g",
        version=1,
        as_frame=True,
        data_home=str(resolved_cache),
    )
    raw_df = bunch.frame.copy()
    feature_columns = [col for col in raw_df.columns if col != "class"]

    numerical_columns = (
        raw_df[feature_columns].select_dtypes(include=["number"]).columns.tolist()
    )
    categorical_columns = [
        col for col in feature_columns if col not in numerical_columns
    ]

    # Приводим категориальные колонки к str, чтобы CatBoost, Pandas и Evidently работали без конфликта категорий
    for col in categorical_columns:
        raw_df[col] = raw_df[col].astype(str)
    for col in numerical_columns:
        raw_df[col] = pd.to_numeric(raw_df[col], errors="raise")

    raw_df["class"] = raw_df["class"].astype(str)
    raw_df["sex"] = extract_sex_from_personal_status(raw_df["personal_status"])
    # Положительный класс: кредитоспособный заёмщик ('good' -> 1, 'bad' -> 0)
    raw_df["target"] = (raw_df["class"] == "good").astype(int)

    reference_df, current_df = train_test_split(
        raw_df,
        test_size=test_size,
        random_state=random_state,
        stratify=raw_df["target"],
    )

    return CreditDatasetBundle(
        full_df=raw_df.reset_index(drop=True),
        reference_df=reference_df.reset_index(drop=True),
        current_df=current_df.reset_index(drop=True),
        feature_columns=feature_columns,
        numerical_columns=numerical_columns,
        categorical_columns=categorical_columns,
    )
