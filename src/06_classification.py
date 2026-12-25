"""Шаг 7. Классификация ценового сегмента.

Цена делится на три сегмента по терцилям: дешёвый / средний / дорогой.
Модели: логистическая регрессия и случайный лес.
Метрики: accuracy, precision, recall, F1, матрица ошибок.

Для Mercari берётся стратифицированная подвыборка 300 тыс. строк:
полные 1,48 млн слишком тяжелы для случайного леса в учебном проекте.

Запуск:  python src/06_classification.py
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "reports" / "figures"

RANDOM_STATE = 42
TEST_SIZE = 0.2
LABELS = ["дешёвый", "средний", "дорогой"]

DATASETS = [
    {
        "name": "Olist",
        "slug": "olist",
        "path": ROOT / "data" / "processed" / "olist" / "clean_data.csv",
        "target": "price",
        "numeric": [
            "freight_value",
            "product_weight_g",
            "product_length_cm",
            "product_height_cm",
            "product_width_cm",
            "product_photos_qty",
            "product_name_lenght",
            "product_description_lenght",
        ],
        "categorical": [
            "product_category_name_english",
            "customer_state",
            "seller_state",
        ],
        "max_rows": None,
    },
    {
        "name": "Mercari",
        "slug": "mercari",
        "path": ROOT / "data" / "processed" / "mercari" / "clean_data.csv",
        "target": "price",
        "numeric": [
            "item_condition_id",
            "shipping",
            "name_length",
            "description_length",
        ],
        "categorical": ["brand_group", "category_top"],
        "max_rows": 300_000,
    },
    {
        "name": "Retail Price",
        "slug": "retail",
        "path": ROOT / "data" / "processed" / "retail_price" / "clean_data.csv",
        "target": "unit_price",
        "numeric": [
            "qty",
            "freight_price",
            "product_name_lenght",
            "product_description_lenght",
            "product_weight_g",
            "comp_1",
            "ps1",
            "fp1",
            "comp_2",
            "ps2",
            "fp2",
            "comp_3",
            "ps3",
            "fp3",
            "volume",
            "year",
        ],
        "categorical": ["product_category_name"],
        "max_rows": None,
    },
]


def build_preprocessor(
    numeric: list[str], categorical: list[str], categories: list[list[str]]
) -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    categories=categories,
                    handle_unknown="ignore",
                    sparse_output=False,
                    drop="first",
                ),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric_pipeline, numeric),
            ("cat", categorical_pipeline, categorical),
        ],
        verbose_feature_names_out=False,
    )


def group_categories(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    column: str,
    keep_count: int | None,
    min_count: int,
) -> list[str]:
    """Оставляет частые категории, редкие -> other, опорная — самая частая."""
    counts = X_train[column].value_counts()
    reference = str(counts.index[0])

    if keep_count is not None:
        keep = set(counts.head(keep_count).index)
    else:
        keep = set(counts[counts >= min_count].index)
    keep.add(reference)

    X_train[column] = X_train[column].where(X_train[column].isin(keep), "other")
    X_test[column] = X_test[column].where(X_test[column].isin(keep), "other")

    values = [reference] + sorted(
        str(value) for value in X_train[column].unique() if str(value) != reference
    )
    return values


def prepare_dataset(dataset: dict[str, object]) -> tuple[pd.DataFrame, pd.Series]:
    """Загружает данные, создаёт сегменты и при необходимости сэмплирует."""
    df = pd.read_csv(dataset["path"])
    target = str(dataset["target"])

    if dataset["slug"] == "mercari":
        df["name_length"] = df["name"].astype(str).str.len()
        df["category_top"] = (
            df["category_name"].fillna("unknown").astype(str).str.split("/").str[0]
        )
        df["brand_group"] = df["brand_name"]

    df["segment"] = pd.qcut(
        df[target],
        q=[0, 1 / 3, 2 / 3, 1],
        labels=LABELS,
        duplicates="drop",
    )

    max_rows = dataset["max_rows"]
    if max_rows is not None and len(df) > int(max_rows):
        df, _ = train_test_split(
            df,
            train_size=int(max_rows),
            stratify=df["segment"],
            random_state=RANDOM_STATE,
        )
        print(f"  стратифицированная подвыборка: {len(df):,}")

    return df, df["segment"]


def plot_confusion(
    cm_logistic: np.ndarray,
    cm_forest: np.ndarray,
    name: str,
    slug: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, matrix, title in [
        (axes[0], cm_logistic, "Логистическая регрессия"),
        (axes[1], cm_forest, "Случайный лес"),
    ]:
        im = ax.imshow(matrix, cmap="Blues")
        ax.set_title(f"{name}: {title}")
        ax.set_xticks(range(len(LABELS)))
        ax.set_yticks(range(len(LABELS)))
        ax.set_xticklabels(LABELS, rotation=20)
        ax.set_yticklabels(LABELS)
        ax.set_xlabel("Прогноз")
        ax.set_ylabel("Факт")
        for i in range(len(LABELS)):
            for j in range(len(LABELS)):
                value = matrix[i, j]
                color = "white" if value > matrix.max() / 2 else "black"
                ax.text(j, i, str(value), ha="center", va="center", color=color)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(FIGURES / f"classification_{slug}_confusion.png", dpi=150)
    plt.close(fig)


def run_dataset(dataset: dict[str, object]) -> None:
    name = str(dataset["name"])
    slug = str(dataset["slug"])
    print(f"\n{'=' * 70}")
    print(f"{name}: классификация ценового сегмента")
    print(f"{'=' * 70}")

    df, segments = prepare_dataset(dataset)
    print(f"  строк: {len(df):,}")
    print(segments.value_counts().to_string())

    segment_stats = (
        df.groupby("segment", observed=True)[str(dataset["target"])]
        .agg(count="size", minimum="min", median="median", maximum="max")
        .reset_index()
    )
    segment_stats.to_csv(FIGURES / f"classification_{slug}_segments.csv", index=False)

    numeric = list(dataset["numeric"])
    categorical = list(dataset["categorical"])
    X = df[numeric + categorical].copy()
    y = df["segment"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    X_train = X_train.copy()
    X_test = X_test.copy()

    categories = []
    for column in categorical:
        if slug == "mercari" and column == "brand_group":
            values = group_categories(
                X_train, X_test, column, keep_count=50, min_count=50
            )
        else:
            values = group_categories(
                X_train, X_test, column, keep_count=None, min_count=50
            )
        categories.append(values)

    preprocessor = build_preprocessor(numeric, categorical, categories)
    X_train_prepared = preprocessor.fit_transform(X_train)
    X_test_prepared = preprocessor.transform(X_test)
    feature_names = list(preprocessor.get_feature_names_out())
    print(f"  train: {len(X_train):,} | test: {len(X_test):,} | признаков: {len(feature_names)}")

    models = [
        (
            "Логистическая регрессия",
            LogisticRegression(
                max_iter=1000,
                solver="lbfgs",
                class_weight="balanced",
            ),
        ),
        (
            "Случайный лес",
            RandomForestClassifier(
                n_estimators=100,
                max_depth=12,
                min_samples_leaf=5,
                n_jobs=-1,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
        ),
    ]

    rows: list[dict[str, object]] = []
    predictions: dict[str, np.ndarray] = {}
    fitted_models: dict[str, object] = {}

    for model_name, model in models:
        print(f"  обучение: {model_name}...")
        model.fit(X_train_prepared, y_train)
        pred = model.predict(X_test_prepared)
        predictions[model_name] = pred
        fitted_models[model_name] = model

        rows.append(
            {
                "модель": model_name,
                "accuracy": accuracy_score(y_test, pred),
                "precision weighted": precision_score(
                    y_test, pred, average="weighted", zero_division=0
                ),
                "recall weighted": recall_score(
                    y_test, pred, average="weighted", zero_division=0
                ),
                "F1 weighted": f1_score(
                    y_test, pred, average="weighted", zero_division=0
                ),
                "precision macro": precision_score(
                    y_test, pred, average="macro", zero_division=0
                ),
                "recall macro": recall_score(
                    y_test, pred, average="macro", zero_division=0
                ),
                "F1 macro": f1_score(
                    y_test, pred, average="macro", zero_division=0
                ),
            }
        )

    metrics = pd.DataFrame(rows)
    metrics.to_csv(FIGURES / f"classification_{slug}_metrics.csv", index=False)
    print("\n=== Метрики ===")
    print(metrics.round(4).to_string(index=False))

    cm_logistic = confusion_matrix(
        y_test, predictions["Логистическая регрессия"], labels=LABELS
    )
    cm_forest = confusion_matrix(
        y_test, predictions["Случайный лес"], labels=LABELS
    )
    plot_confusion(cm_logistic, cm_forest, name, slug)

    logistic = fitted_models["Логистическая регрессия"]
    forest = fitted_models["Случайный лес"]
    logistic_importance = np.abs(logistic.coef_).mean(axis=0)
    logistic_importance = logistic_importance / logistic_importance.sum()
    forest_importance = forest.feature_importances_

    features = pd.DataFrame(
        {
            "признак": feature_names,
            "логистическая важность": logistic_importance,
            "важность леса": forest_importance,
        }
    )
    features["максимум"] = features[
        ["логистическая важность", "важность леса"]
    ].max(axis=1)
    features = features.sort_values("максимум", ascending=False)
    features.to_csv(FIGURES / f"classification_{slug}_features.csv", index=False)

    print("\nТоп-10 признаков по важности леса:")
    print(
        features.sort_values("важность леса", ascending=False)
        .head(10)[["признак", "важность леса"]]
        .round(4)
        .to_string(index=False)
    )
    print("\nТоп-10 признаков по логистической важности:")
    print(
        features.sort_values("логистическая важность", ascending=False)
        .head(10)[["признак", "логистическая важность"]]
        .round(4)
        .to_string(index=False)
    )

    print(f"\nСохранено: classification_{slug}_metrics.csv")
    print(f"Сохранено: classification_{slug}_features.csv")
    print(f"Сохранено: classification_{slug}_confusion.png")
    print(f"Сохранено: classification_{slug}_segments.csv")


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    for dataset in DATASETS:
        run_dataset(dataset)


if __name__ == "__main__":
    main()
