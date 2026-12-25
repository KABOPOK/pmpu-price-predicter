"""Шаг 6.1. Регрессия цены Olist.

Модели:
- линейная регрессия на log(1 + цена);
- Ridge с подбором alpha;
- квантильная регрессия для 10-го, 50-го и 90-го процентилей.

Метрики считаются на исходной цене: MAE, RMSE, R².
Для квантилей дополнительно — pinball loss и покрытие.

Запуск:  python src/05_regression_Olist.py
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, QuantileRegressor, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "reports" / "figures"
DATA_PATH = ROOT / "data" / "processed" / "olist" / "clean_data.csv"

TARGET = "price"
RANDOM_STATE = 42
TEST_SIZE = 0.2
QUANTILE_SAMPLE = 50_000


NUMERIC_FEATURES = [
    "freight_value",
    "product_weight_g",
    "product_length_cm",
    "product_height_cm",
    "product_width_cm",
    "product_photos_qty",
    "product_name_lenght",
    "product_description_lenght",
]

CATEGORICAL_FEATURES = [
    "product_category_name_english",
    "customer_state",
    "seller_state",
]


def build_preprocessor(categories: list[list[str]]) -> ColumnTransformer:
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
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
            ("num", numeric, NUMERIC_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ],
        verbose_feature_names_out=False,
    )


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, quantile: float) -> float:
    diff = y_true - y_pred
    return float(np.mean(np.maximum(quantile * diff, (quantile - 1) * diff)))


def add_metrics(
    rows: list[dict[str, object]],
    model: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    quantile: float | None = None,
    r2_log: float | None = None,
    **extra: object,
) -> None:
    row: dict[str, object] = {
        "модель": model,
        "квантиль": quantile,
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R²": r2_score(y_true, y_pred),
        "R² log": r2_log if r2_log is not None else np.nan,
        "pinball": np.nan,
        "покрытие": np.nan,
    }
    if quantile is not None:
        row["pinball"] = pinball_loss(y_true, y_pred, quantile)
        row["покрытие"] = float(np.mean(y_true <= y_pred))
    row.update(extra)
    rows.append(row)


def main() -> None:
    print(f"Загрузка: {DATA_PATH.relative_to(ROOT)}")
    df = pd.read_csv(DATA_PATH)
    print(f"  строк: {len(df):,}")

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = np.log1p(df[TARGET].astype(float))
    price = df[TARGET].astype(float)

    X_train, X_test, y_train, y_test, price_train, price_test = train_test_split(
        X,
        y,
        price,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
    X_train = X_train.copy()
    X_test = X_test.copy()

    # Редкие категории объединяем в "other", опорной делаем самую частую.
    categories: list[list[str]] = []
    references: dict[str, str] = {}
    for column in CATEGORICAL_FEATURES:
        counts = X_train[column].value_counts()
        reference = str(counts.index[0])
        references[column] = reference
        rare = counts[counts < 50].index
        X_train[column] = X_train[column].where(~X_train[column].isin(rare), "other")
        X_test[column] = X_test[column].where(~X_test[column].isin(rare), "other")
        values = [reference] + sorted(
            str(value) for value in X_train[column].unique() if str(value) != reference
        )
        categories.append(values)

    print(f"  опорные категории: {references}")
    print(f"  train: {len(X_train):,} | test: {len(X_test):,}")

    prediction_cap = float(price_train.quantile(0.999))
    print(f"  ограничение прогноза (99,9% train): {prediction_cap:.2f}")

    preprocessor = build_preprocessor(categories)
    X_train_prepared = preprocessor.fit_transform(X_train)
    X_test_prepared = preprocessor.transform(X_test)
    feature_names = list(preprocessor.get_feature_names_out())
    print(f"  признаков после кодирования: {len(feature_names)}")

    rows: list[dict[str, object]] = []

    # Линейная регрессия
    linear = LinearRegression().fit(X_train_prepared, y_train)
    linear_pred_log = linear.predict(X_test_prepared)
    linear_pred = np.minimum(
        np.maximum(0, np.expm1(linear_pred_log)), prediction_cap
    )
    add_metrics(
        rows,
        "Линейная регрессия",
        price_test.to_numpy(),
        linear_pred,
        r2_log=r2_score(y_test, linear_pred_log),
        limit=prediction_cap,
    )

    # Ridge
    ridge = RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0, 100.0], cv=3)
    ridge.fit(X_train_prepared, y_train)
    ridge_pred_log = ridge.predict(X_test_prepared)
    ridge_pred = np.minimum(
        np.maximum(0, np.expm1(ridge_pred_log)), prediction_cap
    )
    add_metrics(
        rows,
        "Ridge",
        price_test.to_numpy(),
        ridge_pred,
        r2_log=r2_score(y_test, ridge_pred_log),
        alpha=float(ridge.alpha_),
        limit=prediction_cap,
    )

    # Квантильная регрессия на исходной цене: без expm1 и без взрыва прогнозов.
    rng = np.random.default_rng(RANDOM_STATE)
    sample_size = min(QUANTILE_SAMPLE, len(X_train_prepared))
    sample_index = rng.choice(len(X_train_prepared), size=sample_size, replace=False)
    X_quantile = X_train_prepared[sample_index]
    y_quantile = price_train.to_numpy()[sample_index]
    print(f"  квантильная регрессия: подвыборка {sample_size:,} строк")

    quantile_models: dict[float, QuantileRegressor] = {}
    for quantile in [0.1, 0.5, 0.9]:
        print(f"    обучение квантиля {quantile:.1f}...")
        model = QuantileRegressor(
            quantile=quantile,
            alpha=0,
            solver="highs",
        )
        model.fit(X_quantile, y_quantile)
        quantile_models[quantile] = model
        pred = np.maximum(0, model.predict(X_test_prepared))
        add_metrics(
            rows,
            f"Квантильная регрессия q={quantile:.1f}",
            price_test.to_numpy(),
            pred,
            quantile=quantile,
            n_train=sample_size,
        )

    metrics = pd.DataFrame(rows)
    metrics.to_csv(FIGURES / "regression_olist_metrics.csv", index=False)
    print("\n=== Метрики ===")
    print(metrics.round(4).to_string(index=False))

    # Коэффициенты и p-value линейной модели через statsmodels.
    X_train_const = sm.add_constant(X_train_prepared, has_constant="add")
    ols = sm.OLS(y_train.to_numpy(), X_train_const).fit()
    pvalues = np.asarray(ols.pvalues)[1:]

    coefficients = pd.DataFrame(
        {
            "признак": feature_names,
            "линейный коэффициент": linear.coef_,
            "p-value": pvalues,
            "Ridge коэффициент": ridge.coef_,
            "q10": quantile_models[0.1].coef_,
            "q50": quantile_models[0.5].coef_,
            "q90": quantile_models[0.9].coef_,
        }
    )
    coefficients["эффект, %"] = (np.exp(coefficients["линейный коэффициент"]) - 1) * 100
    coefficients["|коэффициент|"] = coefficients["линейный коэффициент"].abs()
    coefficients = coefficients.sort_values("|коэффициент|", ascending=False)
    coefficients.to_csv(FIGURES / "regression_olist_coefficients.csv", index=False)

    print("\n=== Топ-15 коэффициентов линейной модели ===")
    print(
        coefficients.head(15)[
            [
                "признак",
                "линейный коэффициент",
                "эффект, %",
                "p-value",
                "Ridge коэффициент",
                "q50",
            ]
        ].round(3).to_string(index=False)
    )

    # График предсказаний Ridge.
    limit = float(np.quantile(price_test, 0.995))
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.hexbin(
        price_test,
        ridge_pred,
        gridsize=50,
        bins="log",
        cmap="viridis",
        extent=(0, limit, 0, limit),
    )
    ax.plot([0, limit], [0, limit], color="#C44E52", linestyle="--", label="идеальный прогноз")
    ax.set_xlabel("Фактическая цена")
    ax.set_ylabel("Прогноз Ridge")
    ax.set_title("Olist: факт vs прогноз Ridge")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "regression_olist_pred_vs_actual.png", dpi=150)
    plt.close(fig)

    # График коэффициентов.
    top_coef = coefficients.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top_coef["признак"], top_coef["линейный коэффициент"], color="#4C72B0")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Коэффициент в log(цене)")
    ax.set_title("Olist: топ-15 коэффициентов линейной модели")
    fig.tight_layout()
    fig.savefig(FIGURES / "regression_olist_coefficients.png", dpi=150)
    plt.close(fig)

    print("\nСохранено:")
    print("  reports/figures/regression_olist_metrics.csv")
    print("  reports/figures/regression_olist_coefficients.csv")
    print("  reports/figures/regression_olist_pred_vs_actual.png")
    print("  reports/figures/regression_olist_coefficients.png")


if __name__ == "__main__":
    main()
