"""Шаг 6.3. Регрессия цены Retail Price.

Основная модель факторов: без lag_price (иначе он забирает почти весь эффект).
Отдельно — авторегрессионная модель с lag_price для сравнения.

Из-за 676 строк используется 5-кратная кросс-валидация:
метрики считаются на out-of-fold прогнозах.

Запуск:  python src/05_regression_Retail.py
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
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "reports" / "figures"
DATA_PATH = ROOT / "data" / "processed" / "retail_price" / "clean_data.csv"

TARGET = "unit_price"
RANDOM_STATE = 42
N_SPLITS = 5

NUMERIC_FEATURES = [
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
]

CATEGORICAL_FEATURES = ["product_category_name"]


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, quantile: float) -> float:
    diff = y_true - y_pred
    return float(np.mean(np.maximum(quantile * diff, (quantile - 1) * diff)))


def build_preprocessor(
    numeric_features: list[str], categories: list[list[str]]
) -> ColumnTransformer:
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
            ("num", numeric, numeric_features),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ],
        verbose_feature_names_out=False,
    )


def add_row(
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

    price = df[TARGET].astype(float)
    y_log = np.log1p(price)
    X_main = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]

    category_counts = X_main["product_category_name"].value_counts()
    reference_category = str(category_counts.index[0])
    category_values = [reference_category] + sorted(
        str(value)
        for value in X_main["product_category_name"].unique()
        if str(value) != reference_category
    )
    categories = [category_values]
    print(f"  опорная категория: {reference_category}")

    cv = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    rows: list[dict[str, object]] = []

    preprocessor = build_preprocessor(NUMERIC_FEATURES, categories)

    # Основные модели без lag_price.
    for model, name in [
        (LinearRegression(), "Линейная регрессия"),
        (RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0, 100.0], cv=3), "Ridge"),
    ]:
        pipeline = Pipeline([("prep", preprocessor), ("model", model)])
        oof_log = cross_val_predict(pipeline, X_main, y_log, cv=cv, n_jobs=-1)
        pred = np.maximum(0, np.expm1(oof_log))
        add_row(
            rows,
            name,
            price.to_numpy(),
            pred,
            r2_log=r2_score(y_log, oof_log),
        )

    # Квантильная регрессия на исходной цене.
    for quantile in [0.1, 0.5, 0.9]:
        pipeline = Pipeline(
            [
                ("prep", preprocessor),
                ("model", QuantileRegressor(quantile=quantile, alpha=0, solver="highs")),
            ]
        )
        oof = cross_val_predict(pipeline, X_main, price, cv=cv, n_jobs=-1)
        pred = np.maximum(0, oof)
        add_row(
            rows,
            f"Квантильная регрессия q={quantile:.1f}",
            price.to_numpy(),
            pred,
            quantile=quantile,
        )

    # Авторегрессионная модель-бенчмарк: те же признаки + lag_price.
    numeric_ar = NUMERIC_FEATURES + ["lag_price"]
    preprocessor_ar = build_preprocessor(numeric_ar, categories)
    X_ar = df[numeric_ar + CATEGORICAL_FEATURES]
    for model, name in [
        (LinearRegression(), "Линейная (с lag_price)"),
        (RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0, 100.0], cv=3), "Ridge (с lag_price)"),
    ]:
        pipeline = Pipeline([("prep", preprocessor_ar), ("model", model)])
        oof_log = cross_val_predict(pipeline, X_ar, y_log, cv=cv, n_jobs=-1)
        pred = np.maximum(0, np.expm1(oof_log))
        add_row(
            rows,
            name,
            price.to_numpy(),
            pred,
            r2_log=r2_score(y_log, oof_log),
            autoregressive=True,
        )

    metrics = pd.DataFrame(rows)
    metrics.to_csv(FIGURES / "regression_retail_metrics.csv", index=False)
    print("\n=== Метрики (5-fold CV) ===")
    print(metrics.round(4).to_string(index=False))

    # Коэффициенты основной линейной модели на полной выборке.
    X_main_prepared = preprocessor.fit_transform(X_main)
    feature_names = list(preprocessor.get_feature_names_out())
    linear = LinearRegression().fit(X_main_prepared, y_log)
    ols = sm.OLS(y_log.to_numpy(), sm.add_constant(X_main_prepared, has_constant="add")).fit()
    pvalues = np.asarray(ols.pvalues)[1:]

    ridge = RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0, 100.0], cv=3).fit(
        X_main_prepared, y_log
    )
    quantile_models = {}
    for quantile in [0.1, 0.5, 0.9]:
        quantile_models[quantile] = QuantileRegressor(
            quantile=quantile, alpha=0, solver="highs"
        ).fit(X_main_prepared, price.to_numpy())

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
    coefficients.to_csv(FIGURES / "regression_retail_coefficients.csv", index=False)

    print("\n=== Топ-15 коэффициентов основной модели ===")
    print(
        coefficients.head(15)[
            ["признак", "линейный коэффициент", "эффект, %", "p-value", "q50"]
        ].round(3).to_string(index=False)
    )

    # Авторегрессионные коэффициенты.
    X_ar_prepared = preprocessor_ar.fit_transform(X_ar)
    ar_names = list(preprocessor_ar.get_feature_names_out())
    ar_linear = LinearRegression().fit(X_ar_prepared, y_log)
    ar_coefficients = pd.DataFrame(
        {
            "признак": ar_names,
            "линейный коэффициент": ar_linear.coef_,
        }
    )
    ar_coefficients["эффект, %"] = (np.exp(ar_coefficients["линейный коэффициент"]) - 1) * 100
    ar_coefficients = ar_coefficients.sort_values(
        "линейный коэффициент", key=abs, ascending=False
    )
    ar_coefficients.to_csv(
        FIGURES / "regression_retail_autoreg_coefficients.csv", index=False
    )
    print("\n=== Авторегрессия: топ-5 коэффициентов ===")
    print(ar_coefficients.head(5).round(3).to_string(index=False))

    # График out-of-fold прогнозов Ridge основной модели.
    ridge_pipeline = Pipeline(
        [("prep", preprocessor), ("model", RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0, 100.0], cv=3))]
    )
    oof_log = cross_val_predict(ridge_pipeline, X_main, y_log, cv=cv, n_jobs=-1)
    pred = np.maximum(0, np.expm1(oof_log))
    limit = float(price.quantile(0.995))
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.scatter(price, pred, alpha=0.6, s=15, color="#4C72B0")
    ax.plot([0, limit], [0, limit], color="#C44E52", linestyle="--", label="идеальный прогноз")
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_xlabel("Фактическая цена")
    ax.set_ylabel("Прогноз Ridge (CV)")
    ax.set_title("Retail Price: факт vs прогноз")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "regression_retail_pred_vs_actual.png", dpi=150)
    plt.close(fig)

    top_coef = coefficients.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top_coef["признак"], top_coef["линейный коэффициент"], color="#4C72B0")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Коэффициент в log(цене)")
    ax.set_title("Retail Price: топ-15 коэффициентов")
    fig.tight_layout()
    fig.savefig(FIGURES / "regression_retail_coefficients.png", dpi=150)
    plt.close(fig)

    print("\nСохранено:")
    print("  reports/figures/regression_retail_metrics.csv")
    print("  reports/figures/regression_retail_coefficients.csv")
    print("  reports/figures/regression_retail_autoreg_coefficients.csv")
    print("  reports/figures/regression_retail_pred_vs_actual.png")
    print("  reports/figures/regression_retail_coefficients.png")


if __name__ == "__main__":
    main()
