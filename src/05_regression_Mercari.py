"""Шаг 6.2. Регрессия цены Mercari.

Признаки:
- числовые: состояние, доставка, длина названия, длина описания;
- категориальные: бренд (топ-50 + other + withoutBrand), верхний уровень категории.

Модели:
- линейная регрессия на log(1 + цена);
- Ridge(alpha=1.0);
- квантильная регрессия q=0.1, 0.5, 0.9 на исходной цене.

Запуск:  python src/05_regression_Mercari.py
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
from sklearn.linear_model import LinearRegression, QuantileRegressor, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "reports" / "figures"
DATA_PATH = ROOT / "data" / "processed" / "mercari" / "clean_data.csv"

TARGET = "price"
RANDOM_STATE = 42
TEST_SIZE = 0.2
QUANTILE_SAMPLE = 50_000
OLS_SAMPLE = 100_000
TOP_BRANDS = 50

NUMERIC_FEATURES = ["item_condition_id", "shipping", "name_length", "description_length"]
CATEGORICAL_FEATURES = ["brand_group", "category_top"]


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


def main() -> None:
    print(f"Загрузка: {DATA_PATH.relative_to(ROOT)}")
    df = pd.read_csv(
        DATA_PATH,
        usecols=[
            "name",
            "item_condition_id",
            "category_name",
            "brand_name",
            "price",
            "shipping",
            "description_length",
        ],
    )
    print(f"  строк: {len(df):,}")

    df["name_length"] = df["name"].astype(str).str.len()
    df["category_top"] = (
        df["category_name"].fillna("unknown").astype(str).str.split("/").str[0]
    )
    df["brand_group"] = df["brand_name"]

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

    # Топ-50 брендов остаются отдельно, редкие -> other.
    brand_counts = X_train["brand_group"].value_counts()
    reference_brand = str(brand_counts.index[0])
    top_brands = set(brand_counts.head(TOP_BRANDS).index)
    X_train["brand_group"] = X_train["brand_group"].where(
        X_train["brand_group"].isin(top_brands), "other"
    )
    X_test["brand_group"] = X_test["brand_group"].where(
        X_test["brand_group"].isin(top_brands), "other"
    )
    brand_values = [reference_brand] + sorted(
        str(value)
        for value in X_train["brand_group"].unique()
        if str(value) != reference_brand
    )

    category_counts = X_train["category_top"].value_counts()
    reference_category = str(category_counts.index[0])
    category_values = [reference_category] + sorted(
        str(value)
        for value in X_train["category_top"].unique()
        if str(value) != reference_category
    )

    categories = [brand_values, category_values]
    print(f"  опорный бренд: {reference_brand}")
    print(f"  опорная категория: {reference_category}")
    print(f"  брендов после группировки: {len(brand_values)}")
    print(f"  train: {len(X_train):,} | test: {len(X_test):,}")

    prediction_cap = float(price_train.quantile(0.999))
    print(f"  ограничение прогноза (99,9% train): {prediction_cap:.2f}")

    preprocessor = build_preprocessor(categories)
    X_train_prepared = preprocessor.fit_transform(X_train)
    X_test_prepared = preprocessor.transform(X_test)
    feature_names = list(preprocessor.get_feature_names_out())
    print(f"  признаков после кодирования: {len(feature_names)}")

    rows: list[dict[str, object]] = []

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

    ridge = Ridge(alpha=1.0).fit(X_train_prepared, y_train)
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
        alpha=1.0,
        limit=prediction_cap,
    )

    # Квантильная регрессия на исходной цене, подвыборка для скорости.
    rng = np.random.default_rng(RANDOM_STATE)
    sample_size = min(QUANTILE_SAMPLE, len(X_train_prepared))
    sample_index = rng.choice(len(X_train_prepared), size=sample_size, replace=False)
    X_quantile = X_train_prepared[sample_index]
    y_quantile = price_train.to_numpy()[sample_index]
    print(f"  квантильная регрессия: подвыборка {sample_size:,} строк")

    quantile_models: dict[float, QuantileRegressor] = {}
    for quantile in [0.1, 0.5, 0.9]:
        print(f"    обучение квантиля {quantile:.1f}...")
        model = QuantileRegressor(quantile=quantile, alpha=0, solver="highs")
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
    metrics.to_csv(FIGURES / "regression_mercari_metrics.csv", index=False)
    print("\n=== Метрики ===")
    print(metrics.round(4).to_string(index=False))

    # p-value линейной модели — на подвыборке 100 тыс., чтобы не держать OLS на 1,18 млн.
    ols_size = min(OLS_SAMPLE, len(X_train_prepared))
    ols_index = rng.choice(len(X_train_prepared), size=ols_size, replace=False)
    X_ols = sm.add_constant(X_train_prepared[ols_index], has_constant="add")
    ols = sm.OLS(y_train.to_numpy()[ols_index], X_ols).fit()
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
    coefficients.to_csv(FIGURES / "regression_mercari_coefficients.csv", index=False)

    print("\n=== Топ-15 коэффициентов ===")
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
    ax.set_title("Mercari: факт vs прогноз Ridge")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "regression_mercari_pred_vs_actual.png", dpi=150)
    plt.close(fig)

    top_coef = coefficients.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top_coef["признак"], top_coef["линейный коэффициент"], color="#4C72B0")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Коэффициент в log(цене)")
    ax.set_title("Mercari: топ-15 коэффициентов линейной модели")
    fig.tight_layout()
    fig.savefig(FIGURES / "regression_mercari_coefficients.png", dpi=150)
    plt.close(fig)

    print("\nСохранено:")
    print("  reports/figures/regression_mercari_metrics.csv")
    print("  reports/figures/regression_mercari_coefficients.csv")
    print("  reports/figures/regression_mercari_pred_vs_actual.png")
    print("  reports/figures/regression_mercari_coefficients.png")


if __name__ == "__main__":
    main()
