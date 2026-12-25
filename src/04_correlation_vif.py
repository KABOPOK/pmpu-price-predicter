"""Шаг 5.1. Корреляции и VIF по числовым признакам.

Для каждого датасета:
1. Считает корреляции Пирсона и Спирмена с log(ценой).
2. Строит тепловые карты.
3. Считает VIF для числовых признаков.
4. Сохраняет таблицы в reports/figures/.

Категориальные признаки (категория, бренд, штат) в VIF не входят:
для них нужен отдельный способ кодирования, он будет на Шаге 6.

Запуск:  python src/04_correlation_vif.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "reports" / "figures"

DATASETS = [
    {
        "name": "Olist",
        "slug": "olist",
        "path": ROOT / "data" / "processed" / "olist" / "clean_data.csv",
        "target": "price",
        "features": [
            "freight_value",
            "product_weight_g",
            "product_length_cm",
            "product_height_cm",
            "product_width_cm",
            "product_photos_qty",
            "product_name_lenght",
            "product_description_lenght",
            "purchase_year",
            "purchase_month",
            "purchase_weekday",
        ],
        "derive_dates": True,
    },
    {
        "name": "Mercari",
        "slug": "mercari",
        "path": ROOT / "data" / "processed" / "mercari" / "clean_data.csv",
        "target": "price",
        "features": [
            "item_condition_id",
            "shipping",
            "name_length",
            "description_length",
        ],
        "derive_name_length": True,
    },
    {
        "name": "Retail Price",
        "slug": "retail",
        "path": ROOT / "data" / "processed" / "retail_price" / "clean_data.csv",
        "target": "unit_price",
        "features": [
            "qty",
            "freight_price",
            "product_name_lenght",
            "product_description_lenght",
            "product_photos_qty",
            "product_weight_g",
            "product_score",
            "customers",
            "weekday",
            "weekend",
            "holiday",
            "month",
            "year",
            "s",
            "volume",
            "comp_1",
            "ps1",
            "fp1",
            "comp_2",
            "ps2",
            "fp2",
            "comp_3",
            "ps3",
            "fp3",
            "lag_price",
        ],
    },
]

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


def load_dataset(dataset: dict[str, object]) -> pd.DataFrame:
    """Загружает данные и добавляет производные числовые признаки."""
    df = pd.read_csv(dataset["path"])

    if dataset.get("derive_dates"):
        purchase = pd.to_datetime(df["order_purchase_timestamp"], errors="coerce")
        df["purchase_year"] = purchase.dt.year
        df["purchase_month"] = purchase.dt.month
        df["purchase_weekday"] = purchase.dt.dayofweek

    if dataset.get("derive_name_length"):
        df["name_length"] = df["name"].astype(str).str.len()

    return df


def correlation_analysis(
    df: pd.DataFrame,
    features: list[str],
    target: str,
    name: str,
    slug: str,
) -> None:
    """Пирсон/Спирмен, тепловые карты и корреляция с целью."""
    data = df[features + [target]].dropna().copy()
    data["log_price"] = np.log1p(data[target].astype(float))
    ordered = features + ["log_price"]

    pearson = data[ordered].corr(method="pearson")
    spearman = data[ordered].corr(method="spearman")
    pearson.to_csv(FIGURES / f"corr_pearson_{slug}.csv")
    spearman.to_csv(FIGURES / f"corr_spearman_{slug}.csv")

    target_table = pd.DataFrame(
        {
            "признак": features,
            "Пирсон с log(ценой)": [pearson.loc["log_price", feature] for feature in features],
            "Спирмен с log(ценой)": [spearman.loc["log_price", feature] for feature in features],
        }
    )
    target_table["|Пирсон|"] = target_table["Пирсон с log(ценой)"].abs()
    target_table = target_table.sort_values("|Пирсон|", ascending=False)
    target_table.to_csv(FIGURES / f"corr_target_{slug}.csv", index=False)

    print(f"\n--- {name}: корреляция с log(ценой) ---")
    print(target_table.head(10).round(3).to_string(index=False))

    for method_name, matrix in [("pearson", pearson), ("spearman", spearman)]:
        count = len(ordered)
        fig, ax = plt.subplots(figsize=(max(6, 0.5 * count + 2), max(5, 0.5 * count + 1)))
        sns.heatmap(
            matrix,
            annot=count <= 14,
            fmt=".2f",
            cmap="RdBu_r",
            center=0,
            vmin=-1,
            vmax=1,
            square=True,
            cbar_kws={"shrink": 0.8},
            ax=ax,
        )
        ax.set_title(f"{name}: корреляции {method_name}")
        fig.tight_layout()
        fig.savefig(FIGURES / f"corr_{method_name}_{slug}.png", dpi=150)
        plt.close(fig)
        print(f"  сохранено: reports/figures/corr_{method_name}_{slug}.png")


def vif_analysis(
    df: pd.DataFrame,
    features: list[str],
    name: str,
    slug: str,
) -> None:
    """VIF для числовых признаков."""
    data = df[features].dropna().copy()
    # Убираем константные признаки: для них VIF не определён.
    constant_columns = [column for column in data.columns if data[column].nunique() <= 1]
    if constant_columns:
        print(f"  константные признаки исключены: {constant_columns}")
        data = data.drop(columns=constant_columns)

    design = add_constant(data, has_constant="add")
    with np.errstate(divide="ignore", invalid="ignore"):
        values = [
            variance_inflation_factor(design.to_numpy(), index)
            for index in range(design.shape[1])
        ]

    result = pd.DataFrame(
        {
            "признак": design.columns,
            "VIF": values,
        }
    )
    result = result[result["признак"] != "const"].copy()
    result["VIF"] = result["VIF"].replace([np.inf, -np.inf], np.nan)
    result = result.sort_values("VIF", ascending=False)
    result.to_csv(FIGURES / f"vif_{slug}.csv", index=False)

    print(f"\n--- {name}: VIF ---")
    print(result.head(15).round(2).to_string(index=False))
    print(f"  VIF > 10: {int((result['VIF'] > 10).sum())}")
    print(f"  VIF > 5:  {int((result['VIF'] > 5).sum())}")


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    for dataset in DATASETS:
        print(f"\n{'=' * 70}")
        print(f"{dataset['name']}")
        print(f"{'=' * 70}")
        df = load_dataset(dataset)
        features = [feature for feature in dataset["features"] if feature in df.columns]
        print(f"Строк: {len(df):,} | числовых признаков: {len(features)}")
        correlation_analysis(
            df,
            features,
            str(dataset["target"]),
            str(dataset["name"]),
            str(dataset["slug"]),
        )
        vif_analysis(df, features, str(dataset["name"]), str(dataset["slug"]))


if __name__ == "__main__":
    main()
