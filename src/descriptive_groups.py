"""Шаг 3.2. Цена по категориям, брендам и регионам.

Что делает скрипт:
1. Считает количество, среднее и медиану цены по группам.
2. Сохраняет общую таблицу групп в reports/figures/price_groups.csv.
3. Строит boxplot для топ-групп по числу товаров.

Запуск:  python src/descriptive_groups.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "reports" / "figures"

DATASETS = [
    {
        "name": "Olist",
        "slug": "olist",
        "path": ROOT / "data" / "processed" / "olist" / "clean_data.csv",
        "price": "price",
        "groups": [
            ("категория", "product_category_name_english", 30),
            ("штат покупателя", "customer_state", 30),
            ("штат продавца", "seller_state", 30),
        ],
    },
    {
        "name": "Mercari",
        "slug": "mercari",
        "path": ROOT / "data" / "processed" / "mercari" / "clean_data.csv",
        "price": "price",
        "groups": [
            ("категория", "category_top", 100),
            ("бренд", "brand_name", 100),
        ],
    },
    {
        "name": "Retail Price",
        "slug": "retail",
        "path": ROOT / "data" / "processed" / "retail_price" / "clean_data.csv",
        "price": "unit_price",
        "groups": [
            ("категория", "product_category_name", 1),
        ],
    },
]

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


def group_stats(
    df: pd.DataFrame,
    group_column: str,
    price_column: str,
    dataset_name: str,
    group_name: str,
    min_count: int,
) -> pd.DataFrame:
    """Количество, среднее, медиана и квартили по группам."""
    grouped = (
        df.groupby(group_column, observed=True)[price_column]
        .agg(
            count="size",
            mean="mean",
            median="median",
            q25=lambda s: s.quantile(0.25),
            q75=lambda s: s.quantile(0.75),
        )
        .reset_index()
        .rename(columns={group_column: "group"})
    )
    grouped = grouped[grouped["count"] >= min_count].copy()
    grouped.insert(0, "dataset", dataset_name)
    grouped.insert(1, "group_type", group_name)
    grouped = grouped.sort_values("count", ascending=False)
    return grouped


def plot_box(
    df: pd.DataFrame,
    group_column: str,
    price_column: str,
    title: str,
    output: Path,
    top_n: int,
    min_count: int,
) -> None:
    """Горизонтальный boxplot по log(1 + цена) для топ-групп."""
    counts = df[group_column].value_counts()
    groups = list(counts[counts >= min_count].head(top_n).index)
    data = [
        np.log1p(df.loc[df[group_column] == group, price_column].astype(float))
        for group in groups
    ]

    fig, ax = plt.subplots(figsize=(10, 0.5 * len(groups) + 2.5))
    ax.boxplot(
        data,
        orientation="horizontal",
        tick_labels=groups,
        patch_artist=True,
        boxprops=dict(facecolor="#A6CEE3", edgecolor="#1F4E79"),
        medianprops=dict(color="#C44E52", linewidth=2),
        flierprops=dict(marker=".", markersize=2, alpha=0.3),
    )
    ax.set_xlabel("log(1 + цена)")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    all_groups: list[pd.DataFrame] = []

    for dataset in DATASETS:
        print(f"\n=== {dataset['name']} ===")
        df = pd.read_csv(dataset["path"])

        # Для Mercari категория — иерархический путь: берём верхний уровень.
        if dataset["slug"] == "mercari":
            df["category_top"] = (
                df["category_name"].fillna("unknown").astype(str).str.split("/").str[0]
            )

        for group_name, group_column, min_count in dataset["groups"]:
            stats = group_stats(
                df,
                group_column,
                dataset["price"],
                dataset["name"],
                group_name,
                min_count,
            )
            all_groups.append(stats)
            print(f"\n--- {group_name} (топ-10 по числу товаров) ---")
            print(
                stats.head(10)[
                    ["group", "count", "mean", "median", "q25", "q75"]
                ].round(2).to_string(index=False)
            )

            slug = group_column.replace("_", "-")
            output = FIGURES / f"price_box_{dataset['slug']}_{slug}.png"
            plot_box(
                df,
                group_column,
                dataset["price"],
                f"{dataset['name']}: цена по группе «{group_name}»",
                output,
                top_n=10,
                min_count=min_count,
            )
            print(f"  boxplot: {output.relative_to(ROOT)}")

    table = pd.concat(all_groups, ignore_index=True)
    output = FIGURES / "price_groups.csv"
    table.to_csv(output, index=False)
    print(f"\nТаблица групп: {output.relative_to(ROOT)} ({len(table):,} строк)")


if __name__ == "__main__":
    main()
