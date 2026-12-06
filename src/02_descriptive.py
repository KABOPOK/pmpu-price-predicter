"""Шаг 3.1. Описательная статистика цены.

Что делает скрипт:
1. Загружает очищенные таблицы трёх датасетов.
2. Считает описательные статистики цены: среднее, медиана, разброс,
   квантили, асимметрия.
3. Строит гистограммы цены и log(1 + цена).
4. Сохраняет таблицу статистик и графики в reports/figures/.

Запуск:  python src/02_descriptive.py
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
    },
    {
        "name": "Mercari",
        "slug": "mercari",
        "path": ROOT / "data" / "processed" / "mercari" / "clean_data.csv",
        "price": "price",
    },
    {
        "name": "Retail Price",
        "slug": "retail",
        "path": ROOT / "data" / "processed" / "retail_price" / "clean_data.csv",
        "price": "unit_price",
    },
]

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


def price_stats(df: pd.DataFrame, column: str) -> dict[str, float]:
    """Описательные статистики цены и логарифма цены."""
    price = df[column].astype(float)
    log_price = np.log1p(price)
    quantiles = price.quantile([0.25, 0.5, 0.75, 0.9, 0.95, 0.99])

    return {
        "строк": len(price),
        "среднее": price.mean(),
        "стандартное отклонение": price.std(),
        "минимум": price.min(),
        "25%": quantiles.loc[0.25],
        "медиана": quantiles.loc[0.5],
        "75%": quantiles.loc[0.75],
        "90%": quantiles.loc[0.9],
        "95%": quantiles.loc[0.95],
        "99%": quantiles.loc[0.99],
        "максимум": price.max(),
        "асимметрия": price.skew(),
        "log-среднее": log_price.mean(),
        "log-медиана": log_price.median(),
        "log-стандартное отклонение": log_price.std(),
        "log-асимметрия": log_price.skew(),
    }


def plot_price(df: pd.DataFrame, column: str, name: str, slug: str) -> Path:
    """Две панели: обычная цена и логарифм цены."""
    price = df[column].astype(float)
    log_price = np.log1p(price)
    q995 = price.quantile(0.995)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    axes[0].hist(price, bins=60, color="#4C72B0", edgecolor="white")
    axes[0].axvline(price.mean(), color="#C44E52", linestyle="--", label=f"Среднее {price.mean():.2f}")
    axes[0].axvline(price.median(), color="#55A868", linestyle="--", label=f"Медиана {price.median():.2f}")
    axes[0].set_xlim(price.min(), q995)
    axes[0].set_title(f"{name}: распределение цены")
    axes[0].set_xlabel("Цена")
    axes[0].set_ylabel("Число строк")
    axes[0].legend()

    axes[1].hist(log_price, bins=60, color="#55A868", edgecolor="white")
    axes[1].axvline(log_price.mean(), color="#C44E52", linestyle="--", label=f"Среднее {log_price.mean():.2f}")
    axes[1].axvline(log_price.median(), color="#4C72B0", linestyle="--", label=f"Медиана {log_price.median():.2f}")
    axes[1].set_title(f"{name}: log(1 + цена)")
    axes[1].set_xlabel("log(1 + цена)")
    axes[1].set_ylabel("Число строк")
    axes[1].legend()

    fig.tight_layout()
    output = FIGURES / f"price_hist_{slug}.png"
    fig.savefig(output, dpi=150)
    plt.close(fig)
    print(f"  график: {output.relative_to(ROOT)}")
    return output


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []

    for dataset in DATASETS:
        print(f"\n=== {dataset['name']} ===")
        df = pd.read_csv(dataset["path"])
        column = dataset["price"]
        print(f"  файл: {dataset['path'].relative_to(ROOT)}")
        print(f"  строк: {len(df):,} | пропусков в цене: {int(df[column].isna().sum())}")

        stats = price_stats(df, column)
        rows.append({"датасет": dataset["name"], **stats})

        for key, value in stats.items():
            if key == "строк":
                continue
            print(f"  {key:<28} {value:>12,.2f}")

        plot_price(df, column, dataset["name"], dataset["slug"])

    table = pd.DataFrame(rows)
    output = FIGURES / "price_stats.csv"
    table.to_csv(output, index=False)
    print(f"\nТаблица статистик: {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
