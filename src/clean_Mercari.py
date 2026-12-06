"""Шаг 2.4. Очистка Mercari.

Вход:  data/raw/mercari/train.tsv
Выход: data/processed/mercari/clean_data.csv

Правила:
- цена <= 0 удаляется (нельзя прогнозировать и брать log(price));
- пустой бренд -> отдельная группа "withoutBrand";
- пустая категория -> "unknown";
- заглушка "No description yet" и NaN в описании -> длина = медиана
  длины реальных описаний, а не 0;
- выбросы цены не удаляются.

Запуск:  python src/clean_Mercari.py
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "data" / "raw" / "mercari" / "train.tsv"
CLEAN_PATH = ROOT / "data" / "processed" / "mercari" / "clean_data.csv"


def show_price_outliers(df: pd.DataFrame) -> None:
    """Показывает распределение цены и верхние 0,5%."""
    print("\nЦена (выбросы не удаляем):")
    print(
        df["price"]
        .describe(percentiles=[0.5, 0.99, 0.995])
        .round(2)
        .to_string()
    )
    threshold = df["price"].quantile(0.995)
    print(f"  порог 99,5%: {threshold:.2f}")
    print(f"  строк выше порога: {int((df['price'] > threshold).sum()):,}")
    print(f"  price <= 0: {int((df['price'] <= 0).sum()):,}")


def clean_mercari(df: pd.DataFrame) -> pd.DataFrame:
    rows_before = len(df)

    # Цена 0 не подходит для прогноза и логарифма.
    zero_price = int((df["price"] <= 0).sum())
    df = df[df["price"] > 0].copy()
    print(f"Удалено строк с price <= 0: {zero_price:,}")

    # Описание: заглушка/NaN — это отсутствие текста.
    # Длину восстанавливаем медианой реальных описаний.
    placeholder = df["item_description"].isna() | df["item_description"].eq(
        "No description yet"
    )
    real_description = df.loc[~placeholder, "item_description"].astype(str)
    median_length = int(real_description.str.len().median())

    df["description_length"] = df["item_description"].str.len()
    df.loc[placeholder, "description_length"] = median_length
    df.loc[placeholder, "item_description"] = ""

    # Бренд не указан — отдельная группа, а не удаление строки.
    brand_missing = int(df["brand_name"].isna().sum())
    df["brand_name"] = df["brand_name"].fillna("withoutBrand")

    # Категория не указана — "unknown".
    category_missing = int(df["category_name"].isna().sum())
    df["category_name"] = df["category_name"].fillna("unknown")

    df["item_condition_id"] = df["item_condition_id"].astype("int64")
    df["shipping"] = df["shipping"].astype("int64")

    print(f"Заглушек/NaN в описании: {int(placeholder.sum()):,}")
    print(f"Медианная длина реального описания: {median_length}")
    print(f"Бренд не указан -> withoutBrand: {brand_missing:,}")
    print(f"Категория не указана -> unknown: {category_missing:,}")

    print(f"\nСтрок до очистки:    {rows_before:,}")
    print(f"Строк после очистки: {len(df):,}")
    print(f"Удалено строк:       {rows_before - len(df):,}")
    print(f"Колонок:             {len(df.columns)}")
    print(f"Полных дубликатов:   {int(df.duplicated().sum()):,}")
    print(f"Пропусков:           {int(df.isna().sum().sum()):,}")

    print("\nБренд withoutBrand:")
    print(f"  строк: {int((df['brand_name'] == 'withoutBrand').sum()):,}")
    print(f"  медианная цена: {df.loc[df['brand_name'] == 'withoutBrand', 'price'].median():.2f}")

    show_price_outliers(df)
    return df


def main() -> None:
    print(f"Загрузка: {RAW_PATH.relative_to(ROOT)}")
    df = pd.read_csv(RAW_PATH, sep="\t")
    print(f"  строк: {len(df):,} | колонок: {len(df.columns)}")

    cleaned = clean_mercari(df)

    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(CLEAN_PATH, index=False)
    size_mb = CLEAN_PATH.stat().st_size / (1024 * 1024)
    print(f"\nСохранено: {CLEAN_PATH.relative_to(ROOT)} ({size_mb:.1f} МБ)")


if __name__ == "__main__":
    main()
