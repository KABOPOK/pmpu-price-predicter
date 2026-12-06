"""Шаг 2.4. Очистка Retail Price Optimization.

Вход:  data/raw/retail_price/retail_price.csv
Выход: data/processed/retail_price/clean_data.csv

Здесь пропусков и дубликатов нет, поэтому очистка минимальная:
- привести месяц к дате;
- проверить отрицательные/нулевые значения;
- проверить выбросы.

Запуск:  python src/clean_Retail.py
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "data" / "raw" / "retail_price" / "retail_price.csv"
CLEAN_PATH = ROOT / "data" / "processed" / "retail_price" / "clean_data.csv"


def main() -> None:
    print(f"Загрузка: {RAW_PATH.relative_to(ROOT)}")
    df = pd.read_csv(RAW_PATH)
    print(f"  строк: {len(df):,} | колонок: {len(df.columns)}")

    print("\nПропуски:", int(df.isna().sum().sum()))
    print("Дубликаты:", int(df.duplicated().sum()))
    print(
        "Дубликаты по (product_id, month_year):",
        int(df.duplicated(subset=["product_id", "month_year"]).sum()),
    )

    df["month_year"] = pd.to_datetime(df["month_year"], format="%d-%m-%Y")

    print("\nЧисловые поля: минимум / максимум / отрицательных")
    for column in df.select_dtypes("number").columns:
        print(
            f"  {column:<28} {df[column].min():>10.2f} "
            f"{df[column].max():>10.2f} {int((df[column] < 0).sum()):>12,}"
        )

    print("\nЦена unit_price:")
    print(
        df["unit_price"]
        .describe(percentiles=[0.5, 0.99, 0.995])
        .round(2)
        .to_string()
    )
    print(f"  unit_price <= 0: {int((df['unit_price'] <= 0).sum()):,}")
    print(f"  qty <= 0:        {int((df['qty'] <= 0).sum()):,}")

    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_PATH, index=False)
    size_kb = CLEAN_PATH.stat().st_size / 1024
    print(f"\nСохранено: {CLEAN_PATH.relative_to(ROOT)} ({size_kb:.1f} КБ)")


if __name__ == "__main__":
    main()
