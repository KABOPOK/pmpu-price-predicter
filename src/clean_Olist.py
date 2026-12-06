"""Шаг 2.2. Очистка Olist: удаляем строки с пропусками, смотрим выбросы.

Вход:  data/processed/olist/merged_data.csv
Выход: очищенная таблица в памяти (сохранение — отдельный шаг 2.3)

Правило очистки простое: если в строке есть хотя бы один пропуск,
строка удаляется. Сколько строк удалено и почему — печатается в консоль.

Запуск:  python src/clean_Olist.py
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MERGED_PATH = ROOT / "data" / "processed" / "olist" / "merged_data.csv"
CLEAN_PATH = ROOT / "data" / "processed" / "olist" / "clean_data.csv"

DATE_COLUMNS = [
    "shipping_limit_date",
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]

CATEGORY_COLUMNS = [
    "order_status",
    "product_category_name",
    "product_category_name_english",
    "customer_city",
    "customer_state",
    "seller_city",
    "seller_state",
]


def show_missing(df: pd.DataFrame, title: str) -> None:
    """Печатает поле — сколько строк с пропуском — из скольких — доля."""
    total = len(df)
    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)

    print(f"\n{title} (всего строк: {total:,})")
    if missing.empty:
        print("  Пропусков нет.")
        return

    table = pd.DataFrame(
        {
            "поле": missing.index,
            "строк с пропуском": missing.values,
            "из": total,
            "доля": [f"{count / total:.2%}" for count in missing.values],
        }
    )
    print(table.to_string(index=False))


def convert_types(df: pd.DataFrame) -> pd.DataFrame:
    """Даты — datetime, категории — category."""
    df = df.copy()
    for column in DATE_COLUMNS:
        df[column] = pd.to_datetime(df[column], errors="coerce")
    for column in CATEGORY_COLUMNS:
        df[column] = df[column].astype("category")
    return df


def show_outliers(df: pd.DataFrame) -> None:
    """Показывает выбросы в цене и доставке. Ничего не удаляет."""
    print(f"\nВыбросы (строк после очистки: {len(df):,}; сами выбросы не удалялись)")
    print(
        f"{'поле':<15} {'минимум':>10} {'медиана':>10} "
        f"{'99%':>10} {'максимум':>10} {'> 99,5%':>12}"
    )
    for column in ["price", "freight_value"]:
        threshold = df[column].quantile(0.995)
        count = int((df[column] > threshold).sum())
        print(
            f"{column:<15} {df[column].min():>10.2f} {df[column].median():>10.2f} "
            f"{df[column].quantile(0.99):>10.2f} {df[column].max():>10.2f} "
            f"{count:>12,}"
        )

    late_shipping_limit = int(
        ((df["shipping_limit_date"] - df["order_purchase_timestamp"]).dt.days > 365).sum()
    )
    print(f"  price <= 0:   {int((df['price'] <= 0).sum()):,}")
    print(f"  freight < 0:  {int((df['freight_value'] < 0).sum()):,}")
    print(f"  shipping_limit_date позже покупки более чем на год: {late_shipping_limit:,}")
    print("  Выбросы не удаляем: дорогие товары — реальные данные.")


def main() -> None:
    print(f"Загрузка: {MERGED_PATH.relative_to(ROOT)}")
    df = pd.read_csv(MERGED_PATH)
    print(f"  строк: {len(df):,} | колонок: {len(df.columns)}")

    show_missing(df, "ПРОПУСКИ ДО ОЧИСТКИ")

    rows_before = len(df)
    cleaned = df.dropna().copy()
    rows_after = len(cleaned)
    print(
        f"\nУдалено строк с любым пропуском: {rows_before - rows_after:,} "
        f"({(rows_before - rows_after) / rows_before:.2%})"
    )

    cleaned = convert_types(cleaned)
    show_missing(cleaned, "ПРОПУСКИ ПОСЛЕ ОЧИСТКИ")
    show_outliers(cleaned)

    print("\nИТОГ:")
    print(f"  строк до очистки:    {rows_before:,}")
    print(f"  строк после очистки: {rows_after:,}")
    print(f"  удалено строк:       {rows_before - rows_after:,}")
    print(f"  колонок:             {len(cleaned.columns)}")
    print(f"  полных дубликатов:   {int(cleaned.duplicated().sum()):,}")

    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(CLEAN_PATH, index=False)
    size_mb = CLEAN_PATH.stat().st_size / (1024 * 1024)
    print(f"\nСохранено: {CLEAN_PATH.relative_to(ROOT)} ({size_mb:.1f} МБ)")


if __name__ == "__main__":
    main()
