"""Шаг 2.1. Загрузка и объединение таблиц Olist.

Аналогия для Java-разработчика:
- каждый CSV — это отдельная таблица;
- ``merge`` — это SQL JOIN;
- ``validate="many_to_one"`` — проверка, что правая таблица не размножит строки
  (аналог проверки уникальности ключа перед JOIN).

Главное правило: после каждого JOIN проверяем, что число строк не изменилось.
Если изменилось — значит, ключ в правой таблице не уникален или JOIN неверный.

Запуск:  python src/merge_load_Olist.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "olist"


def read_csv(name: str) -> pd.DataFrame:
    """Читает один CSV из data/raw/olist."""
    return pd.read_csv(RAW / name)


def require_unique(df: pd.DataFrame, key: str, table_name: str) -> None:
    """Проверяет, что ключ уникален: иначе JOIN размножит строки."""
    duplicates = int(df[key].duplicated().sum())
    if duplicates:
        raise ValueError(f"{table_name}: ключ {key} не уникален, дубликатов: {duplicates}")


def check_coverage(
    left: pd.DataFrame, right: pd.DataFrame, key: str, description: str
) -> int:
    """Сколько строк левой таблицы не найдёт пару в правой."""
    missing = int((~left[key].isin(right[key])).sum())
    print(f"  {description:<38} без пары: {missing:,}")
    return missing


def merge_many_to_one(
    left: pd.DataFrame,
    right: pd.DataFrame,
    on: str,
    name: str,
    log: list[dict[str, object]],
) -> pd.DataFrame:
    """LEFT JOIN, где правая таблица должна иметь уникальный ключ."""
    rows_before = len(left)
    merged = left.merge(
        right,
        on=on,
        how="left",
        validate="many_to_one",
        suffixes=("", f"_{name}"),
    )
    rows_after = len(merged)

    if rows_after != rows_before:
        raise ValueError(
            f"{name}: после JOIN было {rows_before} строк, стало {rows_after}"
        )

    log.append(
        {
            "шаг": name,
            "ключ": on,
            "строк до": rows_before,
            "строк после": rows_after,
            "колонок после": len(merged.columns),
        }
    )
    print(f"  {name:<12} {rows_before:>9,} -> {rows_after:>9,} строк | ключ: {on}")
    return merged


def build_olist_table() -> pd.DataFrame:
    print("Загрузка таблиц Olist...")
    orders = read_csv("olist_orders_dataset.csv")
    items = read_csv("olist_order_items_dataset.csv")
    products = read_csv("olist_products_dataset.csv")
    customers = read_csv("olist_customers_dataset.csv")
    sellers = read_csv("olist_sellers_dataset.csv")
    translation = read_csv("product_category_name_translation.csv")
    payments = read_csv("olist_order_payments_dataset.csv")
    reviews = read_csv("olist_order_reviews_dataset.csv")

    print("\nПроверка уникальности ключей:")
    for df, key, table_name in [
        (orders, "order_id", "orders"),
        (products, "product_id", "products"),
        (customers, "customer_id", "customers"),
        (sellers, "seller_id", "sellers"),
        (translation, "product_category_name", "translation"),
    ]:
        require_unique(df, key, table_name)
        print(f"  {table_name:<12} {key:<25} уникален ({len(df):,} строк)")

    print("\nПроверка покрытия ключей (сколько строк не найдёт пару):")
    check_coverage(items, orders, "order_id", "order_items -> orders")
    check_coverage(items, products, "product_id", "order_items -> products")
    check_coverage(orders, customers, "customer_id", "orders -> customers")
    check_coverage(items, sellers, "seller_id", "order_items -> sellers")

    products_with_category = products.dropna(subset=["product_category_name"])
    check_coverage(
        products_with_category,
        translation,
        "product_category_name",
        "products -> category_translation",
    )
    missing_categories = sorted(
        set(products_with_category["product_category_name"])
        - set(translation["product_category_name"])
    )
    print(f"  Категории без перевода: {missing_categories}")
    print(f"  Товары без категории: {int(products['product_category_name'].isna().sum()):,}")

    # Платежи и отзывы — на уровне заказа, а не позиции.
    # Поэтому сначала сворачиваем их до одной строки на order_id,
    # иначе JOIN размножит позиции заказа.
    payments_agg = (
        payments.groupby("order_id", as_index=False)
        .agg(
            payment_value_sum=("payment_value", "sum"),
            payment_installments_max=("payment_installments", "max"),
            payment_count=("payment_sequential", "count"),
        )
    )
    reviews_agg = (
        reviews.groupby("order_id", as_index=False)
        .agg(
            review_score_mean=("review_score", "mean"),
            review_count=("review_id", "count"),
        )
    )
    require_unique(payments_agg, "order_id", "payments_agg")
    require_unique(reviews_agg, "order_id", "reviews_agg")

    print("\nJOIN-ы (гранулярность: одна строка = одна позиция заказа):")
    log: list[dict[str, object]] = []
    merged = items
    merged = merge_many_to_one(merged, orders, "order_id", "orders", log)
    merged = merge_many_to_one(merged, products, "product_id", "products", log)
    merged = merge_many_to_one(merged, customers, "customer_id", "customers", log)
    merged = merge_many_to_one(merged, sellers, "seller_id", "sellers", log)
    merged = merge_many_to_one(
        merged, translation, "product_category_name", "category_translation", log
    )
    merged = merge_many_to_one(merged, payments_agg, "order_id", "payments", log)
    merged = merge_many_to_one(merged, reviews_agg, "order_id", "reviews", log)

    print("\nЖурнал JOIN:")
    print(pd.DataFrame(log).to_string(index=False))

    print("\nИтоговая таблица:")
    print(f"  строк: {len(merged):,}")
    print(f"  колонок: {len(merged.columns)}")
    print("  колонки:", ", ".join(merged.columns))

    # Проверка гранулярности: одна строка = одна позиция заказа.
    duplicated_items = int(
        merged.duplicated(subset=["order_id", "order_item_id"]).sum()
    )
    print(f"  дубликатов по (order_id, order_item_id): {duplicated_items}")

    print("\nПропуски в ключевых колонках:")
    key_columns = [
        "price",
        "freight_value",
        "customer_state",
        "seller_state",
        "product_category_name",
        "order_status",
        "payment_value_sum",
        "review_score_mean",
    ]
    missing = merged[key_columns].isna().sum()
    print(missing.to_string())
    return merged


def main() -> None:
    df = build_olist_table()

    output_path = ROOT / "data" / "processed" / "olist" / "merged_data.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"\nСохранено: {output_path.relative_to(ROOT)} ({size_mb:.1f} МБ)")


if __name__ == "__main__":
    main()
