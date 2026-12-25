"""Шаг 4.1. H1: средняя цена различается между категориями.

Проверяем на Olist и Retail Price.

Методы:
- ANOVA на log(1 + цена) — сравнение средних, плюс eta²;
- Краскела–Уоллиса на сырой цене — проверка устойчивости к скошенности;
- post-hoc Tukey HSD на log(цена) с поправкой на множественные сравнения.

Запуск:  python src/03_hypotheses.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multicomp import pairwise_tukeyhsd

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "reports" / "figures"
ALPHA = 0.05

DATASETS = [
    {
        "name": "Olist",
        "slug": "olist",
        "path": ROOT / "data" / "processed" / "olist" / "clean_data.csv",
        "price": "price",
        "category": "product_category_name_english",
        "min_count": 30,
        "large_count": 100,
    },
    {
        "name": "Retail Price",
        "slug": "retail",
        "path": ROOT / "data" / "processed" / "retail_price" / "clean_data.csv",
        "price": "unit_price",
        "category": "product_category_name",
        "min_count": 20,
        "large_count": 30,
    },
]


def prepare_groups(
    df: pd.DataFrame, group_column: str, price_column: str, min_count: int
) -> tuple[pd.DataFrame, list[tuple[str, np.ndarray]]]:
    """Оставляет группы с достаточным числом наблюдений."""
    counts = df[group_column].value_counts()
    keep = counts[counts >= min_count].index
    filtered = df[df[group_column].isin(keep)].copy()
    filtered["log_price"] = np.log1p(filtered[price_column].astype(float))

    groups: list[tuple[str, np.ndarray]] = []
    for name, part in filtered.groupby(group_column, observed=True):
        groups.append((str(name), part[price_column].astype(float).to_numpy()))
    groups.sort(key=lambda item: len(item[1]), reverse=True)
    return filtered, groups


def eta_squared(log_groups: list[np.ndarray]) -> float:
    """Доля объяснённой дисперсии log(цены) между группами."""
    values = np.concatenate(log_groups)
    grand_mean = values.mean()
    ss_between = sum(len(group) * (group.mean() - grand_mean) ** 2 for group in log_groups)
    ss_total = ((values - grand_mean) ** 2).sum()
    return float(ss_between / ss_total)


def effect_label(eta: float) -> str:
    if eta < 0.01:
        return "очень малый"
    if eta < 0.06:
        return "малый"
    if eta < 0.14:
        return "средний"
    return "большой"


def tukey_table(filtered: pd.DataFrame, group_column: str) -> pd.DataFrame:
    """Post-hoc Tukey HSD на log(цене)."""
    result = pairwise_tukeyhsd(
        endog=filtered["log_price"].astype(float),
        groups=filtered[group_column].astype(str),
        alpha=ALPHA,
    )
    summary = result.summary()
    table = pd.DataFrame(summary.data[1:], columns=summary.data[0])
    for column in ["meandiff", "p-adj", "lower", "upper"]:
        table[column] = pd.to_numeric(table[column], errors="coerce")
    table["reject"] = table["reject"].astype(str).str.lower().eq("true")
    # В statsmodels meandiff = mean(group2) - mean(group1).
    # Поэтому group1 / group2 = exp(-meandiff).
    table["ratio_group1_to_group2"] = np.exp(-table["meandiff"])

    counts = filtered[group_column].astype(str).value_counts()
    table["count_group1"] = table["group1"].map(counts)
    table["count_group2"] = table["group2"].map(counts)
    return table.sort_values("p-adj")


def run_h1(dataset: dict[str, object]) -> None:
    name = str(dataset["name"])
    df = pd.read_csv(dataset["path"])
    group_column = str(dataset["category"])
    price_column = str(dataset["price"])

    print(f"\n{'=' * 70}")
    print(f"H1: {name} — цена по категориям")
    print(f"{'=' * 70}")

    filtered, groups = prepare_groups(
        df, group_column, price_column, int(dataset["min_count"])
    )
    print(
        f"Категорий в тесте: {len(groups)} | строк: {len(filtered):,} "
        f"({len(filtered) / len(df):.1%} от датасета)"
    )

    raw_groups = [values for _, values in groups]
    log_groups = [np.log1p(values) for _, values in groups]
    labels = [label for label, _ in groups]

    h_stat, p_kruskal = stats.kruskal(*raw_groups)
    f_stat, p_anova = stats.f_oneway(*log_groups)
    eta = eta_squared(log_groups)

    print(f"\nКраскел–Уоллис (сырая цена): H = {h_stat:.2f}, p = {p_kruskal:.4g}")
    print(f"ANOVA (log-цена):           F = {f_stat:.2f}, p = {p_anova:.4g}")
    print(f"Размер эффекта eta²:        {eta:.4f} ({effect_label(eta)})")

    if p_anova < ALPHA:
        print("Вывод: H0 отвергается — средняя log-цена различается между категориями.")
    else:
        print("Вывод: оснований отвергнуть H0 нет.")

    tukey = tukey_table(filtered, group_column)
    significant = int(tukey["reject"].sum())
    print(f"\nTukey HSD: значимых пар {significant} из {len(tukey)}")

    top = tukey.reindex(tukey["meandiff"].abs().sort_values(ascending=False).index).head(5)
    print("Топ-5 различий по |разнице log-цены|:")
    for _, row in top.iterrows():
        print(
            f"  {row['group1']} vs {row['group2']}: "
            f"group1/group2={row['ratio_group1_to_group2']:.2f}, "
            f"p-adj={row['p-adj']:.4g}, значимо={row['reject']}"
        )

    large = tukey[
        (tukey["count_group1"] >= int(dataset["large_count"]))
        & (tukey["count_group2"] >= int(dataset["large_count"]))
    ]
    top_large = large.reindex(
        large["meandiff"].abs().sort_values(ascending=False).index
    ).head(5)
    print(
        f"\nТоп-5 различий среди категорий с >= {dataset['large_count']} товаров:"
    )
    for _, row in top_large.iterrows():
        print(
            f"  {row['group1']} vs {row['group2']}: "
            f"group1/group2={row['ratio_group1_to_group2']:.2f}, "
            f"p-adj={row['p-adj']:.4g}, значимо={row['reject']}"
        )

    group_stats = (
        filtered.groupby(group_column, observed=True)
        .agg(
            count=(price_column, "size"),
            mean=(price_column, "mean"),
            median=(price_column, "median"),
            q25=(price_column, lambda s: s.quantile(0.25)),
            q75=(price_column, lambda s: s.quantile(0.75)),
            mean_log=("log_price", "mean"),
        )
        .reset_index()
        .rename(columns={group_column: "group"})
    )
    group_stats["geometric_mean"] = np.expm1(group_stats["mean_log"])
    group_stats = group_stats.sort_values("count", ascending=False)
    group_stats = group_stats[
        ["group", "count", "mean", "median", "geometric_mean", "q25", "q75"]
    ]

    print("\nТоп-10 категорий по числу товаров:")
    print(group_stats.head(10).round(2).to_string(index=False))

    slug = str(dataset["slug"])
    group_stats.to_csv(FIGURES / f"h1_{slug}_groups.csv", index=False)
    tukey.to_csv(FIGURES / f"h1_{slug}_tukey.csv", index=False)
    print(f"\nСохранено: reports/figures/h1_{slug}_groups.csv")
    print(f"Сохранено: reports/figures/h1_{slug}_tukey.csv")


def format_p(value: float) -> str:
    """Компактная запись p-value: очень малые не печатаем как 0."""
    if value < 0.001:
        return "< 0.001"
    return f"{value:.4g}"


def run_h2() -> None:
    """H2: средняя цена различается между брендами Mercari."""
    path = ROOT / "data" / "processed" / "mercari" / "clean_data.csv"
    df = pd.read_csv(path, usecols=["brand_name", "price"])

    print(f"\n{'=' * 70}")
    print("H2: Mercari — цена по брендам")
    print(f"{'=' * 70}")

    filtered, groups = prepare_groups(df, "brand_name", "price", min_count=100)
    print(
        f"Брендов в тесте: {len(groups)} | строк: {len(filtered):,} "
        f"({len(filtered) / len(df):.1%} от датасета)"
    )

    raw_groups = [values for _, values in groups]
    log_groups = [np.log1p(values) for _, values in groups]

    h_stat, p_kruskal = stats.kruskal(*raw_groups)
    f_stat, p_anova = stats.f_oneway(*log_groups)
    eta = eta_squared(log_groups)

    print(f"\nКраскел–Уоллис (сырая цена): H = {h_stat:.2f}, p = {format_p(p_kruskal)}")
    print(f"ANOVA (log-цена):           F = {f_stat:.2f}, p = {format_p(p_anova)}")
    print(f"Размер эффекта eta²:        {eta:.4f} ({effect_label(eta)})")

    if p_anova < ALPHA:
        print("Вывод: H0 отвергается — средняя log-цена различается между брендами.")
    else:
        print("Вывод: оснований отвергнуть H0 нет.")

    # Проверка устойчивости: без искусственной группы withoutBrand.
    known = filtered[filtered["brand_name"] != "withoutBrand"]
    _, known_groups = prepare_groups(known, "brand_name", "price", min_count=100)
    known_log = [np.log1p(values) for _, values in known_groups]
    known_f, known_p = stats.f_oneway(*known_log)
    known_eta = eta_squared(known_log)
    print(
        f"\nБез withoutBrand: брендов {len(known_groups)}, строк {len(known):,}, "
        f"F = {known_f:.2f}, p = {format_p(known_p)}, eta² = {known_eta:.4f}"
    )

    # Post-hoc только для топ-30 брендов по числу товаров:
    # полный Tukey на 569 брендах даёт слишком много пар.
    top_brands = filtered["brand_name"].value_counts().head(30).index
    top_df = filtered[filtered["brand_name"].isin(top_brands)].copy()
    tukey = tukey_table(top_df, "brand_name")
    significant = int(tukey["reject"].sum())
    print(
        f"\nTukey HSD (топ-30 брендов): значимых пар "
        f"{significant} из {len(tukey)}"
    )

    top = tukey.reindex(tukey["meandiff"].abs().sort_values(ascending=False).index).head(5)
    print("Топ-5 различий по |разнице log-цены|:")
    for _, row in top.iterrows():
        print(
            f"  {row['group1']} vs {row['group2']}: "
            f"group1/group2={row['ratio_group1_to_group2']:.2f}, "
            f"p-adj={format_p(row['p-adj'])}, значимо={row['reject']}"
        )

    group_stats = (
        filtered.groupby("brand_name", observed=True)
        .agg(
            count=("price", "size"),
            mean=("price", "mean"),
            median=("price", "median"),
            q25=("price", lambda s: s.quantile(0.25)),
            q75=("price", lambda s: s.quantile(0.75)),
            mean_log=("log_price", "mean"),
        )
        .reset_index()
        .rename(columns={"brand_name": "group"})
    )
    group_stats["geometric_mean"] = np.expm1(group_stats["mean_log"])
    group_stats = group_stats.sort_values("count", ascending=False)
    group_stats = group_stats[
        ["group", "count", "mean", "median", "geometric_mean", "q25", "q75"]
    ]

    print("\nТоп-10 брендов по числу товаров:")
    print(group_stats.head(10).round(2).to_string(index=False))
    print("\nТоп-10 брендов по медианной цене (среди 569 брендов):")
    print(
        group_stats.sort_values("median", ascending=False)
        .head(10)
        .round(2)
        .to_string(index=False)
    )

    group_stats.to_csv(FIGURES / "h2_mercari_groups.csv", index=False)
    tukey.to_csv(FIGURES / "h2_mercari_tukey.csv", index=False)
    print("\nСохранено: reports/figures/h2_mercari_groups.csv")
    print("Сохранено: reports/figures/h2_mercari_tukey.csv")


def run_h3_part(
    df: pd.DataFrame,
    group_column: str,
    label: str,
    slug: str,
    top_n: int,
) -> None:
    """Одна часть H3: ANOVA/Kruskal + Tukey по штатам."""
    print(f"\n--- {label} ---")
    filtered, groups = prepare_groups(df, group_column, "price", min_count=100)
    print(
        f"Штатов в тесте: {len(groups)} | строк: {len(filtered):,} "
        f"({len(filtered) / len(df):.1%} от датасета)"
    )

    raw_groups = [values for _, values in groups]
    log_groups = [np.log1p(values) for _, values in groups]

    h_stat, p_kruskal = stats.kruskal(*raw_groups)
    f_stat, p_anova = stats.f_oneway(*log_groups)
    eta = eta_squared(log_groups)

    print(f"Краскел–Уоллис: H = {h_stat:.2f}, p = {format_p(p_kruskal)}")
    print(f"ANOVA (log-цена): F = {f_stat:.2f}, p = {format_p(p_anova)}")
    print(f"eta²: {eta:.4f} ({effect_label(eta)})")

    if p_anova < ALPHA:
        print("Вывод: H0 отвергается — средняя log-цена различается между штатами.")
    else:
        print("Вывод: оснований отвергнуть H0 нет.")

    top_groups = filtered[group_column].value_counts().head(top_n).index
    top_df = filtered[filtered[group_column].isin(top_groups)].copy()
    tukey = tukey_table(top_df, group_column)
    significant = int(tukey["reject"].sum())
    print(f"Tukey HSD (топ-{top_n} штатов): значимых пар {significant} из {len(tukey)}")

    top = tukey.reindex(tukey["meandiff"].abs().sort_values(ascending=False).index).head(5)
    print("Топ-5 различий по |разнице log-цены|:")
    for _, row in top.iterrows():
        print(
            f"  {row['group1']} vs {row['group2']}: "
            f"group1/group2={row['ratio_group1_to_group2']:.2f}, "
            f"p-adj={format_p(row['p-adj'])}, значимо={row['reject']}"
        )

    group_stats = (
        filtered.groupby(group_column, observed=True)
        .agg(
            count=("price", "size"),
            mean=("price", "mean"),
            median=("price", "median"),
            q25=("price", lambda s: s.quantile(0.25)),
            q75=("price", lambda s: s.quantile(0.75)),
            mean_log=("log_price", "mean"),
        )
        .reset_index()
        .rename(columns={group_column: "group"})
    )
    group_stats["geometric_mean"] = np.expm1(group_stats["mean_log"])
    group_stats = group_stats.sort_values("count", ascending=False)
    group_stats = group_stats[
        ["group", "count", "mean", "median", "geometric_mean", "q25", "q75"]
    ]

    print("\nТоп-10 штатов по числу товаров:")
    print(group_stats.head(10).round(2).to_string(index=False))
    print("\nТоп-10 штатов по медианной цене:")
    print(
        group_stats.sort_values("median", ascending=False)
        .head(10)
        .round(2)
        .to_string(index=False)
    )

    group_stats.to_csv(FIGURES / f"h3_olist_{slug}_groups.csv", index=False)
    tukey.to_csv(FIGURES / f"h3_olist_{slug}_tukey.csv", index=False)
    print(f"Сохранено: reports/figures/h3_olist_{slug}_groups.csv")
    print(f"Сохранено: reports/figures/h3_olist_{slug}_tukey.csv")


def run_h3() -> None:
    """H3: средняя цена различается между регионами Olist."""
    path = ROOT / "data" / "processed" / "olist" / "clean_data.csv"
    df = pd.read_csv(path, usecols=["price", "customer_state", "seller_state"])

    print(f"\n{'=' * 70}")
    print("H3: Olist — цена по регионам")
    print(f"{'=' * 70}")

    run_h3_part(
        df,
        "customer_state",
        "Штат покупателя",
        "customer",
        top_n=15,
    )
    run_h3_part(
        df,
        "seller_state",
        "Штат продавца",
        "seller",
        top_n=10,
    )


def run_two_group_test(
    df: pd.DataFrame,
    group_column: str,
    price_column: str,
    title: str,
    hypothesis: str,
    slug: str,
    groups_order: list[str],
    results: list[dict[str, object]],
) -> None:
    """Сравнение двух групп: Welch t-test на log(цене) + Манн–Уитни."""
    part = df[[group_column, price_column]].dropna().copy()
    g1 = part.loc[part[group_column] == groups_order[0], price_column].astype(float)
    g2 = part.loc[part[group_column] == groups_order[1], price_column].astype(float)

    if len(g1) == 0 or len(g2) == 0:
        raise ValueError(f"{title}: одна из групп пустая")

    log1 = np.log1p(g1)
    log2 = np.log1p(g2)

    t_result = stats.ttest_ind(log1, log2, equal_var=False)
    u_result = stats.mannwhitneyu(g1, g2, alternative="two-sided")

    # eta² для двух групп через t-статистику и степени свободы Уэлча.
    v1 = log1.var(ddof=1) / len(log1)
    v2 = log2.var(ddof=1) / len(log2)
    df_welch = (v1 + v2) ** 2 / (v1**2 / (len(log1) - 1) + v2**2 / (len(log2) - 1))
    t_stat = float(t_result.statistic)
    eta = t_stat**2 / (t_stat**2 + df_welch)

    # Cohen's d по log(цене).
    s_pooled = np.sqrt(
        ((len(log1) - 1) * log1.var(ddof=1) + (len(log2) - 1) * log2.var(ddof=1))
        / (len(log1) + len(log2) - 2)
    )
    cohens_d = (log1.mean() - log2.mean()) / s_pooled if s_pooled else np.nan

    # Ранг-бизериальный эффект для Манна–Уитни.
    rank_biserial = 1 - 2 * float(u_result.statistic) / (len(g1) * len(g2))

    stats_rows = []
    for group_name, values in [(groups_order[0], g1), (groups_order[1], g2)]:
        log_values = np.log1p(values)
        stats_rows.append(
            {
                "гипотеза": hypothesis,
                "датасет": title,
                "группа": group_name,
                "строк": len(values),
                "среднее": values.mean(),
                "медиана": values.median(),
                "геометрическое среднее": np.expm1(log_values.mean()),
                "q25": values.quantile(0.25),
                "q75": values.quantile(0.75),
            }
        )
    groups_df = pd.DataFrame(stats_rows)
    groups_df.to_csv(FIGURES / f"{hypothesis.lower()}_{slug}_groups.csv", index=False)

    print(f"\n--- {title} ---")
    print(groups_df.round(2).to_string(index=False))
    print(f"Welch t-test на log(цене): t = {t_stat:.2f}, p = {format_p(t_result.pvalue)}")
    print(f"Манн–Уитни (сырая цена):  U = {u_result.statistic:,.0f}, p = {format_p(u_result.pvalue)}")
    print(f"eta² = {eta:.4f} ({effect_label(eta)}), Cohen's d = {cohens_d:.3f}")
    print(f"Ранг-бизериальный эффект = {abs(rank_biserial):.3f}")

    direction = "выше" if g1.median() > g2.median() else "ниже"
    print(
        f"Медиана «{groups_order[0]}» {direction} медианы «{groups_order[1]}»: "
        f"{g1.median():.2f} против {g2.median():.2f}"
    )

    results.append(
        {
            "гипотеза": hypothesis,
            "датасет": title,
            "группа 1": groups_order[0],
            "группа 2": groups_order[1],
            "медиана 1": g1.median(),
            "медиана 2": g2.median(),
            "p t-test": float(t_result.pvalue),
            "p Манн–Уитни": float(u_result.pvalue),
            "eta²": eta,
            "Cohen's d": cohens_d,
            "ранг-бизериальный": abs(rank_biserial),
        }
    )


def run_h4() -> None:
    """H4: короткое vs длинное описание."""
    print(f"\n{'=' * 70}")
    print("H4: цена и длина описания")
    print(f"{'=' * 70}")

    datasets = [
        {
            "name": "Olist",
            "slug": "olist",
            "path": ROOT / "data" / "processed" / "olist" / "clean_data.csv",
            "price": "price",
            "description": "product_description_lenght",
        },
        {
            "name": "Mercari",
            "slug": "mercari",
            "path": ROOT / "data" / "processed" / "mercari" / "clean_data.csv",
            "price": "price",
            "description": "description_length",
            "skip_placeholders": True,
        },
        {
            "name": "Retail Price",
            "slug": "retail",
            "path": ROOT / "data" / "processed" / "retail_price" / "clean_data.csv",
            "price": "unit_price",
            "description": "product_description_lenght",
        },
    ]

    results: list[dict[str, object]] = []
    for dataset in datasets:
        columns = [dataset["price"], dataset["description"]]
        if dataset.get("skip_placeholders"):
            columns.append("item_description")
        df = pd.read_csv(dataset["path"], usecols=columns)

        if dataset.get("skip_placeholders"):
            before = len(df)
            df = df[df["item_description"].notna()].copy()
            print(
                f"\n{dataset['name']}: исключено заглушек описания "
                f"{before - len(df):,}; осталось {len(df):,}"
            )

        median = float(df[dataset["description"]].median())
        df["description_group"] = np.where(
            df[dataset["description"]] <= median, "короткое", "длинное"
        )
        print(f"\n{dataset['name']}: медиана длины описания = {median:.0f}")

        run_two_group_test(
            df,
            "description_group",
            dataset["price"],
            dataset["name"],
            "H4",
            dataset["slug"],
            ["короткое", "длинное"],
            results,
        )

    pd.DataFrame(results).to_csv(FIGURES / "h4_results.csv", index=False)
    print("\nСохранено: reports/figures/h4_results.csv")


def run_h5() -> None:
    """H5: высокая vs низкая оценка отзыва в Olist."""
    print(f"\n{'=' * 70}")
    print("H5: цена и оценка отзыва (Olist)")
    print(f"{'=' * 70}")

    path = ROOT / "data" / "processed" / "olist" / "clean_data.csv"
    df = pd.read_csv(path, usecols=["price", "review_score_mean"])
    score = df["review_score_mean"]

    df["review_group"] = np.select(
        [
            (score >= 1.0) & (score <= 4.5),
            (score >= 4.7) & (score <= 5.0),
        ],
        ["низкая (1,0–4,5)", "высокая (4,7–5,0)"],
        default=None,
    )
    print("Строк в группах:")
    print(df["review_group"].value_counts(dropna=False).to_string())
    print(
        "Исключено (4,5 < оценка < 4,7): "
        f"{int(df['review_group'].isna().sum()):,}"
    )

    results: list[dict[str, object]] = []
    run_two_group_test(
        df,
        "review_group",
        "price",
        "Olist",
        "H5",
        "olist",
        ["низкая (1,0–4,5)", "высокая (4,7–5,0)"],
        results,
    )
    pd.DataFrame(results).to_csv(FIGURES / "h5_results.csv", index=False)
    print("\nСохранено: reports/figures/h5_results.csv")


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    for dataset in DATASETS:
        run_h1(dataset)
    run_h2()
    run_h3()
    run_h4()
    run_h5()


if __name__ == "__main__":
    main()
