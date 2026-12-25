# 10. Приложения

## 10.1. Структура проекта

- `README.md` — план работ, статусы шагов и правила git;
- `requirements.txt` — зависимости Python;
- `data/raw/` — исходные данные Kaggle, в git не попадают;
- `data/processed/` — очищенные таблицы, в git не попадают;
- `src/merge_load_Olist.py` — загрузка и JOIN таблиц Olist;
- `src/clean_Olist.py` — очистка Olist;
- `src/clean_Mercari.py` — очистка Mercari;
- `src/clean_Retail.py` — очистка Retail Price;
- `src/02_descriptive.py` — общая статистика цены;
- `src/descriptive_groups.py` — цена по группам;
- `src/03_hypotheses.py` — проверка H1–H5;
- `src/04_correlation_vif.py` — корреляции и VIF;
- `src/05_regression_Olist.py` — регрессия Olist;
- `src/05_regression_Mercari.py` — регрессия Mercari;
- `src/05_regression_Retail.py` — регрессия Retail;
- `src/06_classification.py` — классификация ценового сегмента;
- `src/build_report.py` — сборка DOCX из `reports/sections/*.md`;
- `src/build_presentation.py` — сборка PPTX;
- `reports/sections/` — исходники разделов отчёта;
- `reports/figures/` — графики и таблицы результатов;
- `reports/report.docx` — итоговый отчёт;
- `reports/presentation.pptx` — итоговая презентация.

## 10.2. Как воспроизвести

1. Установить зависимости: `pip install -r requirements.txt`.
2. Положить исходные CSV в `data/raw/`.
3. Собрать таблицу Olist: `python src/merge_load_Olist.py`.
4. Очистить данные: `python src/clean_Olist.py`, `python src/clean_Mercari.py`, `python src/clean_Retail.py`.
5. Построить статистику: `python src/02_descriptive.py`, `python src/descriptive_groups.py`.
6. Проверить гипотезы: `python src/03_hypotheses.py`.
7. Посчитать корреляции и VIF: `python src/04_correlation_vif.py`.
8. Обучить регрессию: `python src/05_regression_Olist.py`, `python src/05_regression_Mercari.py`, `python src/05_regression_Retail.py`.
9. Обучить классификацию: `python src/06_classification.py`.
10. Собрать отчёт и презентацию: `python src/build_report.py`, `python src/build_presentation.py`.

## 10.3. Итоговые таблицы

| Датасет | Файл | Строк × колонок |
|---|---|---:|
| Olist | `data/processed/olist/clean_data.csv` | 107 803 × 35 |
| Mercari | `data/processed/mercari/clean_data.csv` | 1 481 661 × 9 |
| Retail Price | `data/processed/retail_price/clean_data.csv` | 676 × 30 |

## 10.4. Ключевые фрагменты кода

- Проверка, что JOIN не размножил строки: перед каждым `merge` проверяется уникальность ключа, после — число строк. Если оно изменилось, скрипт выбрасывает ошибку.
- Очистка Olist: `df.dropna()` удаляет 4 847 строк с любым пропуском; после этого остаётся 107 803 строки.
- Очистка Mercari: пустой бренд заменяется на `withoutBrand`, заглушки описания — на медианную длину 92, цена `<= 0` удаляется.
- Регрессия: цель `log1p(price)`, категориальные признаки кодируются one-hot, редкие категории объединяются в `other`.
- Квантильная регрессия: `QuantileRegressor` для q = 0,1, 0,5, 0,9; для Olist и Mercari — подвыборка 50 тыс. строк.
- Классификация: терцили цены, логистическая регрессия и случайный лес, метрики accuracy/precision/recall/F1.

## 10.5. Дополнительные материалы

- `reports/figures/` содержит все графики: распределения цены, boxplot по группам, тепловые карты корреляций, матрицы ошибок, факт vs прогноз.
- Таблицы коэффициентов, VIF, метрик и важности признаков сохранены в CSV в той же папке.
- Полный список источников — в разделе 9.
- Полный список решений по очистке — в разделе 5.4.

## 10.6. Ограничения воспроизводимости

- Исходные данные Kaggle не коммитятся из-за размера; их нужно скачать отдельно.
- Обработанные CSV также исключены из git; они восстанавливаются скриптами.
- Для Mercari используется подвыборка 300 тыс. строк в классификации и 50 тыс. в квантильной регрессии; результаты могут немного меняться при другом `random_state`.
