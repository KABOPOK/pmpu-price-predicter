# Прогноз цены товара по табличным данным

Учебный проект: по табличным данным о товарах и заказах построить модели прогноза цены и выявить факторы, которые влияют на неё значимо.

## Данные

Рассмотрено 5 датасетов Kaggle, для анализа выбрано 3.

| Датасет | Роль | Строк | Цена |
|---|---|---:|---|
| **Olist** | основной | 112 650 позиций заказов | `order_items.price` |
| **Mercari** | второй | 1 482 535 объявлений | `price` |
| **Retail Price** | вспомогательный | 676 | `unit_price` |
| Rossmann | отклонён | 1 017 209 | нет, только `Sales` |
| Walmart | отклонён | 421 570 | нет, только `Weekly_Sales` |

Rossmann и Walmart не используются для прогноза цены: в них есть только выручка магазина, а не цена товара.

### Ссылка на данные

**Архив с датасетами:** [Google Drive](https://drive.google.com/file/d/1vKH0bW2yDMUZFEcZFJwQKGTBAGDX0pyg/view?usp=drive_link)

```bash
tar -xzf data_archive.tar.gz
```

## Что сделано

- Объединены 8 таблиц Olist с проверкой числа строк на каждом `JOIN`.
- Проведена очистка: Olist — удаление строк с пропусками (4,3%), Mercari — группа `withoutBrand`, медианная длина описания, удаление нулевых цен; Retail — минимальная очистка.
- Посчитана описательная статистика цены и распределение `log(price)`.
- Проверены гипотезы H1–H5 о категории, бренде, регионе, длине описания и оценке отзыва.
- Посчитаны корреляции Пирсона и Спирмена, VIF.
- Построены линейная, Ridge и квантильная регрессия.
- Построена классификация ценового сегмента логистической регрессией и случайным лесом.

## Результаты

| Задача | Olist | Mercari | Retail Price |
|---|---:|---:|---:|
| Регрессия, R² log | 0,372 | 0,203 | 0,541 |
| Регрессия, MAE | 65,65 | 14,65 | 33,81 |
| Классификация, accuracy | 0,718 | 0,490 | 0,927 |

Главные факторы цены:

- **бренд** — самый сильный фактор в Mercari (eta² 0,227);
- **категория** — сильный фактор в Olist и Retail (eta² 0,127–0,305);
- **вес, размеры и доставка** — заметны в Olist;
- **цены конкурентов** — заметны в Retail;
- **регион** — статистически значим, но слабый;
- **оценка отзыва** — практического эффекта на цену нет.

Подробные числа — в `reports/report.docx` и `reports/sections/`.

## Структура проекта

```
src/                 код анализа
data/raw/            исходные данные (в git не входят)
data/processed/      очищенные данные (в git не входят)
reports/report.docx  итоговый отчёт
reports/presentation.pptx  презентация
reports/figures/     графики и таблицы результатов
price_project.ipynb  краткая сводка по шагам
price_project-report.ipynb  сводка по разделам отчёта
requirements.txt     зависимости
```

## Запуск

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
tar -xzf data_archive.tar.gz
```

Основной пайплайн:

```bash
python src/merge_load_Olist.py
python src/clean_Olist.py
python src/clean_Mercari.py
python src/clean_Retail.py
python src/02_descriptive.py
python src/03_hypotheses.py
python src/04_correlation_vif.py
python src/05_regression_Olist.py
python src/05_regression_Mercari.py
python src/05_regression_Retail.py
python src/06_classification.py
python src/build_report.py
python src/build_presentation.py
```

## Артефакты

- `reports/report.docx` — отчёт: введение, датасеты, методы, методология, результаты, обсуждение, выводы, источники, приложения.
- `price_project-report.ipynb` — сводка по разделам отчёта с кодом и результатами.

## Окружение

- Python 3.12;
- pandas, numpy, scipy, statsmodels, scikit-learn, matplotlib, seaborn;
- python-docx, python-pptx;
- PyCharm + Virtualenv.

## Источники

16 источников: 11 по методам и 5 по датасетам. Полный список — в `reports/sections/09_sources.md` и `reports/sources.md`.

## Ограничения

- Все выводы — наблюдательные связи, а не доказательство причинности.
- В Olist после очистки остались в основном доставленные заказы.
- В Mercari 42,68% строк без бренда; они выделены в `withoutBrand`.
- В Retail Price всего 676 строк, поэтому выводы по нему осторожнее.
- В Mercari не использованы полные тексты названий и описаний — только их длины.
