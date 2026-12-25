"""Сборка презентации reports/presentation.pptx.

Запуск:  python src/build_presentation.py
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "reports" / "figures"
OUTPUT = ROOT / "reports" / "presentation.pptx"

DARK = RGBColor(0x1F, 0x38, 0x64)
BLUE = RGBColor(0x2E, 0x75, 0xB6)
LIGHT = RGBColor(0xEA, 0xF1, 0xF8)
GRAY = RGBColor(0x59, 0x59, 0x59)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

FONT = "Arial"


def set_background(slide, color: RGBColor = WHITE) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_top_bar(slide, color: RGBColor = BLUE) -> None:
    shape = slide.shapes.add_shape(
        1, Inches(0), Inches(0), Inches(13.333), Inches(0.12)
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()


def add_title(slide, text: str) -> None:
    box = slide.shapes.add_textbox(Inches(0.6), Inches(0.35), Inches(12.1), Inches(0.8))
    frame = box.text_frame
    frame.word_wrap = True
    paragraph = frame.paragraphs[0]
    run = paragraph.add_run()
    run.text = text
    run.font.name = FONT
    run.font.size = Pt(28)
    run.font.bold = True
    run.font.color.rgb = DARK


def add_bullets(
    slide,
    items: list[str],
    left: float = 0.8,
    top: float = 1.5,
    width: float = 11.8,
    height: float = 5.4,
    size: int = 18,
) -> None:
    box = slide.shapes.add_textbox(
        Inches(left), Inches(top), Inches(width), Inches(height)
    )
    frame = box.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = MSO_ANCHOR.TOP
    for index, item in enumerate(items):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.text = f"• {item}"
        paragraph.space_after = Pt(8)
        for run in paragraph.runs:
            run.font.name = FONT
            run.font.size = Pt(size)
            run.font.color.rgb = GRAY


def add_table(
    slide,
    headers: list[str],
    rows: list[list[str]],
    left: float = 0.7,
    top: float = 1.5,
    width: float = 11.9,
    height: float = 3.5,
    font_size: int = 12,
) -> None:
    shape = slide.shapes.add_table(
        len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height)
    )
    table = shape.table
    for column in range(len(headers)):
        table.columns[column].width = Inches(width / len(headers))

    for column, header in enumerate(headers):
        cell = table.cell(0, column)
        cell.text = header
        cell.fill.solid()
        cell.fill.fore_color.rgb = DARK
        for paragraph in cell.text_frame.paragraphs:
            for run in paragraph.runs:
                run.font.name = FONT
                run.font.size = Pt(font_size)
                run.font.bold = True
                run.font.color.rgb = WHITE

    for row_index, row in enumerate(rows, start=1):
        for column, value in enumerate(row):
            cell = table.cell(row_index, column)
            cell.text = str(value)
            cell.fill.solid()
            cell.fill.fore_color.rgb = LIGHT if row_index % 2 == 0 else WHITE
            for paragraph in cell.text_frame.paragraphs:
                for run in paragraph.runs:
                    run.font.name = FONT
                    run.font.size = Pt(font_size)
                    run.font.color.rgb = GRAY


def add_note(slide, text: str, top: float = 6.7) -> None:
    box = slide.shapes.add_textbox(Inches(0.8), Inches(top), Inches(11.8), Inches(0.4))
    paragraph = box.text_frame.paragraphs[0]
    run = paragraph.add_run()
    run.text = text
    run.font.name = FONT
    run.font.size = Pt(11)
    run.font.italic = True
    run.font.color.rgb = GRAY


def add_image(slide, path: Path, left: float, top: float, width: float) -> None:
    if path.exists():
        slide.shapes.add_picture(str(path), Inches(left), Inches(top), width=Inches(width))


def new_slide(prs: Presentation):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide)
    add_top_bar(slide)
    return slide


def build() -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # 1. Титульный
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide, DARK)
    box = slide.shapes.add_textbox(Inches(0.8), Inches(1.8), Inches(11.7), Inches(1.8))
    frame = box.text_frame
    frame.word_wrap = True
    paragraph = frame.paragraphs[0]
    run = paragraph.add_run()
    run.text = "Прогноз цены товара по табличным данным"
    run.font.name = FONT
    run.font.size = Pt(38)
    run.font.bold = True
    run.font.color.rgb = WHITE

    box = slide.shapes.add_textbox(Inches(0.8), Inches(3.7), Inches(11.7), Inches(0.8))
    paragraph = box.text_frame.paragraphs[0]
    run = paragraph.add_run()
    run.text = "Выявление значимых факторов цены"
    run.font.name = FONT
    run.font.size = Pt(24)
    run.font.color.rgb = RGBColor(0xBD, 0xD7, 0xEE)

    box = slide.shapes.add_textbox(Inches(0.8), Inches(5.4), Inches(11.7), Inches(1.0))
    paragraph = box.text_frame.paragraphs[0]
    run = paragraph.add_run()
    run.text = "Учебный проект по анализу данных на Python\nАвтор проекта · Декабрь 2026"
    run.font.name = FONT
    run.font.size = Pt(16)
    run.font.color.rgb = WHITE

    # 2. Цель и задачи
    slide = new_slide(prs)
    add_title(slide, "Цель и задачи")
    add_bullets(
        slide,
        [
            "Цель: построить модели прогноза цены и выявить факторы, влияющие на цену значимо.",
            "Рассмотрено 5 датасетов Kaggle, выбрано 3: Olist, Mercari, Retail Price.",
            "Задачи: JOIN и очистка, описательная статистика, гипотезы, корреляции и VIF.",
            "Модели: линейная, Ridge, квантильная регрессия; классификация сегмента.",
            "Инструменты: Python, pandas, scikit-learn, statsmodels, matplotlib.",
        ],
        size=18,
    )

    # 3. Данные
    slide = new_slide(prs)
    add_title(slide, "Данные")
    add_table(
        slide,
        ["Датасет", "Роль", "Строк", "Цена"],
        [
            ["Olist", "основной", "112 650 позиций", "order_items.price"],
            ["Mercari", "второй", "1 482 535", "price"],
            ["Retail Price", "вспомогательный", "676", "unit_price"],
            ["Rossmann", "отклонён", "1 017 209", "нет, только Sales"],
            ["Walmart", "отклонён", "421 570", "нет, только Weekly_Sales"],
        ],
        top=1.5,
        height=3.6,
        font_size=13,
    )
    add_note(slide, "Rossmann и Walmart отклонены: в них нет цены товара, только выручка.")

    # 4. Пайплайн и очистка
    slide = new_slide(prs)
    add_title(slide, "Пайплайн и очистка")
    add_table(
        slide,
        ["Датасет", "Было", "Стало", "Удалено"],
        [
            ["Olist", "112 650", "107 803", "4 847 (4,30%)"],
            ["Mercari", "1 482 535", "1 481 661", "874 (0,06%)"],
            ["Retail", "676", "676", "0"],
        ],
        top=1.4,
        height=2.3,
        font_size=14,
    )
    add_bullets(
        slide,
        [
            "Olist: JOIN 8 таблиц, проверка строк на каждом шаге; удалены строки с пропусками.",
            "Mercari: пустой бренд → withoutBrand; длина описания — медиана 92; цена 0 удалена.",
            "Retail: пропусков и дубликатов нет; только приведение типов.",
            "Все очищенные таблицы сохранены в data/processed и исключены из git.",
        ],
        top=4.2,
        size=15,
    )

    # 5. Описательная статистика
    slide = new_slide(prs)
    add_title(slide, "Описательная статистика цены")
    add_table(
        slide,
        ["Датасет", "Среднее", "Медиана", "Асимметрия", "Асимметрия log"],
        [
            ["Olist", "119,95", "74,90", "7,72", "0,29"],
            ["Mercari", "26,75", "17,00", "11,39", "0,70"],
            ["Retail", "106,50", "89,90", "1,78", "0,10"],
        ],
        top=1.4,
        height=2.2,
        font_size=13,
    )
    add_image(slide, FIGURES / "price_hist_olist.png", left=0.8, top=3.9, width=7.6)
    add_note(slide, "Цена скошена вправо; медиана лучше описывает типичную цену, log(price) — для регрессии.")

    # 6. Гипотезы
    slide = new_slide(prs)
    add_title(slide, "Проверка гипотез")
    add_table(
        slide,
        ["Гипотеза", "Фактор", "eta²", "Вывод"],
        [
            ["H1", "Категория", "0,127–0,305", "подтверждена"],
            ["H2", "Бренд", "0,227", "подтверждена, сильный эффект"],
            ["H3", "Регион", "0,0095–0,036", "значим, но слабый"],
            ["H4", "Длина описания", "0,004–0,083", "малый/средний эффект"],
            ["H5", "Оценка отзыва", "0,0001", "практически нет эффекта"],
        ],
        top=1.4,
        height=3.4,
        font_size=13,
    )
    add_note(slide, "p < 0,001 у большинства тестов, но размер эффекта различается на порядки.")

    # 7. Корреляции и VIF
    slide = new_slide(prs)
    add_title(slide, "Корреляции и VIF")
    add_bullets(
        slide,
        [
            "Olist: вес 0,404, доставка 0,399, высота 0,307; максимальный VIF 2,55.",
            "Mercari: shipping −0,231; числовые признаки слабые; максимальный VIF 1,08.",
            "Retail: lag_price 0,917, comp_2 0,523, comp_3 0,485; максимальный VIF 3,49.",
            "Признаков с VIF > 5 нет — серьёзной мультиколлинеарности не обнаружено.",
            "lag_price исключён из основной модели факторов: он почти повторяет цену.",
        ],
        size=17,
    )

    # 8. Регрессия
    slide = new_slide(prs)
    add_title(slide, "Регрессия: качество моделей")
    add_table(
        slide,
        ["Датасет", "Лучшая модель", "MAE", "R² цены", "R² log"],
        [
            ["Olist", "Ridge", "65,65", "0,123", "0,372"],
            ["Mercari", "Ridge", "14,65", "0,075", "0,203"],
            ["Retail", "Ridge", "33,81", "0,315", "0,541"],
        ],
        top=1.4,
        height=2.4,
        font_size=14,
    )
    add_bullets(
        slide,
        [
            "Квантили 0,1 / 0,5 / 0,9 покрывают 0,098 / 0,500 / 0,903 — модели откалиброваны.",
            "Retail с lag_price: R² цены 0,879 против 0,315 без него — автопрогноз, не фактор.",
            "Olist: вес, доставка и размеры; Mercari: бренд; Retail: конкуренты и категория.",
        ],
        top=4.1,
        size=15,
    )

    # 9. Значимые факторы
    slide = new_slide(prs)
    add_title(slide, "Значимые факторы цены")
    add_bullets(
        slide,
        [
            "Olist: вес +16,8%, длина описания +15,8%, доставка +15,1%, высота +14,7%.",
            "Olist: watches_gifts +121%, small appliances +128%, seller_state_BA +220% (малая группа).",
            "Mercari: Louis Vuitton +510%, Air Jordan +256%, Michael Kors +158%.",
            "Mercari: shipping −15,1%, item_condition_id −5,8%; категория Men +13,6%.",
            "Retail: health_beauty +53,5%, watches_gifts +47,8%, comp_2 +20,7%, freight +24,8%.",
        ],
        size=16,
    )

    # 10. Классификация
    slide = new_slide(prs)
    add_title(slide, "Классификация ценового сегмента")
    add_table(
        slide,
        ["Датасет", "Лучшая модель", "Accuracy", "F1 weighted"],
        [
            ["Olist", "Случайный лес", "0,718", "0,716"],
            ["Mercari", "Логистическая", "0,490", "0,487"],
            ["Retail", "Случайный лес", "0,927", "0,927"],
        ],
        top=1.4,
        height=2.2,
        font_size=14,
    )
    add_image(
        slide,
        FIGURES / "classification_olist_confusion.png",
        left=1.2,
        top=3.8,
        width=7.5,
    )
    add_note(slide, "Mercari близок к случайному уровню: не хватает текстовых признаков.")

    # 11. Ограничения
    slide = new_slide(prs)
    add_title(slide, "Ограничения")
    add_bullets(
        slide,
        [
            "Olist: удалено 4,3% строк; остались в основном доставленные заказы.",
            "Mercari: 42,68% строк без бренда → withoutBrand; текст учтён только длиной.",
            "Retail: всего 676 строк; accuracy 0,927 может быть оптимистичной.",
            "Выбросы оставлены; прогнозы линейной/Ridge ограничены 99,9-м процентилем train.",
            "Все связи наблюдательные: причинность не доказана.",
            "Границы сегментов заданы терцилями условно.",
        ],
        size=16,
    )

    # 12. Выводы
    slide = new_slide(prs)
    add_title(slide, "Выводы")
    add_bullets(
        slide,
        [
            "Цель достигнута: построены регрессия, квантильные модели и классификация.",
            "Самые сильные факторы — бренд и категория.",
            "В Olist важны вес, размеры и доставка; в Retail — конкуренты и доставка.",
            "Регион статистически значим, но практически слаб.",
            "Оценка отзыва на цену практически не влияет.",
            "Модели — ориентир для ценообразования, а не единственное основание.",
        ],
        size=17,
    )

    prs.save(OUTPUT)
    return OUTPUT


def main() -> None:
    path = build()
    print(f"Собрано: {path.relative_to(ROOT)}")
    print(f"Слайдов: {len(Presentation(path).slides)}")


if __name__ == "__main__":
    main()
