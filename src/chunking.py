"""Собираем текст одной статьи и делим его на фрагменты."""
import re


def article_text(pages, row):
    text = ""
    starts = {}
    for number in range(row["page"], row["end_page"] + 1):
        first = row["line"] if number == row["page"] else 0
        last = row["stop"] if number == row["end_page"] else len(pages[number])
        lines = pages[number][first:last]
        if not lines:
            continue
        for i, line in enumerate(lines):
            # Убираем перенос слова, в том числе на границе двух страниц.
            if re.search(r"[а-яё][-\u00ad]$", text[-2:]) and re.match("[а-яё]", line):
                text = text[:-1]
            elif text:
                text += " "
            if i == 0:
                starts[number] = len(text)
            text += line
    return text, starts


def sentence_ends(text):
    ends = []
    for match in re.finditer(r'[.!?…][»”")]* (?=\S)', text):
        pos = match.end()
        before = text[max(0, pos - 16):pos].strip()
        # Инициалы, номера списков и распространённые сокращения.
        if re.search(r"\b([А-ЯЁA-Z]|\d+|см|рис|табл|им|др|т|е|д|п|г|в|с|стр|напр)\.$", before):
            continue
        if not text[pos].islower():
            ends.append(pos)
    return ends


def spans(text, limit=1500, overlap=200):
    """Перекрываем соседние чанки только целыми предложениями."""
    ends = sentence_ends(text)
    start = 0
    while len(text) - start > limit:
        # Оставляем достаточно текста для последнего чанка.
        right = min(start + limit, len(text) - limit // 4)
        options = [p for p in ends if start + limit // 2 <= p <= right]
        if options:
            end = options[-1]
        else:
            # Очень длинное предложение или таблица.
            space = text.rfind(" ", start + limit // 2, right)
            end = space + 1 if space >= 0 else right
        yield start, end
        start = end
        for pos in options:
            if pos >= end - overlap:
                start = pos
                break
    if start < len(text):
        yield start, len(text)


def chunks(pages, row):
    text, starts = article_text(pages, row)
    if not text:
        raise ValueError(f"В статье нет текста: {row['title']}")
    for start, end in spans(text):
        # Смещения внутри чанка. Нулю соответствует его первая страница.
        page_offsets = {}
        for number, position in starts.items():
            if position >= end:
                break
            if position <= start:
                page_offsets = {number: 0}
            else:
                page_offsets[number] = position - start
        yield {
            "page": min(page_offsets),
            "page_end": max(page_offsets),
            "page_offsets": page_offsets,
            "char_start": start,
            "char_end": end,
            "text": text[start:end],
        }
