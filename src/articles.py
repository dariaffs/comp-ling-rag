"""Как найти статьи в разных изданиях конференций."""
import re
import subprocess
import unicodedata
import xml.etree.ElementTree as ET


def read_pdf(pdf):
    text = subprocess.check_output(["pdftotext", "-layout", str(pdf), "-"], encoding="utf-8")
    pages = {}
    for number, page in enumerate(text.removesuffix("\f").split("\f"), 1):
        lines = [" ".join(line.split()) for line in page.splitlines() if line.strip()]
        if lines and re.fullmatch(r"LI{1,3} Международная научная филологическая конференция имени .*Вербицкой|IV Международная конференция .*LiLaC»", lines[0]):
            lines.pop(0)
        if lines and lines[-1] == str(number):
            lines.pop()
        pages[number] = lines
    return pages


def layout_pages(pdf, first, last):
    # В XML видны курсив, размер шрифта и положение строки.
    command = ["pdftohtml", "-i", "-xml", "-stdout", "-f", str(first), "-l", str(last), str(pdf)]
    return ET.fromstring(subprocess.check_output(command)).findall("page")


def content(element):
    return " ".join("".join(element.itertext()).split())


def read_toc(pages, layout):
    author = title = ""
    articles = []
    for page in pages:
        lines = page.findall("text")
        if layout == "mfk53":
            lines.sort(key=lambda line: (int(line.get("top")), int(line.get("left"))))
        for line in lines:
            text = content(line)
            x, y = int(line.get("left")), int(line.get("top"))
            top = 55 if layout == "lilac3" else 65
            bottom = 810 if layout in ("corpus19", "corpus23") else 1195
            if not text or not top <= y <= bottom:
                continue
            if not author and line.find(".//b") is not None:
                continue
            # В оглавлении имена набраны курсивом, затем идёт название и номер.
            italic = line.find(".//i") is not None
            if italic and not title and (author or x <= 105 or layout == "mfk17"):
                author = (author + " " + text).strip()
            elif author:
                title = (title + " " + text).strip()
                number = re.search(r"(?:[.…] *){2,}(\d+)$", title)
                if not number and layout == "mfk52":
                    number = re.search(r"\. (1426|1573)$", title)
                if not number and layout == "corpus23" and x + int(line.get("width")) >= 578:
                    number = re.search(r" (\d+)$", title)
                if number:
                    articles.append(dict(author=author.rstrip(","), title=title[:number.start()].strip(),
                                         page=int(number[1])))
                    author = title = ""
    return articles


def read_mfk_2022(pages):
    # В оглавлении только секции. Берём заголовки и имена из основного текста.
    articles = []
    sections = set()
    author = title = ""
    for page in pages:
        number = int(page.get("number"))
        for line in page.findall("text"):
            font = int(line.get("font"))
            text = content(line)
            if not text:
                continue
            if font == 9:
                sections.add(number)
            if font in (2, 3, 27, 25):
                if author:
                    articles.append(dict(author=author.rstrip(","), title=title, page=start))
                    author = title = ""
                if not title:
                    start = number
                title = (title + " " + text).strip()
            elif title and font in (4, 10) and line.find(".//i") is not None:
                if text.endswith(",") or not author:
                    author = (author + " " + text).strip()
    if title:
        articles.append(dict(author=author.rstrip(","), title=title, page=start))
    return articles, sections


def key(text):
    """Для сравнения оставляем только буквы и цифры, латинскую e заменяем на русскую."""
    text = unicodedata.normalize("NFKD", text).lower().replace("e", "е")
    return "".join(c for c in text if c.isalnum())


def locate(lines, row):
    """Ищем начало статьи по заголовку или имени первого автора."""
    title = key(row["title"])
    author = key(row["author"].split(",")[0])
    if not title or not author:
        raise ValueError("Не заполнен автор или заголовок")

    # Заголовок может занимать несколько строк.
    parts = [key(line) for line in lines]
    text = "".join(parts)
    position = 0
    author_line = None
    for i, part in enumerate(parts):
        if not part:
            continue
        if text.startswith(title, position):
            if row["anchor"] == "document":
                return 0
            if row["anchor"] == "title":
                return i
            if row["anchor"] == "author" and author_line is not None:
                return author_line
            raise ValueError(f"Проверьте автора и поле anchor: {row}")
        if text.startswith(author, position):
            author_line = i
        position += len(part)
    raise ValueError(f"На странице {row['page']} нет заголовка: {row['title']}")


def find_articles(pdf, pages, info):
    layout = info["layout"]
    sections = set()
    if layout == "thesis":
        rows = []
    elif layout == "mfk50":
        rows, sections = read_mfk_2022(layout_pages(pdf, *info["pages"]))
    else:
        rows = read_toc(layout_pages(pdf, *info["pages"]), layout)
    if "extra" in info:
        rows.append(info["extra"].copy())
    if len(rows) != info["count"]:
        raise ValueError(f"{pdf}: найдено {len(rows)} работ, ожидалось {info['count']}")

    # Исправления опечаток оглавления действуют только для данной версии PDF.
    for fix in info.get("fixes", []):
        matches = [r for r in rows if r["page"] == fix["at"] and r["author"].startswith(fix["starts_with"])]
        if len(matches) != 1:
            raise ValueError(f"Неоднозначная поправка: {fix}")
        for field in ("title", "author", "page"):
            if field in fix:
                matches[0][field] = fix[field]

    for row in rows:
        row["anchor"] = info["anchor"]
        row["line"] = locate(pages[row["page"]], row)

    for i, row in enumerate(rows):
        # У двух изданий после последней статьи есть издательские страницы.
        end = len(pages) - {"corpus23": 2, "corpus19": 1}.get(layout, 0)
        stop = len(pages[end])
        if i + 1 < len(rows):
            following = rows[i + 1]
            page = following["page"]
            shared = (layout, page) in (("mfk51", 577), ("corpus19", 16))
            if layout == "mfk50" and following["line"] > 0:
                shared = page not in sections or page == row["page"]
            if shared:
                end, stop = page, following["line"]
            else:
                end = page - 1
                if layout in ("mfk50", "mfk51", "mfk52", "mfk53") and len(" ".join(pages[end])) < 140:
                    end -= 1  # отдельная страница с названием секции
                stop = len(pages[end])
        if not stop or (end, stop) <= (row["page"], row["line"]):
            raise ValueError(f"Ошибка границ: {row}")
        row["end_page"], row["stop"] = end, stop
    return rows
