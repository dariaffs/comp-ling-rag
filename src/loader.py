"""Запуск из корня проекта: python src/loader.py"""
import hashlib
import json
from pathlib import Path

from articles import find_articles, read_pdf
from chunking import chunks

formats = json.loads(Path("src/formats.json").read_text(encoding="utf-8"))
files = sorted(Path("data").glob("*.pdf"))
if not files:
    raise ValueError("Нет PDF в data. Запустите python src/loader.py из корня проекта.")

# Проверяем издание до сборки, чтобы не применить чужую разметку.
documents = {}
for pdf in files:
    digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
    if digest not in formats:
        raise ValueError(f"Неизвестная вёрстка PDF: {pdf.name}")
    if digest in documents:
        raise ValueError(f"Дубликат PDF: {pdf.name}")
    documents[digest] = pdf

output = Path("output/chunks.jsonl")
output.parent.mkdir(exist_ok=True)
temporary = output.with_suffix(".tmp")
with temporary.open("w", encoding="utf-8") as out:
    for digest, pdf in documents.items():
        pages = read_pdf(pdf)
        articles = find_articles(pdf, pages, formats[digest])
        count = 0
        for article in articles:
            first = article["page"]
            line = article["line"] + 1
            article_id = f"{digest}:{first}:{line}"
            for chunk in chunks(pages, article):
                chunk.update(
                    source=pdf.name,
                    author=article["author"],
                    title=article["title"],
                    article_start=first,
                    article_end=article["end_page"],
                    article_id=article_id,
                    chunk_id=f"{article_id}:v2:{chunk['char_start']}",
                )
                out.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                count += 1
        print(pdf.name, "Работ:", len(articles), "Чанков:", count, flush=True)

# Старый результат заменяется только после успешной обработки всех PDF.
temporary.replace(output)
