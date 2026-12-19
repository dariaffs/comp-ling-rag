import json

import numpy as np
import requests
from sentence_transformers import SentenceTransformer, util

EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"
CHAT_MODEL = "llama3.1"

model = SentenceTransformer(
    EMBEDDING_MODEL,
    device="mps"
)

embeddings = np.load("output/embeddings.npy")

with open("output/chunks.jsonl", encoding="utf-8") as file:
    chunks = [json.loads(line) for line in file]

if not chunks or len(embeddings) != len(chunks):
    raise SystemExit("кажется, эмбеддинги для чанков еще не созданы")

while True:
    query = input("Введите ваш вопрос: ").strip()
    if not query:
        break

    query_vectors = model.encode_query(
        query,
        show_progress_bar=True,
        normalize_embeddings=True
    )

    scores = util.pytorch_cos_sim(query_vectors, embeddings)[0]
    best_indices = scores.topk(min(5, len(chunks))).indices.tolist()

    sources = []
    fragments = []
    source_texts = []
    for number, index in enumerate(best_indices, start=1):
        chunk = chunks[index]
        pages = str(chunk["page"])
        if chunk["page"] != chunk["page_end"]:
            pages += f"–{chunk['page_end']}"
        source = f"[{number}] {chunk['author']}. {chunk['title']}. {chunk['source']}, PDF с. {pages}"
        sources.append(source)
        source_texts.append(chunk["text"])
        fragments.append(f"{source}\n{chunk['text']}")

    answer_format = {
        "type": "object",
        "properties": {
            "points": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string"},
                        "source": {"type": "integer", "enum": list(range(1, len(sources) + 1))},
                        "quote": {"type": "string"},
                    },
                    "required": ["text", "source", "quote"],
                },
            },
            "missing": {"type": "string"},
        },
        "required": ["points", "missing"],
    }

    context = "\n\n".join(fragments)
    instruction = (
        "Ты отвечаешь на вопросы по научным текстам. Пиши кратко и по-русски. "
        "Используй только фрагменты, напрямую отвечающие на вопрос. "
        "Сохраняй смысл примеров и их жанр: отличай пословицы, загадки и фразеологизмы. "
        "Верни JSON с полями points и missing. В points запиши до трёх кратких тезисов. "
        "У каждого тезиса укажи text, source (номер фрагмента) и quote "
        "(дословную выдержку из этого фрагмента, которая подтверждает тезис). "
        "В missing укажи, на какую часть вопроса во фрагментах нет ответа, "
        "или оставь пустую строку, если ответ полный. Если сведений нет, оставь points пустым."
    )


    try:
        response = requests.post(
            "http://127.0.0.1:11434/api/chat",
            json={
                "model": CHAT_MODEL,
                "messages": [
                    {"role": "system", "content": instruction},
                    {"role": "user", "content": f"Вопрос: {query}\n\nФрагменты:\n{context}"},
                ],
                "stream": False,
                "format": answer_format,
                "options": {"temperature": 0, "num_predict": 650},
            },
            timeout=(5, 180),
        )
    except requests.exceptions.ConnectionError:
        raise SystemExit("нет подключения к ollama")
    except requests.exceptions.Timeout:
        raise SystemExit("таймаут")

    if not response.ok:
        raise SystemExit(f"{response.status_code}: {response.text}")

    try:
        answer = json.loads(response.json()["message"]["content"])
    except (ValueError, KeyError):
        raise ValueError

    used_sources = set()
    for point in answer["points"]:
        number = point["source"]
        quote = " ".join(point["quote"].split())
        if not quote or quote not in " ".join(source_texts[number - 1].split()):
            continue
        print(f"\n{point['text']} [{number}]")
        print(f"«{quote}»")
        used_sources.add(number)

    if answer["missing"]:
        print(f"\n{answer['missing']}")
    elif not used_sources:
        print("\nНе удалось сформировать ответ с подтверждённой цитатой.")

    if used_sources:
        print("\nИсточники")
        for number in sorted(used_sources):
            print(sources[number - 1])
