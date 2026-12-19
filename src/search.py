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
            "answer": {"type": "string"},
            "evidence": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "source": {"type": "integer", "enum": list(range(1, len(sources) + 1))},
                        "quote": {"type": "string"},
                    },
                    "required": ["source", "quote"],
                },
            },
        },
        "required": ["evidence", "answer"],
    }

    context = "\n\n".join(fragments)
    instruction = (
        "Определи, о чём именно спрашивает пользователь. Сначала найди в фрагментах "
        "прямое подтверждение ответа. Совпадение слов и общая тема не считаются подтверждением. "
        "Для вопроса «почему» нужна явно названная причина. Описание слова или выражения "
        "не объясняет физическое явление, к которому оно относится. "
        "Верни JSON с полями evidence и answer. В evidence укажи номер источника и скопируй "
        "точную выдержку из его текста для каждого существенного утверждения. "
        "Если ни один фрагмент прямо не отвечает на вопрос, верни evidence: [] и answer: \"\". "
        "Иначе напиши в answer один или два коротких абзаца по-русски своими словами. "
        "Опирайся только на подтверждённые сведения. Если они отвечают лишь на часть вопроса, "
        "скажи, чего не удалось выяснить. Не вставляй в answer цитаты, номера ссылок или список источников."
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
    for evidence in answer["evidence"]:
        number = evidence["source"]
        quote = " ".join(evidence["quote"].casefold().split())
        if (
            type(number) is not int or not 1 <= number <= len(sources)
            or not quote or quote not in " ".join(source_texts[number - 1].casefold().split())
        ):
            used_sources.clear()
            break
        used_sources.add(number)
    answer_text = answer["answer"].strip()
    if not answer_text or not used_sources:
        print("\nВ найденных фрагментах не удалось найти ответ на вопрос.")
        continue

    print(f"\n{answer_text}")
    print("\nИсточники")
    for number in sorted(used_sources):
        print(sources[number - 1])
