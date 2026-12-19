import numpy as np
import json
from sentence_transformers import SentenceTransformer, util

query = input("Введите Ваш вопрос")

MODEL = "Qwen/Qwen3-Embedding-0.6B"

model = SentenceTransformer(
    MODEL,
    device="mps"
)

query_vectors = model.encode_query(
    query,
    show_progress_bar=True,
    normalize_embeddings=True
)

print(query_vectors.shape)

embeddings = np.load("output/embeddings.npy")
scores = util.pytorch_cos_sim(query_vectors, embeddings)[0]

best_scores, best_indices = scores.topk(5)

with open("output/chunks.jsonl", encoding="utf-8") as file:
    chunks = [json.loads(line) for line in file]

for index, score in zip(best_indices.tolist(), best_scores.tolist()):
    chunk = chunks[index]
    print(f"\n{score:.3f} | {chunk['author']} | {chunk['title']}")
    print(f"{chunk['source']}, стр. {chunk['page']}–{chunk['page_end']}")
    print(chunk["text"])