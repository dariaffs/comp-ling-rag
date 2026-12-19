import json
import os
import numpy as np
from sentence_transformers import SentenceTransformer

CHUNKS_DIR = os.path.join(os.path.dirname(__file__), "..", "output", "chunks.jsonl")
MODEL = "Qwen/Qwen3-Embedding-0.6B"

chunks = []

with open(CHUNKS_DIR) as f:
    for line in f:
        elem = json.loads(line)
        chunks.append(f"{elem['title']}\n{elem['text']}")



model = SentenceTransformer(
    MODEL,
    device="mps"
)

vectors = model.encode(
    chunks,
    batch_size=8,
    show_progress_bar=True,
    normalize_embeddings=True
)

np.save("output/embeddings.npy", vectors)
