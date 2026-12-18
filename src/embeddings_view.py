import numpy as np

vectors = np.load("output/embeddings.npy")

print(vectors.shape)
print(vectors[0])
print(vectors[0][:10])