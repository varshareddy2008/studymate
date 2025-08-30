import faiss
import numpy as np

class HybridRetriever:
    def __init__(self, embedder):
        self.embedder = embedder
        self.index = None
        self.texts = []

    def build_index(self, texts):
        self.texts = texts
        vectors = self.embedder.encode(texts).astype('float32')
        self.index = faiss.IndexFlatL2(vectors.shape[1])
        self.index.add(vectors)

    def search(self, query, k=3):
        q_vec = self.embedder.encode([query]).astype('float32')
        D, I = self.index.search(q_vec, k)
        return [{"text": self.texts[i], "score": float(D[0][j])} for j, i in enumerate(I[0])]
