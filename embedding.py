
from sentence_transformers import SentenceTransformer
from typing import List, Optional
from langchain_core.embeddings import Embeddings

class STEmbeddings(Embeddings):
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: Optional[str] = None,
        normalize: bool = True,
        batch_size: int = 32,
    ):
        self.model = SentenceTransformer(model_name, device=device)
        self.normalize = normalize
        self.batch_size = batch_size

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=self.normalize,
        )
        return vectors.astype(np.float32).tolist()

    def embed_query(self, text: str) -> List[float]:
        vector = self.model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize,
        )
        return vector.astype(np.float32).tolist()