from functools import lru_cache

from sentence_transformers import SentenceTransformer


EMBEDDING_MODEL = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)


@lru_cache(maxsize=1)
def get_model():
    return SentenceTransformer(
        EMBEDDING_MODEL,
        device="cpu"
    )


def get_embeddings(texts: list[str]) -> list[list[float]]:

    if not texts:
        return []

    model = get_model()

    embeddings = model.encode(
        texts,
        normalize_embeddings=True
    )

    return embeddings.tolist()


def get_embedding(text: str) -> list[float]:

    return get_embeddings([text])[0]