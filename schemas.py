from pydantic import BaseModel


class Document(BaseModel):
    document_id: str
    source: str
    text: str


class Chunk(BaseModel):
    chunk_id: str
    document_id: str
    source_name: str
    text: str
    chunk_index: int
    start_char: int
    end_char: int


class SearchResult(BaseModel):
    rank: int
    chunk_id: str
    document_id: str
    source_name: str
    text: str
    distance: float | None = None
    score: float
    search_type: str = "semantic"

class Source(BaseModel):
    chunk_id: str
    document_id: str
    source_name: str
    score: float


class RAGResponse(BaseModel):
    query: str
    answer: str
    sources: list[Source]
    retrieved_chunks: list[SearchResult]
    has_answer: bool