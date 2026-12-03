# RAG Customer Support Assistant

A modular Retrieval-Augmented Generation (RAG) system designed to answer customer support questions using a local knowledge base, Weaviate vector search, and an LLM.

## Project Goal

Build a reliable RAG pipeline that generates grounded answers based on retrieved documents rather than relying solely on the model's internal knowledge.

## Day 01 — Document Loading & Preprocessing

### Implemented Features

- Local knowledge base containing 8 text documents.
- UTF-8 document loading.
- Text cleaning and normalization.
- Removal of redundant spaces and empty lines.
- Structured document representation using Pydantic.
- Document identifiers and source metadata.
- Automatic handling of empty documents.
- Unit tests using pytest.

### Project Structure

```text
rag/
├── knowledge_base/
├── tests/
│   └── test_loader.py
├── loader.py
├── schemas.py
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

### Technology Stack

- Python 3.13
- Pydantic
- pytest
- pathlib
- Regular expressions

Weaviate, embedding models, and LLM integration will be introduced in subsequent development stages.

### Installation

```bash
git clone https://github.com/Nancy-drew-12/rag.git
cd rag

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

### Run the Application

```bash
python main.py
```

### Run Tests

```bash
python -m pytest -v
```

Current results: 8 documents successfully loaded and 7 unit tests passed.

## Day 02 — Document Chunking

### Implemented Features

- Fixed-size character-based chunking.
- Configurable chunk size and overlap.
- Sliding window implementation.
- Automatic processing of multiple documents.
- Structured Chunk schema using Pydantic.
- Unique chunk identifiers and source metadata.
- Character offsets for document traceability.
- Input parameter validation.
- Unit tests for chunking and text preservation.

### Chunking Configuration

| Parameter | Value |
|---|---:|
| Chunk size | 200 characters |
| Overlap | 50 characters |
| Stride | 150 characters |

### Chunk Metadata

Each chunk contains:

- `chunk_id`
- `document_id`
- `source_name`
- `text`
- `chunk_index`
- `start_char`
- `end_char`

### Results

- 8 source documents.
- 20 generated chunks.
- 7 document loading tests passed.
- 9 chunking tests passed.
- 16 total tests passed.

### Current Limitations

Fixed-size chunking may split words and sentences. Overlap helps preserve surrounding context but does not guarantee semantic coherence.

The current implementation serves as a baseline for future retrieval evaluation.

## Development Roadmap

- [x] Day 01 — Document loading and preprocessing
- [ ] Day 02 — Document chunking
- [ ] Embedding generation
- [ ] Weaviate integration and indexing
- [ ] Semantic retrieval
- [ ] Grounded answer generation
- [ ] Final integration and evaluation

## Disclaimer

The knowledge base contains fictional retail loyalty program policies created exclusively for educational purposes. It does not contain confidential corporate data or official company regulations.