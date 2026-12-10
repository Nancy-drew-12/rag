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

## Day 03 — Embeddings & Weaviate Integration

### Implemented Features

- Local Weaviate deployment using Docker Compose.
- Python integration through weaviate-client.
- KnowledgeChunk collection with a self-provided vector configuration.
- HNSW vector indexing.
- Cosine distance metric.
- Local embedding generation using Sentence Transformers.
- Batch embedding generation.
- Storage of chunk text, embeddings, and metadata.
- Deterministic UUID generation.
- Insert-or-replace logic to prevent duplicate objects.
- Initial semantic search validation.
- Automated embedding and vector store tests.

### Embedding Model

| Parameter | Value |
|---|---|
| Model | paraphrase-multilingual-MiniLM-L12-v2 |
| Framework | Sentence Transformers |
| Embedding dimension | 384 |
| Execution device | CPU |
| Normalization | L2 |
| Execution | Local |
| API key required | No |

### Vector Database

| Parameter | Value |
|---|---|
| Database | Weaviate |
| Version | 1.41.0 |
| Deployment | Docker Compose |
| Collection | KnowledgeChunk |
| Vector index | HNSW |
| Distance metric | Cosine |
| HTTP port | 8080 |
| gRPC port | 50051 |

### Run the Ingestion Pipeline

Start Weaviate:

```bash
docker compose up -d
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Generate embeddings and upload chunks:

```bash
python main.py
```

Run automated tests:

```bash
python -m pytest -v
```

### Results

- 8 source documents.
- 20 text chunks.
- 20 embeddings with 384 dimensions.
- 20 stored Weaviate objects.
- No duplicate objects after repeated ingestion.
- 26 automated tests passed.

### Initial Retrieval Validation

Query: "Через сколько дней начислят кешбэк?"

| Rank | Chunk ID | Cosine Distance |
|---|---|---:|
| 1 | cashback_rules_001 | 0.2782 |
| 2 | cashback_rules_002 | 0.4802 |
| 3 | favorite_categories_001 | 0.4864 |

The first retrieved chunk contains the correct cashback processing period of three calendar days.

### Current Limitations

- Fixed-size chunking may split words and sentences.
- Retrieval quality has not yet been systematically evaluated.
- Repeated ingestion updates existing chunks but does not remove obsolete chunks.
- Embeddings are recalculated during each ingestion run.
- Weaviate uses anonymous authentication for local educational purposes.
- LLM-based answer generation has not yet been implemented.

## Day 04 — Retrieval with Weaviate

### Implemented Features

- User query processing and validation.
- Query embedding generation.
- Semantic vector search using Weaviate.
- Configurable Top-K retrieval.
- Structured retrieval results using Pydantic.
- Cosine similarity and distance calculation.
- Source and chunk metadata retrieval.
- Interactive command-line search interface.
- BM25 lexical retrieval.
- Hybrid retrieval with configurable alpha.
- Manual retrieval quality evaluation.
- Automated retrieval tests.

### Retrieval Methods

| Method | Description |
|---|---|
| Dense | Semantic similarity using embeddings |
| BM25 | Lexical keyword-based retrieval |
| Hybrid | Combination of dense and lexical retrieval |

### Evaluation Results

The retrieval methods were evaluated on five answerable questions from the knowledge base.

| Metric | Dense | BM25 | Hybrid |
|---|---:|---:|---:|
| Hit Rate@1 | 1.00 | 0.80 | 0.80 |
| Hit Rate@3 | 1.00 | 0.80 | 1.00 |
| MRR@3 | 1.00 | 0.80 | 0.90 |

Hybrid retrieval was evaluated with alpha = 0.5.

Dense retrieval achieved the best results on the current evaluation dataset and remains the default retrieval method.

### Run Interactive Search

Start Weaviate:

```bash
docker compose up -d
```

Run the search interface:

```bash
python search.py
```

Enter a question to retrieve the three most relevant chunks.

Each result includes:

- Rank
- Chunk ID
- Source name
- Chunk text
- Cosine distance
- Similarity score

Type `exit` to stop the application.

### Testing

```bash
python -m pytest -v
```

All 36 automated tests passed.

### Current Limitations

- The evaluation dataset contains only five answerable questions.
- Dense and hybrid retrieval may return irrelevant chunks for out-of-domain queries.
- Similarity scores are not calibrated relevance probabilities.
- Scores from different retrieval methods are not directly comparable.
- No relevance threshold has been calibrated yet.
- Russian morphological differences may affect lexical retrieval.
- LLM-based answer generation has not yet been implemented.

## Day 05 — Grounded Answer Generation

### Implemented Features

- Local LLM integration using Ollama.
- OpenAI-compatible API integration.
- Retrieved context construction.
- Prompt engineering for grounded generation.
- End-to-end RAG pipeline.
- Structured responses using Pydantic.
- Source citation extraction and validation.
- Support for grouped and duplicate citations.
- Fallback responses for insufficient context.
- Interactive RAG command-line interface.
- Baseline generation without retrieval.
- Manual generation quality evaluation.
- Regression testing.

### Language Model

| Parameter | Value |
|---|---|
| Model | Qwen 2.5 7B |
| Parameters | 7.6B |
| Quantization | Q4_K_M |
| Runtime | Ollama |
| API | OpenAI-compatible |
| Temperature | 0.0 |
| Maximum output tokens | 512 |
| Execution | Local |
| Paid API required | No |

### RAG Pipeline

User Query → Query Embedding → Weaviate Retrieval → Context Builder → Prompt Builder → LLM Generation → Source Validation → RAG Response

### Generation Evaluation

The system was evaluated on 10 questions:

- 7 answerable questions.
- 3 questions without sufficient information in the knowledge base.

| Metric | Baseline LLM | RAG v1 | RAG v2 |
|---|---:|---:|---:|
| Answer Correctness | 14.3% | 85.7% | 100% |
| Correct Abstention Rate | — | 100% | 100% |
| False Abstention Rate | — | 14.3% | 0% |
| Overall Success Rate | — | 90% | 100% |
| Faithfulness of substantive answers | — | 100% | 100% |
| Citation ID Validity | — | 100% | 100% |
| Citation Precision | — | 100% | 87.5% |

Metrics were calculated manually on a small development dataset.

### Error Analysis and Optimization

The initial RAG implementation incorrectly rejected a valid answer because the LLM returned multiple chunk IDs inside a single pair of square brackets.

The citation parser was improved to support:

- Individual citations.
- Grouped citations.
- Duplicate citations.
- Whitespace normalization.
- Validation against retrieved chunk IDs.

After the fix, the overall success rate increased from 90% to 100% on the same evaluation dataset.

A regression test was added to prevent this issue from recurring.

### Run the RAG Assistant

Start Weaviate:

```bash
docker compose up -d
```

Make sure Ollama is running and download the language model if necessary:

```bash
ollama pull qwen2.5:7b
```

Index the knowledge base if it has not already been indexed:

```bash
python main.py
```

Start the interactive assistant:

```bash
python chat.py
```

Compare generation with and without retrieval:

```bash
python evaluate_generation.py
```

Run automated tests:

```bash
python -m pytest -v
```

All 55 automated tests passed.

### Current Limitations

- The evaluation dataset is small and was used during development.
- Independent evaluation on unseen questions is required.
- Citation validation checks chunk IDs but does not guarantee factual support.
- The model may cite unnecessary retrieved chunks.
- Prompt instructions cannot completely eliminate hallucinations.
- Retrieval similarity is not equivalent to answerability.
- Fixed-size chunking may split words and sentences.
- No calibrated relevance threshold or reranking is implemented.
- Local inference performance depends on available hardware.

## Development Roadmap

- [x] Day 01 — Document loading and preprocessing
- [x] Day 02 — Document chunking
- [x] Embedding generation
- [x] Weaviate integration and indexing
- [ ] Semantic retrieval
- [ ] Grounded answer generation
- [ ] Final integration and evaluation

## Disclaimer

The knowledge base contains fictional retail loyalty program policies created exclusively for educational purposes. It does not contain confidential corporate data or official company regulations.