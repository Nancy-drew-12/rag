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

## Day 06 — Retrieval Quality & Hallucination Prevention

### Objective

Improve RAG reliability through retrieval evaluation, relevance threshold calibration, early abstention, and systematic hyperparameter experiments.

### Implemented Features

- Retrieval Quality Gate based on cosine similarity.
- Configurable minimum relevance threshold.
- Early abstention without invoking the LLM.
- Two-stage hallucination mitigation.
- Structured evaluation dataset with 40 labeled questions.
- Calibration and held-out test splits.
- Quantitative and qualitative retrieval evaluation.
- Retrieval and generation error analysis.
- Logging of retrieval acceptance and rejection.
- 12 additional automated tests.

### Evaluation Dataset

The dataset contains 40 manually labeled questions based on the knowledge base.

| Category | Calibration | Test | Total |
|---|---:|---:|---:|
| Answerable | 10 | 10 | 20 |
| In-domain unanswerable | 5 | 5 | 10 |
| Out-of-domain | 5 | 5 | 10 |
| Total | 20 | 20 | 40 |

The calibration split was used for hyperparameter selection. The test split was reserved for final evaluation.

### Hallucination Mitigation Pipeline

User Query → Dense Retrieval → Retrieval Quality Gate

- Weak context → Early Abstention
- Accepted context → Grounded Generation → Citation Validation → Answer or Abstention

The relevance threshold is applied to the maximum cosine similarity among retrieved chunks.

If the maximum score is below 0.4, the system returns a fallback response without calling the LLM.

Passing the retrieval threshold does not guarantee that the context contains the answer.

### Threshold Calibration

13 threshold values were evaluated.

| Threshold | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| 0.20 | 0.70 | 0.625 | 1.00 | 0.769 |
| 0.30 | 0.75 | 0.667 | 1.00 | 0.800 |
| 0.40 | 0.75 | 0.667 | 1.00 | 0.800 |
| 0.45 | 0.75 | 0.667 | 1.00 | 0.800 |
| 0.50 | 0.70 | 0.643 | 0.90 | 0.750 |
| 0.60 | 0.75 | 0.727 | 0.80 | 0.762 |
| 0.70 | 0.85 | 1.000 | 0.70 | 0.824 |

Threshold 0.4 was selected to preserve answerable queries while filtering clearly irrelevant requests.

Although threshold 0.7 achieved higher accuracy, it incorrectly rejected 30% of answerable calibration questions.

### Top-K Evaluation

| Top-K | Source Hit Rate | MRR | Source Precision | Source Recall | Noise Rate | Avg. Context Characters |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.90 | 0.90 | 0.90 | 0.90 | 0.10 | 174.2 |
| 2 | 1.00 | 0.95 | 0.80 | 1.00 | 0.20 | 361.9 |
| 3 | 1.00 | 0.95 | 0.6333 | 1.00 | 0.3667 | 512.9 |
| 5 | 1.00 | 0.95 | 0.44 | 1.00 | 0.56 | 880.9 |
| 10 | 1.00 | 0.95 | 0.22 | 1.00 | 0.78 | 1797.9 |

Top-K = 2 was selected based on calibration results.

Compared with Top-K = 3:

- Source precision increased from 63.33% to 80%.
- Source-level noise decreased from 36.67% to 20%.
- Average retrieved context size decreased by 29.4%.
- Source recall remained unchanged at 100%.

### Chunking Evaluation

Six configurations were evaluated using exact dense retrieval with normalized embeddings.

| Chunk Size | Overlap | Chunks | Hit Rate | MRR | Source Precision |
|---:|---:|---:|---:|---:|---:|
| 100 | 25 | 39 | 0.90 | 0.90 | 0.75 |
| 200 | 50 | 20 | 1.00 | 0.95 | 0.80 |
| 300 | 75 | 15 | 0.90 | 0.90 | 0.70 |
| 500 | 125 | 8 | 0.90 | 0.85 | 0.45 |
| 200 | 0 | 17 | 0.90 | 0.85 | 0.60 |
| 200 | 100 | 24 | 0.90 | 0.90 | 0.80 |

The original configuration of 200 characters with 50-character overlap achieved the best source-level retrieval results among the evaluated configurations.

### Retrieval Method Comparison

| Method | Hit Rate | MRR | Source Precision | Source Recall |
|---|---:|---:|---:|---:|
| Dense | 1.00 | 0.95 | 0.80 | 1.00 |
| BM25 | 0.90 | 0.85 | 0.65 | 0.90 |
| Hybrid (0.25) | 1.00 | 0.90 | 0.70 | 1.00 |
| Hybrid (0.50) | 1.00 | 0.90 | 0.75 | 1.00 |
| Hybrid (0.75) | 1.00 | 1.00 | 0.75 | 1.00 |

Dense retrieval was retained because it achieved the highest source precision and already supported the calibrated cosine similarity threshold.

Hybrid retrieval with alpha = 0.75 achieved the highest MRR and remains a potential improvement.

### Qualitative Retrieval Evaluation

Manual inspection of the 20 retrieved chunks for answerable calibration questions identified:

- 10 fully relevant chunks.
- 8 partially relevant chunks.
- 2 irrelevant chunks.

Fact-level Precision@2 was 50%, compared with source-level Precision@2 of 80%.

All ten answerable calibration questions had sufficient information within their retrieved Top-2 context.

This demonstrates that retrieving the correct source document does not necessarily mean retrieving the exact supporting fact.

### Selected Configuration

| Parameter | Value |
|---|---|
| Chunking | Fixed-size |
| Chunk Size | 200 characters |
| Overlap | 50 characters |
| Top-K | 2 |
| Retrieval | Dense |
| Embedding Model | Multilingual MiniLM |
| Embedding Dimension | 384 |
| Vector Database | Weaviate |
| Vector Index | HNSW |
| Relevance Threshold | 0.4 |
| LLM | Qwen 2.5 7B |
| Temperature | 0.0 |

### Held-Out End-to-End Evaluation

The selected configuration was evaluated on 20 held-out questions.

| Metric | Result |
|---|---:|
| Answerability Accuracy | 85% |
| Answer Coverage | 70% |
| Strict Answer Correctness | 60% |
| Correctness Among Returned Answers | 85.71% |
| Correct Abstention Rate | 100% |
| Unsupported Question Answer Rate | 0% |
| Source Hit Rate@2 | 90% |
| Overall Success Rate | 80% |
| LLM Calls Avoided | 30% |
| Average Latency | 2.24 s |

Manual evaluation identified:

- 6 correct answers.
- 10 correct abstentions.
- 3 false abstentions.
- 1 incomplete answer.

### Error Analysis

| Question ID | Failure | Potential Improvement |
|---|---|---|
| T02 | Relevant document not retrieved | Query rewriting or improved retrieval |
| T03 | Correct document retrieved, supporting chunk missing | Parent Document Retrieval |
| T06 | Incomplete answer due to missing supporting fact | Context expansion |
| T08 | Abstention despite sufficient retrieved context | Prompt or generation validation improvements |

The selected threshold did not reject any answerable test questions.

All ten unanswerable test questions received correct abstentions. Six were rejected before generation, and four were rejected during generation or subsequent validation.

### Limitations

- Evaluation uses a small synthetic knowledge base.
- Source-level relevance may overestimate fact-level relevance.
- A high cosine similarity score does not guarantee answerability.
- Fixed-size chunking may split sentences and important facts.
- Citation validation checks identifiers but does not independently verify factual entailment.
- The system can still produce incomplete answers or false abstentions.
- Perfect abstention performance on this test set does not guarantee the absence of hallucinations on unseen data.
- The selected hyperparameters are empirical choices, not universally optimal settings.

### Automated Testing

12 additional tests cover:

- Empty, weak, and strong retrieval contexts.
- Threshold boundary conditions.
- Negative cosine similarity.
- Custom and invalid thresholds.
- Unsupported hybrid scores.
- Early abstention without an LLM call.
- Generation with accepted retrieval context.
- Abstention after accepted retrieval context.

Total: 67 passing automated tests.

### Reproduce Evaluation

```bash
python evaluate_retrieval.py
python evaluate_threshold.py
python evaluate_top_k.py
python evaluate_chunking.py
python evaluate_retrieval_methods.py
python evaluate_pipeline.py

python -m pytest -q
```

### Future Improvements

- Sentence-based and semantic chunking.
- Parent Document Retrieval.
- Cross-encoder reranking.
- Query rewriting and multi-query retrieval.
- Independent answerability and faithfulness verification.
- Larger evaluation datasets.
- Production monitoring.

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