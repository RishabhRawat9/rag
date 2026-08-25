# Low-Level Design (LLD) — Custom RAG Pipeline

**Version:** 1.0  
**Status:** Implementation Complete  
**Last Updated:** 2025-08-24

---

## Table of Contents

1. [System Overview](#1-system-overview)
2. [Module Specifications](#2-module-specifications)
3. [Data Structures](#3-data-structures)
4. [API Contracts](#4-api-contracts)
5. [Algorithms](#5-algorithms)
6. [Configuration](#6-configuration)
7. [Error Handling](#7-error-handling)
8. [Testing Strategy](#8-testing-strategy)
9. [Deployment Considerations](#9-deployment-considerations)

---

## 1. System Overview

### 1.1 Purpose
A modular, extensible document processing pipeline for Retrieval-Augmented Generation (RAG) that transforms raw documents (PDF, DOCX, TXT/MD) into a queryable knowledge base with citation-aware answer generation.

### 1.2 Scope
| In Scope | Out of Scope |
|----------|--------------|
| Document reading (PDF, DOCX, TXT/MD) | OCR / scanned PDFs |
| Structured IR normalization | Multi-language NLP |
| Hierarchical chunking with overlap | Distributed indexing |
| Local embeddings (E5 family) | Fine-tuning embeddings |
| ChromaDB vector persistence | Horizontal scaling |
| NVIDIA NIMs LLM integration | Local LLM serving |
| Single-citation RAG answers | Multi-hop reasoning |

### 1.3 High-Level Flow
```
Documents → [Readers] → DocumentStructure → [Chunker] → Chunks → [E5Embedder] → Vectors
                                                                      ↓
                                                           ChromaDB (persistent)
                                                                      ↓
Query → [E5Embedder.embed_query] → Vector Search → Context → [NIMs LLM] → RAGAnswer
```

---

## 2. Module Specifications

### 2.1 Document Readers (`document_readers/`)

#### 2.1.1 `base.py` — `DocumentReader` (Abstract Base)
```python
class DocumentReader(Protocol):
    def read(self, file_path: Path) -> DocumentStructure: ...
    def supported_extensions(self) -> list[str]: ...
    def can_read(self, file_path: Path) -> bool: ...
```
**Contract:** Must return `DocumentStructure` with populated `blocks`. `can_read` checks extension match.

#### 2.1.2 `factory.py` — `DocumentReaderFactory`
| Method | Signature | Behavior |
|--------|-----------|----------|
| `get_reader` | `(file_path: Path) -> Optional[DocumentReader]` | Returns first matching reader |
| `read_document` | `(file_path: Path) -> DocumentStructure` | Delegates to reader; raises `ValueError` if none |
| `get_supported_extensions` | `() -> list[str]` | Union of all registered readers |
| `register_reader` | `(reader: DocumentReader) -> None` | Prepends for priority |

**Thread Safety:** Not thread-safe; single-threaded CLI usage assumed.

#### 2.1.3 `pdf_reader.py` — `PdfReader`
- **Library:** `pymupdf` (fitz)
- **Block Strategy:** One `PARAGRAPH` block per page
- **Metadata Extracted:** `title`, `author`, `creationDate`, `modDate`, `producer`, `page_count`
- **Limitations:** No heading detection; no table extraction; page text only

#### 2.1.4 `docx_reader.py` — `DocxReader`
- **Library:** `python-docx`
- **Block Strategy:** Walks `document.element.body` children for true order
- **Heading Detection:** Regex `^Heading\s+(\d+)$` on `paragraph.style.name` (case-insensitive)
- **List Detection:** Style name starts with "List"
- **Tables:** Full 2D `rows` array; rendered as pipe-separated text
- **Page Numbers:** Not available in DOCX; `page=None` throughout

#### 2.1.5 `txt_reader.py` — `TxtReader`
- **Markdown Extensions:** `.md`, `.markdown`
- **Heading Parser:** ATX regex `^(#{1,6})\s+(.*)$`; level = `#` count
- **Paragraph Grouping:** Blank line terminates paragraph
- **Plain Text:** Single `PARAGRAPH` block for all other extensions
- **Encoding:** UTF-8 → latin-1 fallback

---

### 2.2 Intermediate Representation (`document_readers/structure.py`)

#### 2.2.1 Enums & Protocols
```python
class BlockType(str, Enum):
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST_ITEM = "list_item"
    TABLE = "table"
    PAGE_BREAK = "page_break"
    UNKNOWN = "unknown"

class TokenCounter(Protocol):
    def count(self, text: str) -> int: ...
```

#### 2.2.2 `Block` (Dataclass)
| Field | Type | Description |
|-------|------|-------------|
| `type` | `BlockType` | Discriminator for chunker |
| `text` | `str` | Flat text (always populated) |
| `level` | `Optional[int]` | Heading level (1=top); `None` for non-headings |
| `page` | `Optional[int]` | 1-indexed page; `None` if unknown |
| `rows` | `Optional[list[list[str]]]` | Table cells; `None` otherwise |
| `extra` | `dict` | Reader-specific metadata (style, font, etc.) |

#### 2.2.3 `DocumentStructure` (Dataclass)
| Field | Type | Description |
|-------|------|-------------|
| `source` | `str` | File path/identifier |
| `doc_type` | `str` | Format tag ("pdf", "docx", "txt", "md") |
| `blocks` | `list[Block]` | Ordered content blocks |
| `schema_version` | `str` | IR version ("1.0") |
| `metadata` | `dict` | Document-level metadata |

**Methods:**
```python
def iter_headings(self) -> list[Block]: ...
def ancestors_for(self, block: Block) -> list[Block]: ...  # Heading stack walk
def to_dict(self) -> dict: ...  # JSON-serializable
@classmethod
def from_dict(cls, data: dict) -> "DocumentStructure": ...
```

#### 2.2.4 `ChunkerConfig` (Dataclass)
| Field | Default | Description |
|-------|---------|-------------|
| `max_tokens` | 512 | Hard ceiling per chunk |
| `overlap_tokens` | 50 | Tokens carried from previous chunk |
| `heading_context` | `True` | Prepend ancestor headings to chunk |
| `table_row_limit` | 50 | Max rows per table sub-chunk |
| `split_long_paragraphs` | `True` | Enable sentence splitting |
| `min_tokens` | 50 | Packing preference (not enforced) |

#### 2.2.5 `Chunk` (Dataclass) — Chunker Output
| Field | Type | Description |
|-------|------|-------------|
| `text` | `str` | Chunk content (no prepended headings) |
| `chunk_id` | `str` | Deterministic: `source::block_range::sha1(text)[:12]` |
| `source` | `str` | Origin file path |
| `doc_type` | `str` | Format tag |
| `page_range` | `Optional[tuple[int, int]]` | `(min_page, max_page)` from blocks |
| `heading_path` | `list[str]` | Ancestor headings root→leaf |
| `block_types` | `list[BlockType]` | Types of blocks in chunk |
| `block_indices` | `list[int]` | Indices into `DocumentStructure.blocks` |
| `token_count` | `int` | Tokens in `text` (per counter) |
| `metadata` | `dict` | `is_continuation`, `chunk_index`, `table_rows`, `text_split`, `table_split` |

#### 2.2.6 Token Counters
- **`TiktokenCounter`**: `cl100k_base` encoding; requires `tiktoken`
- **`CharEstimator`**: `chars_per_token=4.0` fallback

---

### 2.3 Chunking (`chunkers/block_aware_recursive.py`)

#### 2.3.1 `BlockAwareRecursiveChunker`
```python
def __init__(self, config: Optional[ChunkerConfig]=None, token_counter: Optional[TokenCounter]=None):
    # Defaults: ChunkerConfig(), TiktokenCounter() or CharEstimator()
```

**Public API:**
```python
def chunk(self, doc: DocumentStructure) -> list[Chunk]: ...
```

#### 2.3.2 Internal: `ChunkBoundary` (Dataclass)
| Field | Type | Description |
|-------|------|-------------|
| `start_idx` | `int` | Inclusive block index |
| `end_idx` | `int` | Inclusive block index |
| `split_text` | `Optional[str]` | Text segment for split paragraphs |
| `table_rows` | `Optional[list[list[str]]]` | Rows for split tables |

#### 2.3.3 Phase 1: Boundary Determination (`_determine_boundaries`)
```python
def _determine_boundaries(self, doc: DocumentStructure) -> list[ChunkBoundary]:
    # Walks blocks in order, maintaining heading_stack
    # Greedy pack until max_tokens exceeded
    # Heading boundary: flush if new heading level <= current_section_level
    # Oversized block → _split_oversized_block()
```

**Heading Stack Logic:**
```python
def _update_heading_stack(self, stack: list[Block], heading: Block):
    level = heading.level or 1
    while stack and (stack[-1].level or 0) >= level:
        stack.pop()
    stack.append(heading)
```

#### 2.3.4 Oversized Block Splitting (`_split_oversized_block`)
| Block Type | Strategy |
|------------|----------|
| `TABLE` with `rows` | Split by data rows; repeat header row; respect `table_row_limit` |
| `PARAGRAPH` / `UNKNOWN` | Split by sentences (regex `(?<=[.!?])\s+`) |
| `HEADING`, `LIST_ITEM`, `CODE` | No split; emit as-is (may exceed `max_tokens`) |

#### 2.3.5 Phase 2: Build Chunks (`_build_chunks`)
- Converts `ChunkBoundary` → `Chunk`
- Applies token overlap: binary search on previous chunk tail for `overlap_tokens`
- Computes `page_range` from block pages (ignores `None`)
- Generates deterministic `chunk_id` via `_deterministic_chunk_id()`

#### 2.3.6 Deterministic Chunk ID
```python
def _deterministic_chunk_id(source: str, block_indices: list[int], text: str) -> str:
    block_range = "empty" if not block_indices else (
        str(block_indices[0]) if len(block_indices) == 1
        else f"{block_indices[0]}-{block_indices[-1]}"
    )
    content_hash = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
    normalized_source = str(Path(source).as_posix())  # Cross-platform
    return f"{normalized_source}::{block_range}::{content_hash}"
```

---

### 2.4 Embeddings (`embeddings/`)

#### 2.4.1 `base.py` — `Embedder` (Protocol)
```python
class Embedder(Protocol):
    @property
    def dimension(self) -> int: ...
    def embed(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, query: str) -> list[float]: ...
```

#### 2.4.2 `e5_embedder.py` — `E5Embedder`
| Parameter | Default | Description |
|-----------|---------|-------------|
| `model_name` | `"intfloat/e5-small-v2"` | Any E5-family model |
| `device` | `None` | `"cuda"`, `"mps"`, `"cpu"`, or `None` (auto) |
| `batch_size` | 32 | Encoding batch size |
| `normalize` | `True` | L2-normalize embeddings |

**Implementation:**
```python
def embed(self, texts: list[str]) -> list[list[float]]:
    passages = [f"passage: {t}" for t in texts]
    return self._model.encode(passages, batch_size=self.batch_size,
                              normalize_embeddings=self.normalize).tolist()

def embed_query(self, query: str) -> list[float]:
    return self._model.encode(f"query: {query}", normalize_embeddings=self.normalize).tolist()
```

**Model Dimensions:**
| Model | Dimension |
|-------|-----------|
| `intfloat/e5-small-v2` | 384 |
| `intfloat/e5-base-v2` | 768 |
| `intfloat/e5-large-v2` | 1024 |

---

### 2.5 Vector Store (`embeddings/vector_store.py`)

#### 2.5.1 `VectorStore`
```python
def __init__(self, path: str = "./chroma_db", collection_name: str = "chunks"):
    self.client = chromadb.PersistentClient(
        path=path,
        settings=Settings(anonymized_telemetry=False)
    )
    self.collection = self.client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}
    )
```

| Method | Signature | Description |
|--------|-----------|-------------|
| `upsert_chunks` | `(chunks: list[Chunk], embeddings: list[list[float]]) -> None` | Batch upsert by `chunk_id` |
| `search` | `(query_embedding: list[float], k: int=5, filter: Optional[dict]=None) -> list[dict]` | Returns `{id, text, metadata, distance}` |
| `delete_by_source` | `(source: str) -> None` | Delete all chunks from a file |
| `count` | `() -> int` | Total vectors in collection |
| `get_by_ids` | `(ids: list[str]) -> list[dict]` | Fetch by chunk IDs |

#### 2.5.2 Metadata Schema (ChromaDB)
```python
{
    "source": "documents/file.pdf",
    "page_start": 1,
    "page_end": 3,
    "file_type": "pdf",
    "heading_path": "Company Overview > Founders",
    "block_types": "heading,paragraph,paragraph",
    "chunk_index": 2
}
```
**Filter Examples:**
```python
where={"file_type": "pdf"}
where={"page_start": {"$gte": 5}}
where={"$and": [{"file_type": "docx"}, {"chunk_index": {"$lt": 10}}]}
```

---

### 2.6 RAG Pipeline (`rag_query.py`)

#### 2.6.1 Configuration (`RAGConfig`)
| Field | Default | Description |
|-------|---------|-------------|
| `top_k` | 5 | Retrieval count |
| `score_threshold` | 0.0 | Min cosine similarity (1 - distance) |
| `llm_base_url` | NVIDIA NIMs | OpenAI-compatible endpoint |
| `llm_api_key` | NVIDIA NIMs | API key |
| `llm_model` | `nvidia/nemotron-3.5-lightning-30b-a3b` | Model identifier |
| `llm_temperature` | 0.1 | Generation temperature |
| `llm_max_tokens` | 1024 | Max output tokens |
| `system_prompt` | (hardcoded) | Enforces single citation format |

#### 2.6.2 Data Classes
```python
@dataclass
class Citation:
    source: str           # Filename
    page_start: int
    page_end: int
    heading_path: str     # " > " joined
    score: float          # 1 - distance

@dataclass
class RAGAnswer:
    text: str
    best_citation: Optional[Citation]
    latency_ms: float
    query: str
```

#### 2.6.3 `RAGPipeline`
```python
def __init__(self, embedder: E5Embedder, store: VectorStore, config: Optional[RAGConfig]=None):
```

**Methods:**
| Method | Signature | Description |
|--------|-----------|-------------|
| `retrieve` | `(query: str) -> list[dict]` | Embed query → vector search → threshold filter |
| `build_context` | `(hits: list[dict]) -> tuple[str, list[Citation]]` | Format chunks with `[source | pages | heading]` headers |
| `generate_answer` | `(query: str, context: str) -> str` | Call NIMs LLM with system + user prompt |
| `query` | `(query: str) -> RAGAnswer` | Full pipeline with latency timing |
| `format_answer` | `(answer: RAGAnswer) -> str` | Appends single best citation |
| `interactive_loop` | `() -> None` | REPL with exit handling |

#### 2.6.4 Prompt Templates
**System Prompt:**
```
You are a helpful assistant that answers questions using ONLY the provided context.

Rules:
- Answer concisely and directly
- Include ONE inline citation at the end of your answer using [source_name] format
- If context is insufficient, say "I don't have enough information to answer"
- Do not list multiple sources or show reasoning
```

**User Prompt:**
```
Context:
{context}

Question: {query}

Answer:
```

---

### 2.7 CLI Entry Point (`main.py`)

#### 2.7.1 Argument Parsing
| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--reindex` | `bool` | `False` | Force rebuild |
| `--docs-dir` | `str` | `./documents` | Input directory |
| `--chroma-path` | `str` | `./chroma_db` | ChromaDB path |
| `--collection` | `str` | `rag_chunks` | Collection name |
| `--max-tokens` | `int` | 512 | Chunk size |
| `--overlap-tokens` | `int` | 50 | Overlap size |
| `--top-k` | `int` | 5 | Retrieval count |
| `--query` | `str` | `None` | Single query mode |
| `--interactive` | `bool` | `False` | REPL mode |

#### 2.7.2 Pipeline Functions
```python
def read_documents(directory: str) -> dict[str, DocumentStructure]: ...
def chunk_documents(documents: dict, **chunker_kwargs) -> dict[str, list[Chunk]]: ...
def embed_and_index(all_chunks: dict, embedder: E5Embedder, store: VectorStore) -> None: ...
def search_demo(store: VectorStore, embedder: E5Embedder, queries: list[str]) -> None: ...
def run_pipeline(args) -> tuple[E5Embedder, VectorStore]: ...
def build_rag_pipeline(args, embedder, store) -> RAGPipeline: ...
```

**Index Reuse Logic:**
```python
has_index = store.count() > 0
if args.reindex or not has_index:
    embedder, store = run_pipeline(args)  # Full rebuild
else:
    print(f"Using existing index: {store.count()} chunks")
```

---

## 3. Data Structures Summary

### 3.1 Document Flow Types
```
Path (str)
    ↓ DocumentReaderFactory.read_document()
DocumentStructure
    ↓ BlockAwareRecursiveChunker.chunk()
list[Chunk]
    ↓ E5Embedder.embed()
list[list[float]] (vectors)
    ↓ VectorStore.upsert_chunks()
ChromaDB Collection
    ↓ VectorStore.search() with query embedding
list[Hit] {id, text, metadata, distance}
    ↓ RAGPipeline.build_context()
context_str, list[Citation]
    ↓ RAGPipeline.generate_answer() via NIMs
answer_str
    ↓ RAGPipeline.format_answer()
RAGAnswer (text + best_citation + latency)
```

### 3.2 ChromaDB Record Schema
| Field | Type | Source |
|-------|------|--------|
| `id` | `str` | `Chunk.chunk_id` |
| `document` | `str` | `Chunk.text` |
| `embedding` | `list[float]` | `E5Embedder.embed()` |
| `metadata.source` | `str` | `Chunk.source` |
| `metadata.page_start` | `int` | `Chunk.page_range[0]` or -1 |
| `metadata.page_end` | `int` | `Chunk.page_range[1]` or -1 |
| `metadata.file_type` | `str` | `Chunk.doc_type` |
| `metadata.heading_path` | `str` | `" > ".join(Chunk.heading_path)` |
| `metadata.block_types` | `str` | `",".join(bt.value for bt in Chunk.block_types)` |
| `metadata.chunk_index` | `int` | `Chunk.metadata["chunk_index"]` |

---

## 4. API Contracts

### 4.1 Reader Interface
```python
# Input
file_path: Path

# Output (DocumentStructure)
{
    "source": "/abs/path/file.pdf",
    "doc_type": "pdf",
    "blocks": [
        {"type": "paragraph", "text": "...", "level": null, "page": 1, "rows": null, "extra": {"page": 1}},
        {"type": "heading", "text": "Introduction", "level": 1, "page": 1, "rows": null, "extra": {"style": "Heading 1"}}
    ],
    "schema_version": "1.0",
    "metadata": {"title": "Doc Title", "page_count": 10}
}
```

### 4.2 Chunker Interface
```python
# Input
DocumentStructure, ChunkerConfig

# Output (list[Chunk])
[
    {
        "text": "Introduction\n\nThe company was founded...",
        "chunk_id": "documents/file.pdf::0-2::a1b2c3d4e5f6",
        "source": "documents/file.pdf",
        "doc_type": "pdf",
        "page_range": (1, 1),
        "heading_path": ["Introduction"],
        "block_types": ["heading", "paragraph"],
        "block_indices": [0, 1],
        "token_count": 156,
        "metadata": {"is_continuation": false, "chunk_index": 0, "source": "...", "file_type": "pdf"}
    }
]
```

### 4.3 Embedder Interface
```python
# Input: list[str]
# Output: list[list[float]]  # len = dimension

# Input: str (query)
# Output: list[float]  # len = dimension
```

### 4.4 VectorStore Search Output
```python
# Input: query_embedding, k, filter
# Output: list[Hit]
[
    {
        "id": "documents/file.pdf::0-2::a1b2c3d4e5f6",
        "text": "Introduction\n\nThe company...",
        "metadata": {
            "source": "documents/file.pdf",
            "page_start": 1,
            "page_end": 1,
            "file_type": "pdf",
            "heading_path": "Introduction",
            "block_types": "heading,paragraph",
            "chunk_index": 0
        },
        "distance": 0.234  # Cosine distance (0=identical, 2=opposite)
    }
]
```

### 4.5 RAG Answer Output
```python
RAGAnswer(
    text="Aventro Motors was founded by Marcus Thorne and Elena Vance in 2015.",
    best_citation=Citation(
        source="About Aventro Motors.pdf",
        page_start=1,
        page_end=2,
        heading_path="Company Overview > Founders",
        score=0.892
    ),
    latency_ms=1247.3,
    query="Who founded Aventro Motors?"
)

# Formatted:
"""
Aventro Motors was founded by Marcus Thorne and Elena Vance in 2015.
Source: About Aventro Motors.pdf (p.1-2) → Company Overview > Founders
"""
```

---

## 5. Algorithms

### 5.1 Heading-Aware Boundary Detection
```python
# Pseudocode
heading_stack = []
current_start = 0
current_tokens = 0

for i, block in enumerate(doc.blocks):
    if block.type == HEADING:
        current_level = block.level or 1
        section_level = heading_stack[-1].level if heading_stack else None
        
        if section_level is not None and current_level <= section_level:
            # New section at same/higher level → flush
            emit_boundary(current_start, i-1)
            current_start = i
            current_tokens = 0
        
        update_heading_stack(heading_stack, block)
    
    block_tokens = count_tokens(block.text)
    
    if current_tokens + block_tokens > max_tokens and current_tokens > 0:
        emit_boundary(current_start, i-1)
        current_start = i
        current_tokens = 0
    
    if block_tokens > max_tokens:
        if current_tokens > 0:
            emit_boundary(current_start, i-1)
        sub_boundaries = split_oversized_block(block, i, heading_stack)
        boundaries.extend(sub_boundaries)
        current_start = i + 1
        current_tokens = 0
        continue
    
    current_tokens += block_tokens

emit_boundary(current_start, len(doc.blocks)-1)
```

### 5.2 Token Overlap (Binary Search)
```python
def _get_overlap_text(self, prev_text: str) -> str:
    target = self.config.overlap_tokens
    left, right = 0, len(prev_text)
    best = 0
    
    while left <= right:
        mid = (left + right) // 2
        candidate = prev_text[mid:]
        tokens = self._token_counter.count(candidate)
        if tokens <= target:
            best = mid
            right = mid - 1
        else:
            left = mid + 1
    
    return prev_text[best:] if best < len(prev_text) else ""
```
**Complexity:** O(log N) token counts per overlap application.

### 5.3 Table Splitting with Header Repeat
```python
header = rows[0]
data_rows = rows[1:]
current_rows = [header]
current_tokens = count_tokens(render(header))

for row in data_rows:
    row_tokens = count_tokens(render(row))
    if current_tokens + row_tokens > max_tokens and len(current_rows) > 1:
        emit_boundary(table_rows=current_rows)
        current_rows = [header]
        current_tokens = count_tokens(render(header))
    current_rows.append(row)
    current_tokens += row_tokens
    if len(current_rows) >= table_row_limit:
        emit_boundary(table_rows=current_rows)
        current_rows = [header]
        current_tokens = count_tokens(render(header))

if len(current_rows) > 1:
    emit_boundary(table_rows=current_rows)
```

### 5.4 Deterministic Chunk ID Generation
- **Source normalization:** `Path.as_posix()` for cross-platform consistency
- **Block range:** Single index or `start-end`
- **Content hash:** SHA1 of chunk text, 12 hex chars
- **Collision resistance:** 48 bits → negligible for <10M chunks

---

## 6. Configuration

### 6.1 Environment Variables
| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `NVIDIA_NIM_API_KEY` | Yes* | Hardcoded | Override in `rag_query.py` |
| `NVIDIA_NIM_BASE_URL` | No | `https://integrate.api.nvidia.com/v1` | NIMs endpoint |
| `NVIDIA_NIM_MODEL` | No | `nvidia/nemotron-3.5-lightning-30b-a3b` | Model name |

*Hardcoded fallback exists; env var not strictly required for demo.

### 6.2 Runtime Configuration (CLI)
All chunking and retrieval params configurable via `argparse` in `main.py` (see Section 2.7.1).

### 6.3 Hardcoded Constants
```python
# rag_query.py
NVIDIA_NIM_BASE_URL = "https://integrate.api.nvidia.com/v1"
NVIDIA_NIM_API_KEY = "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"
NVIDIA_NIM_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"

# chunkers/block_aware_recursive.py
Sentence split regex: r"(?<=[.!?])\s+"
Heading regex (DOCX): r"^Heading\s+(\d+)$" (IGNORECASE)
```

---

## 7. Error Handling

### 7.1 Document Reading
| Error | Handling |
|-------|----------|
| Unsupported extension | `ValueError` from factory; skipped in batch with warning |
| Corrupt PDF | `pymupdf` exception → caught, logged, skipped |
| Corrupt DOCX | `python-docx` exception → caught, logged, skipped |
| Encoding failure | UTF-8 → latin-1 fallback (TxtReader) |

### 7.2 Chunking
| Scenario | Behavior |
|----------|----------|
| Empty document | Returns `[]` |
| All blocks oversized | Each split independently; no packing |
| Zero token count | `CharEstimator` ensures ≥1 |

### 7.3 Embedding
| Error | Handling |
|-------|----------|
| OOM (GPU) | Falls back to CPU if `device=None`; batch size fixed |
| Model not found | `sentence_transformers` raises; crashes (fail-fast) |

### 7.4 Vector Store
| Error | Handling |
|-------|----------|
| ChromaDB lock | `PersistentClient` handles; retry not implemented |
| Collection missing | `get_or_create_collection` auto-creates |
| Dimension mismatch | ChromaDB validates on upsert; raises |

### 7.5 LLM Generation
| Error | Handling |
|-------|----------|
| API timeout | `openai` client default (no retry); propagates |
| Rate limit | No backoff; propagates |
| Empty response | Returns empty string; citation still attached |

---

## 8. Testing Strategy

### 8.1 Unit Tests (Recommended)
| Module | Test Cases |
|--------|------------|
| `DocumentReaderFactory` | Extension routing, custom registration, unknown extension |
| `PdfReader` | Multi-page, empty pages, metadata extraction |
| `DocxReader` | Heading levels, nested lists, tables, style variations |
| `TxtReader` | Markdown headings, blank-line paragraphs, plain text |
| `DocumentStructure.ancestors_for` | Deep nesting, same-level headings, no headings |
| `BlockAwareRecursiveChunker` | Packing, heading boundaries, sentence splits, table splits, overlap, deterministic IDs |
| `E5Embedder` | Passage/query prefixes, batch encoding, normalization |
| `VectorStore` | Upsert/search round-trip, metadata filtering, delete by source |
| `RAGPipeline` | Empty retrieval, threshold filter, citation formatting |

### 8.2 Integration Tests
- Full pipeline: `documents/` → index → query → answer
- Re-index idempotency (deterministic IDs)
- Cross-format chunking consistency

### 8.3 Quality Inspection
```bash
python test_chunking.py  # Visual chunk inspection
```
**Checklist:**
- [ ] Headings stay with their content
- [ ] Tables split with header repeat
- [ ] Overlap applied between chunks
- [ ] `heading_path` populated correctly
- [ ] Deterministic IDs on re-run
- [ ] Page ranges accurate

---

## 9. Deployment Considerations

### 9.1 Dependencies
```text
# Core
pymupdf>=1.23.0
python-docx>=1.1.0
sentence-transformers>=2.2.0
chromadb>=0.4.0
tiktoken>=0.5.0
openai>=1.0.0

# Implicit (transitive)
torch, transformers, tokenizers, numpy, hnswlib
```

### 9.2 Resource Requirements
| Component | CPU | RAM | GPU | Disk |
|-----------|-----|-----|-----|------|
| Readers | Low | Low | No | — |
| Chunker | Low | Low | No | — |
| E5Embedder (small) | Med | ~1GB | Optional | ~90MB model |
| ChromaDB | Low | ~500MB+ | No | Vectors + HNSW index |
| NIMs API | — | — | — | Network |

### 9.3 Scaling Limits (Current Design)
| Limit | Constraint |
|-------|------------|
| Documents | Single-machine file I/O |
| Chunks | ChromaDB single-node (~10M vectors practical) |
| Query latency | ~500ms embed + ~200ms search + ~1s LLM |
| Concurrent users | Not designed for concurrency (global ChromaDB client) |

### 9.4 Production Hardening (TODO)
- [ ] Replace hardcoded NIMs credentials with env vars / secret manager
- [ ] Add retry/backoff for NIMs API
- [ ] Connection pooling for ChromaDB
- [ ] Structured logging (JSON)
- [ ] Metrics (latency, chunk counts, retrieval scores)
- [ ] Health checks (index freshness, API connectivity)
- [ ] Batch query endpoint
- [ ] Authentication/authorization for query API

---

## Appendix A: File Map

```
custom_rag/
├── main.py                      # CLI, pipeline orchestration
├── rag_query.py                 # RAGPipeline, RAGConfig, Citation, RAGAnswer
├── requirements.txt
├── test_chunking.py             # Chunk quality inspection
├── documents/                   # Input corpus
├── chroma_db/                   # ChromaDB persistence
├── document_readers/
│   ├── __init__.py              # Exports: DocumentReaderFactory, DocumentStructure, Block, BlockType, Chunk, ChunkerConfig
│   ├── base.py                  # DocumentReader protocol
│   ├── factory.py               # DocumentReaderFactory
│   ├── structure.py             # All IR dataclasses + token counters
│   ├── pdf_reader.py            # PdfReader
│   ├── docx_reader.py           # DocxReader
│   └── txt_reader.py            # TxtReader
├── chunkers/
│   ├── __init__.py              # Exports: BlockAwareRecursiveChunker
│   └── block_aware_recursive.py # Chunker implementation
├── embeddings/
│   ├── __init__.py              # Exports: E5Embedder, VectorStore
│   ├── base.py                  # Embedder protocol
│   ├── e5_embedder.py           # E5Embedder
│   └── vector_store.py          # VectorStore (ChromaDB wrapper)
└── retriever/                   # Reserved for future strategies
```

---

## Appendix B: Extension Points

| Extension | Interface to Implement | Registration |
|-----------|------------------------|--------------|
| New document format | `DocumentReader` (base.py) | `DocumentReaderFactory.register_reader()` |
| New embedder | `Embedder` protocol (embeddings/base.py) | Pass to `RAGPipeline(embedder=...)` |
| New vector store | `VectorStore` methods | Pass to `RAGPipeline(store=...)` |
| New LLM provider | Modify `RAGPipeline.llm_client` property | Subclass or monkey-patch |
| New chunking strategy | Subclass `BlockAwareRecursiveChunker` or new class with `chunk(doc) -> list[Chunk]` | Pass to `chunk_documents()` |

---

*End of LLD*