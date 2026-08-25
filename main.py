"""Main entry point for document processing pipeline.

Reads all supported documents in a directory into the structured IR
(`DocumentStructure`), chunks them, embeds them, indexes them,
and demonstrates retrieval. Also supports interactive RAG querying.
"""
import argparse
from pathlib import Path

from document_readers import DocumentReaderFactory
from document_readers import DocumentStructure
from chunkers import BlockAwareRecursiveChunker
from embeddings import get_e5_embedder, VectorStore
from rag_query import RAGPipeline, RAGConfig


def read_documents(directory: str) -> dict[str, DocumentStructure]:
    """
    Recursively read all supported documents in a directory.

    Args:
        directory: Path to the documents directory

    Returns:
        Dictionary mapping file paths to their structured IR
        (`DocumentStructure`).
    """
    documents: dict[str, DocumentStructure] = {}
    root_path = Path(directory)

    for file_path in root_path.rglob("*"):
        if file_path.is_file():
            try:
                doc = DocumentReaderFactory.read_document(file_path)
                documents[str(file_path)] = doc
                print(f"✓ Read: {file_path}")
            except ValueError as e:
                print(f"✗ Skipped {file_path}: {e}")

    return documents


def chunk_documents(documents: dict[str, DocumentStructure], **chunker_kwargs) -> dict[str, list]:
    """Chunk all documents using BlockAwareRecursiveChunker."""
    from document_readers.structure import ChunkerConfig
    
    # Extract config fields from kwargs
    config_fields = {"max_tokens", "overlap_tokens", "heading_context",
                     "table_row_limit", "split_long_paragraphs", "min_tokens"}
    config_kwargs = {k: v for k, v in chunker_kwargs.items() if k in config_fields}
    config = ChunkerConfig(**config_kwargs) if config_kwargs else ChunkerConfig()
    
    chunker = BlockAwareRecursiveChunker(config=config)
    all_chunks: dict[str, list] = {}

    for path, doc in documents.items():
        chunks = chunker.chunk(doc)
        all_chunks[path] = chunks
        print(f"✓ Chunked: {path} -> {len(chunks)} chunks")

    return all_chunks


def embed_and_index(all_chunks: dict[str, list], embedder: E5Embedder, store: VectorStore) -> None:
    """Embed all chunks and upsert into vector store."""
    print("\n" + "=" * 50)
    print("EMBEDDING & INDEXING")
    print("=" * 50)

    total_chunks = sum(len(c) for c in all_chunks.values())
    print(f"Embedding {total_chunks} chunks with {embedder.model_name} (dim={embedder.dimension})...")

    # Flatten all chunks
    flat_chunks = []
    for chunks in all_chunks.values():
        flat_chunks.extend(chunks)

    # Embed in batches
    texts = [c.text for c in flat_chunks]
    embeddings = embedder.embed(texts)

    # Upsert to vector store
    store.upsert_chunks(flat_chunks, embeddings)
    print(f"✓ Indexed {len(flat_chunks)} chunks")


def search_demo(store: VectorStore, embedder: E5Embedder, queries: list[str]) -> None:
    """Run search queries and display results."""
    print("\n" + "=" * 50)
    print("SEARCH DEMO")
    print("=" * 50)

    for query in queries:
        print(f"\n🔍 Query: {query}")
        query_emb = embedder.embed_query(query)
        hits = store.search(query_emb, k=3)

        for i, hit in enumerate(hits, 1):
            meta = hit["metadata"]
            src = Path(meta["source"]).name
            pages = f"pp.{meta['page_start']}-{meta['page_end']}" if meta["page_start"] != -1 else "N/A"
            heading = meta["heading_path"] or "(no heading)"
            dist = hit["distance"]
            print(f"  {i}. [{src} {pages}] {heading}")
            print(f"     dist={dist:.3f} | {hit['text'][:120]}...")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Document Processing & RAG Pipeline (NVIDIA Nemotron 3.5 Lightning)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  python main.py                          # Full pipeline: read, chunk, embed, index
  python main.py --interactive            # Start interactive RAG session
  python main.py --query "What is Aventro?"  # Single query
  python main.py --reindex                # Force re-index all documents
  python main.py --query "..." --top-k 10
""",
    )
    # Pipeline control
    parser.add_argument(
        "--reindex",
        action="store_true",
        help="Force re-index all documents (default: use existing index)",
    )
    parser.add_argument(
        "--docs-dir",
        default="./documents",
        help="Documents directory (default: ./documents)",
    )
    parser.add_argument(
        "--chroma-path",
        default="./chroma_db",
        help="ChromaDB persistence path (default: ./chroma_db)",
    )
    parser.add_argument(
        "--collection",
        default="rag_chunks",
        help="ChromaDB collection name (default: rag_chunks)",
    )

    # Chunking config
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="Max tokens per chunk (default: 512)",
    )
    parser.add_argument(
        "--overlap-tokens",
        type=int,
        default=50,
        help="Overlap tokens between chunks (default: 50)",
    )

    # Query mode
    parser.add_argument(
        "--query",
        type=str,
        help="Run a single query and exit",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Start interactive RAG session",
    )

    # Retrieval config (LLM is hardcoded to NVIDIA NIMs Nemotron 3.5 Lightning)
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of chunks to retrieve (default: 5)",
    )

    # Anti-hallucination guardrails
    parser.add_argument(
        "--min-chunks",
        type=int,
        default=2,
        help="Minimum chunks required for retrieval (default: 2)",
    )
    parser.add_argument(
        "--max-distance",
        type=float,
        default=0.2,
        help="Max cosine distance for retrieval (default: 0.2, i.e. cos>=0.8)",
    )
    parser.add_argument(
        "--min-best-score",
        type=float,
        default=0.80,
        help="Min cosine similarity for best hit (default: 0.80)",
    )

    # Security: Prompt injection protection
    parser.add_argument(
        "--no-input-sanitization",
        action="store_true",
        help="Disable input sanitization (default: enabled)",
    )
    parser.add_argument(
        "--no-context-sanitization",
        action="store_true",
        help="Disable context sanitization (default: enabled)",
    )
    parser.add_argument(
        "--no-output-validation",
        action="store_true",
        help="Disable output validation (default: enabled)",
    )

    return parser.parse_args()


def build_rag_pipeline(args, embedder: E5Embedder, store: VectorStore) -> RAGPipeline:
    """Create RAG pipeline from CLI args (LLM config is hardcoded to NVIDIA NIMs)."""
    config = RAGConfig(
        top_k=args.top_k,
        min_chunks_required=args.min_chunks,
        max_distance_threshold=args.max_distance,
        min_best_score=args.min_best_score,
        enable_input_sanitization=not args.no_input_sanitization,
        enable_context_sanitization=not args.no_context_sanitization,
        enable_output_validation=not args.no_output_validation,
    )
    return RAGPipeline(embedder=embedder, store=store, config=config)


def run_pipeline(args) -> tuple[E5Embedder, VectorStore]:
    """Run full document processing pipeline."""
    print(f"Reading documents from: {args.docs_dir}")
    print(f"Supported extensions: {DocumentReaderFactory.get_supported_extensions()}")
    print("-" * 50)

    documents = read_documents(args.docs_dir)

    print("-" * 50)
    print(f"Total documents read: {len(documents)}")
    for path, doc in documents.items():
        head_count = len(doc.iter_headings())
        print(
            f"\n--- {path} --- "
            f"doc_type={doc.doc_type} blocks={len(doc.blocks)} headings={head_count}"
        )
        for block in doc.blocks[:8]:
            lvl = f" (L{block.level})" if block.level is not None else ""
            pg = f" [p{block.page}]" if block.page is not None else ""
            print(f"  [{block.type.value}{lvl}{pg}] {block.text[:70]}")
        if len(doc.blocks) > 8:
            print(f"  ... ({len(doc.blocks) - 8} more blocks)")

    print("\n" + "=" * 50)
    print(f"CHUNKING (block_aware_recursive, max_tokens={args.max_tokens})")
    print("=" * 50)

    all_chunks = chunk_documents(documents, max_tokens=args.max_tokens, overlap_tokens=args.overlap_tokens)

    print("\n" + "-" * 50)
    print("CHUNK SUMMARIES")
    print("-" * 50)
    total_chunks = 0
    for path, chunks in all_chunks.items():
        total_chunks += len(chunks)
        print(f"\n--- {path} --- {len(chunks)} chunks")
        for c in chunks[:3]:
            pg = f" p{c.page_range[0]}-{c.page_range[1]}" if c.page_range else ""
            hp = f" | headings: {c.heading_path}" if c.heading_path else ""
            print(f"  [{c.token_count} tok{pg}{hp}] blocks {c.block_indices}: {c.text[:80]}...")
        if len(chunks) > 3:
            print(f"  ... ({len(chunks) - 3} more chunks)")

    print(f"\nTotal chunks: {total_chunks}")

    # --- Embedding & Indexing ---
    embedder = get_e5_embedder(model_name="intfloat/e5-small-v2")
    store = VectorStore(path=args.chroma_path, collection_name=args.collection)

    embed_and_index(all_chunks, embedder, store)

    return embedder, store


def run_search_demo(embedder: E5Embedder, store: VectorStore) -> None:
    """Run search demo queries."""
    queries = [
        "What is Aventro Motors company overview?",
        "Who are the founders of Aventro?",
        "Market risk interest rate risk",
        "Document processing system steps",
    ]
    search_demo(store, embedder, queries)
    print(f"\n✓ Total vectors in store: {store.count()}")


def main() -> None:
    args = parse_args()

    # Use singleton embedder - loads model only once
    embedder = get_e5_embedder(model_name="intfloat/e5-small-v2")
    store = VectorStore(path=args.chroma_path, collection_name=args.collection)

    # Check if index exists and has data
    has_index = store.count() > 0

    if args.reindex or not has_index:
        if not has_index:
            print("No existing index found. Building pipeline...")
        else:
            print("--reindex flag set. Rebuilding pipeline...")
        embedder, store = run_pipeline(args)
        run_search_demo(embedder, store)
    else:
        print(f"Using existing index: {store.count()} chunks")

    # Query modes
    if args.query:
        rag = build_rag_pipeline(args, embedder, store)
        print(f"\n🔍 Query: {args.query}")
        answer = rag.query(args.query)
        print(rag.format_answer(answer))
    elif args.interactive:
        rag = build_rag_pipeline(args, embedder, store)
        rag.interactive_loop()
    elif not args.reindex and has_index:
        # Default: run search demo if just using existing index
        run_search_demo(embedder, store)


if __name__ == "__main__":
    main()