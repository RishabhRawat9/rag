"""
RAG Query Module: Embed query → Search vector store → Generate answer with LLM.

Hardcoded to use NVIDIA NIMs API (Nemotron 3.5 Lightning).
"""
from dataclasses import dataclass
from typing import Optional
import os
import time

from openai import OpenAI
from embeddings import E5Embedder, VectorStore


# Hardcoded NVIDIA NIMs configuration
NVIDIA_NIM_BASE_URL = "https://integrate.api.nvidia.com/v1"
NVIDIA_NIM_API_KEY = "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"
NVIDIA_NIM_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"


@dataclass
class RAGConfig:
    """Configuration for RAG pipeline."""
    # Retrieval
    top_k: int = 5
    score_threshold: float = 0.0

    # LLM (hardcoded for NVIDIA NIMs)
    llm_base_url: str = NVIDIA_NIM_BASE_URL
    llm_api_key: str = NVIDIA_NIM_API_KEY
    llm_model: str = NVIDIA_NIM_MODEL
    llm_temperature: float = 0.1
    llm_max_tokens: int = 1024

    # Prompting
    system_prompt: str = (
        "You are a helpful assistant that answers questions using ONLY the provided context.\n\n"
        "Rules:\n"
        "- Answer concisely and directly\n"
        "- Include ONE inline citation at the end of your answer using [source_name] format\n"
        "- If context is insufficient, say \"I don't have enough information to answer\"\n"
        "- Do not list multiple sources or show reasoning\n"
    )


@dataclass
class Citation:
    """A citation referencing a retrieved chunk."""
    source: str
    page_start: int
    page_end: int
    heading_path: str
    score: float


@dataclass
class RAGAnswer:
    """Result of a RAG query."""
    text: str
    best_citation: Optional[Citation]
    latency_ms: float
    query: str


class RAGPipeline:
    """End-to-end RAG pipeline: query → retrieve → generate."""

    def __init__(
        self,
        embedder: E5Embedder,
        store: VectorStore,
        config: Optional[RAGConfig] = None,
    ):
        self.embedder = embedder
        self.store = store
        self.config = config or RAGConfig()
        self._llm_client: Optional[OpenAI] = None

    @property
    def llm_client(self) -> OpenAI:
        """Lazy-initialize OpenAI client with NVIDIA NIMs config."""
        if self._llm_client is None:
            self._llm_client = OpenAI(
                api_key=self.config.llm_api_key,
                base_url=self.config.llm_base_url,
            )
        return self._llm_client

    def retrieve(self, query: str) -> list[dict]:
        """Embed query and search vector store."""
        query_emb = self.embedder.embed_query(query)
        hits = self.store.search(query_emb, k=self.config.top_k)

        if self.config.score_threshold > 0:
            hits = [h for h in hits if h["distance"] <= (1 - self.config.score_threshold)]

        return hits

    def build_context(self, hits: list[dict]) -> tuple[str, list[Citation]]:
        """Format retrieved chunks into context string with citations."""
        context_parts = []
        citations = []

        for idx, hit in enumerate(hits):
            meta = hit["metadata"]
            source = meta["source"]
            source_name = os.path.basename(source)
            page_start = meta["page_start"]
            page_end = meta["page_end"]
            heading_path = meta["heading_path"] or "(no heading)"
            chunk_text = hit["text"]
            score = 1 - hit["distance"]

            citation = Citation(
                source=source_name,
                page_start=page_start,
                page_end=page_end,
                heading_path=heading_path,
                score=score,
            )
            citations.append(citation)

            page_info = (
                f"p.{page_start}-{page_end}" if page_start != -1 else "p.unknown"
            )
            heading_info = f" | {heading_path}" if heading_path != "(no heading)" else ""

            context_parts.append(
                f"[{source_name} | {page_info}{heading_info}]\n{chunk_text}"
            )

        context = "\n\n---\n\n".join(context_parts)
        return context, citations

    def generate_answer(self, query: str, context: str) -> str:
        """Call NVIDIA NIMs LLM to generate answer from context."""
        user_prompt = f"""Context:
{context}

Question: {query}

Answer:"""

        response = self.llm_client.chat.completions.create(
            model=self.config.llm_model,
            messages=[
                {"role": "system", "content": self.config.system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.config.llm_temperature,
            max_tokens=self.config.llm_max_tokens,
        )
        return response.choices[0].message.content.strip()

    def query(self, query: str) -> RAGAnswer:
        """Run full RAG pipeline for a single query."""
        start = time.perf_counter()

        hits = self.retrieve(query)
        if not hits:
            return RAGAnswer(
                text="I don't have enough information to answer.",
                best_citation=None,
                latency_ms=(time.perf_counter() - start) * 1000,
                query=query,
            )

        context, citations = self.build_context(hits)
        answer_text = self.generate_answer(query, context)

        # Pick best citation (highest score)
        best_citation = max(citations, key=lambda c: c.score) if citations else None

        latency_ms = (time.perf_counter() - start) * 1000

        return RAGAnswer(
            text=answer_text,
            best_citation=best_citation,
            latency_ms=latency_ms,
            query=query,
        )

    def format_answer(self, answer: RAGAnswer) -> str:
        """Format answer with single best source citation."""
        lines = [answer.text]

        if answer.best_citation:
            cit = answer.best_citation
            page_info = (
                f"p.{cit.page_start}-{cit.page_end}"
                if cit.page_start != -1
                else ""
            )
            source_line = f"\nSource: {cit.source}"
            if page_info:
                source_line += f" ({page_info})"
            if cit.heading_path != "(no heading)":
                source_line += f" → {cit.heading_path}"
            lines.append(source_line)

        return "\n".join(lines)

    def interactive_loop(self) -> None:
        """Run interactive query loop."""
        print("\n" + "=" * 60)
        print("🤖 RAG (NVIDIA Nemotron 3.5 Lightning) — Type 'exit' or 'quit' to leave")
        print("=" * 60)
        print(f"Indexed chunks: {self.store.count()}")
        print("-" * 60)

        while True:
            try:
                query = input("\n❓ Query: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n👋 Goodbye!")
                break

            if not query:
                continue
            if query.lower() in ("exit", "quit", "q"):
                print("👋 Goodbye!")
                break

            print("🔍 Searching...")
            answer = self.query(query)
            print("\n" + self.format_answer(answer))