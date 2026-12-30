import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import ollama
import redis
import requests
from pypdf import PdfReader

try:
    from .retrieval import bm25_retrieve
except ImportError:
    from retrieval import bm25_retrieve


@dataclass(frozen=True)
class RAGConfig:
    pdf_path: Path
    ollama_url: str = "http://localhost:11434"
    llm_model: str = "qwen3.5:4b"
    embed_model: str = "nomic-embed-text"
    chunk_size: int = 1000
    chunk_overlap: int = 150
    top_k: int = 3
    context_chars: int = 7000
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0
    cache_ttl: int = 86400 * 7
    similarity_threshold: float = 0.94
    embedding_batch_size: int = 16
    retrieval_method: str = "hybrid"


class PDFRAGSystem:
    def __init__(self, config: RAGConfig) -> None:
        self.config = config
        self.documents: list[dict] = []
        self.chunks: list[dict] = []
        self.document_embeddings: np.ndarray | None = None
        self.redis_client: redis.Redis | None = None
        self.cache_namespace = ""
        self.ollama_client = ollama.Client(host=config.ollama_url)

        self._check_ollama()
        self._load_documents()
        self._connect_redis()
        self._create_chunks()
        self._create_document_embeddings()

    def _check_ollama(self) -> None:
        try:
            response = requests.get(
                f"{self.config.ollama_url}/api/tags",
                timeout=10,
            )
            response.raise_for_status()
            available_models = [
                model["name"] for model in response.json().get("models", [])
            ]
        except requests.RequestException as exc:
            raise RuntimeError(
                "Ollama is not running. Start Ollama and retry."
            ) from exc

        missing = [
            model
            for model in (
                self.config.llm_model,
                self.config.embed_model,
            )
            if not any(
                name == model or name.startswith(model + ":")
                for name in available_models
            )
        ]
        if missing:
            commands = ", ".join(
                f"ollama pull {model}" for model in missing
            )
            raise RuntimeError(f"Missing Ollama models: {commands}")

    def _load_documents(self) -> None:
        pdf_path = self.config.pdf_path
        if not pdf_path.is_file():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        reader = PdfReader(str(pdf_path))
        self.documents = [
            {"page": page_number, "text": text.strip()}
            for page_number, page in enumerate(reader.pages, start=1)
            if (text := page.extract_text())
        ]

        if not self.documents:
            raise ValueError(
                "No extractable text found. Apply OCR before using this pipeline."
            )

    def _connect_redis(self) -> None:
        self.redis_client = redis.Redis(
            host=self.config.redis_host,
            port=self.config.redis_port,
            db=self.config.redis_db,
            decode_responses=True,
        )
        try:
            self.redis_client.ping()
        except redis.exceptions.ConnectionError as exc:
            raise RuntimeError(
                "Redis is not running. Start Redis and retry."
            ) from exc

        document_content = "\n".join(
            document["text"] for document in self.documents
        )
        document_hash = hashlib.sha256(
            document_content.encode("utf-8")
        ).hexdigest()[:16]

        model_names = (
            self.config.llm_model.replace(":", "_"),
            self.config.embed_model.replace(":", "_"),
        )
        self.cache_namespace = (
            f"pdf_rag:semantic_cache:{document_hash}:"
            f"{model_names[0]}:{model_names[1]}:"
        )

    @staticmethod
    def split_text(
        text: str,
        chunk_size: int,
        overlap: int,
    ) -> list[str]:
        chunks = []
        start = 0

        while start < len(text):
            end = min(start + chunk_size, len(text))

            if end < len(text):
                boundary = max(
                    text.rfind("\n", start, end),
                    text.rfind(". ", start, end),
                    text.rfind(" ", start, end),
                )
                if boundary > start + chunk_size * 0.6:
                    end = boundary + 1

            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)

            if end >= len(text):
                break

            start = max(end - overlap, start + 1)

        return chunks

    def _create_chunks(self) -> None:
        self.chunks = []
        for document in self.documents:
            page_chunks = self.split_text(
                document["text"],
                self.config.chunk_size,
                self.config.chunk_overlap,
            )
            self.chunks.extend(
                {"text": chunk, "page": document["page"]}
                for chunk in page_chunks
            )

    def _generate_embeddings(self, texts: Iterable[str]) -> np.ndarray:
        texts = list(texts)
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        response = requests.post(
            f"{self.config.ollama_url}/api/embed",
            json={
                "model": self.config.embed_model,
                "input": texts,
            },
            timeout=300,
        )
        response.raise_for_status()
        embeddings = np.asarray(
            response.json()["embeddings"],
            dtype=np.float32,
        )
        if embeddings.shape[0] != len(texts):
            raise RuntimeError("Ollama returned an unexpected embedding count.")
        return embeddings

    def _create_document_embeddings(self) -> None:
        batch_size = self.config.embedding_batch_size
        batches = [
            self.chunks[index:index + batch_size]
            for index in range(0, len(self.chunks), batch_size)
        ]

        embeddings = [
            self._generate_embeddings(
                chunk["text"] for chunk in batch
            )
            for batch in batches
        ]
        self.document_embeddings = np.vstack(embeddings).astype(
            np.float32
        )
        self.document_embeddings /= (
            np.linalg.norm(
                self.document_embeddings,
                axis=1,
                keepdims=True,
            )
            + 1e-10
        )

    @staticmethod
    def _normalize_embedding(
        embedding: np.ndarray,
    ) -> np.ndarray:
        embedding = np.asarray(embedding, dtype=np.float32)
        norm = np.linalg.norm(embedding)
        if norm < 1e-10:
            raise ValueError("Question embedding has zero norm.")
        return embedding / norm

    def find_cached_answer(
        self,
        question_embedding: np.ndarray,
    ) -> dict | None:
        best_match = None
        best_similarity = -1.0

        for key in self.redis_client.scan_iter(
            match=self.cache_namespace + "*",
            count=100,
        ):
            cached_json = self.redis_client.get(key)
            if not cached_json:
                continue

            try:
                cached_data = json.loads(cached_json)
                cached_embedding = np.asarray(
                    cached_data["embedding"],
                    dtype=np.float32,
                )
                similarity = float(
                    np.dot(question_embedding, cached_embedding)
                )
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue

            if similarity > best_similarity:
                best_similarity = similarity
                best_match = cached_data

        if (
            best_match is not None
            and best_similarity >= self.config.similarity_threshold
        ):
            return {
                "answer": best_match["answer"],
                "similarity": best_similarity,
                "original_question": best_match["question"],
            }
        return None

    def store_cached_answer(
        self,
        question: str,
        question_embedding: np.ndarray,
        answer: str,
    ) -> None:
        if not answer or not answer.strip():
            return

        cache_id = hashlib.sha256(
            question.strip().lower().encode("utf-8")
        ).hexdigest()
        cache_key = self.cache_namespace + cache_id
        cache_data = {
            "question": question,
            "embedding": question_embedding.tolist(),
            "answer": answer,
            "timestamp": time.time(),
        }
        self.redis_client.setex(
            cache_key,
            self.config.cache_ttl,
            json.dumps(cache_data),
        )

    def retrieve_context(
        self,
        question: str,
        query_embedding: np.ndarray | None = None,
        top_k: int | None = None,
    ) -> list[dict]:
        """Retrieve context using dense, BM25, or hybrid ranking."""
        result_count = top_k or self.config.top_k

        if query_embedding is None:
            query_embedding = self._generate_embeddings([question])[0]

        query_embedding = self._normalize_embedding(query_embedding)
        dense_scores = np.dot(self.document_embeddings, query_embedding)

        dense_results = [
            {
                "text": self.chunks[index]["text"],
                "page": self.chunks[index]["page"],
                "score": float(dense_scores[index]),
                "chunk_index": index,
            }
            for index in np.argsort(dense_scores)[::-1][:result_count]
        ]

        method = self.config.retrieval_method.lower()
        if method == "dense":
            return dense_results

        bm25_results = bm25_retrieve(
            question,
            self.chunks,
            top_k=result_count,
        )

        if method == "bm25":
            return [
                {
                    "text": result["text"],
                    "page": result["page"],
                    "score": result["score"],
                    "chunk_index": result["chunk_index"],
                }
                for result in bm25_results
            ]

        if method != "hybrid":
            raise ValueError(
                "retrieval_method must be 'dense', 'bm25', or 'hybrid'."
            )

        reciprocal_rank_fusion: dict[int, float] = {}
        for rank, result in enumerate(dense_results, start=1):
            index = result["chunk_index"]
            reciprocal_rank_fusion[index] = (
                reciprocal_rank_fusion.get(index, 0.0) + 1.0 / (60 + rank)
            )
        for rank, result in enumerate(bm25_results, start=1):
            index = result["chunk_index"]
            reciprocal_rank_fusion[index] = (
                reciprocal_rank_fusion.get(index, 0.0) + 1.0 / (60 + rank)
            )

        hybrid_indices = sorted(
            reciprocal_rank_fusion,
            key=reciprocal_rank_fusion.get,
            reverse=True,
        )[:result_count]
        return [
            {
                "text": self.chunks[index]["text"],
                "page": self.chunks[index]["page"],
                "score": reciprocal_rank_fusion[index],
                "chunk_index": index,
            }
            for index in hybrid_indices
        ]

    def generate_answer(
        self,
        question: str,
        retrieved_chunks: list[dict],
    ) -> str:
        context = "\n\n".join(
            f"[Page {item['page']}]\n{item['text']}"
            for item in retrieved_chunks
        )[:self.config.context_chars]

        prompt = f"""
You are an expert document question-answering assistant.

Answer the question using ONLY the provided context.

Rules:
1. Do not hallucinate.
2. If information is unavailable, say so.
3. Give a concise, structured answer.
4. Include relevant PDF page numbers.

DOCUMENT CONTEXT:
{context}

QUESTION:
{question}
"""
        response = self.ollama_client.chat(
            model=self.config.llm_model,
            messages=[{"role": "user", "content": prompt}],
            think=False,
            options={
                "temperature": 0.56,
                "num_ctx": 4096,
                "num_predict": 500,
            },
        )
        answer = response.message.content
        if not answer:
            raise RuntimeError("LLM returned an empty response.")
        return answer.strip()

    def ask(self, question: str) -> str:
        question = question.strip()
        if not question:
            raise ValueError("Question cannot be empty.")

        query_embedding = self._normalize_embedding(
            self._generate_embeddings([question])[0]
        )
        cached_result = self.find_cached_answer(query_embedding)
        if cached_result:
            print(
                "Redis cache hit "
                f"(matched: {cached_result['original_question']}; "
                f"similarity: {cached_result['similarity']:.4f})"
            )
            return cached_result["answer"]

        retrieved = self.retrieve_context(
            question,
            query_embedding=query_embedding,
        )
        answer = self.generate_answer(question, retrieved)
        self.store_cached_answer(question, query_embedding, answer)
        return answer


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    rag = PDFRAGSystem(
        RAGConfig(pdf_path=project_root / "rag_system" / "data" / "mck.pdf")
    )

    print("=" * 60)
    print("PDF RAG SYSTEM READY!")
    print("Enter a question. Type 'exit' to stop.")
    print("=" * 60)

    while True:
        question = input("Ask your question: ").strip()
        if question.lower() in {"exit", "quit", "stop"}:
            break
        if not question:
            continue

        try:
            print(rag.ask(question))
        except Exception as exc:
            print(f"Error: {exc}")


if __name__ == "__main__":
    main()
