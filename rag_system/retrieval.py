
"""Lexical retrieval helpers using BM25."""

import re
from collections.abc import Iterable, Mapping, Sequence

from rank_bm25 import BM25Okapi


def tokenize(text: str) -> list[str]:
    """Convert text into lowercase alphanumeric tokens."""
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


def bm25_retrieve(
    question: str,
    documents: Sequence[str | Mapping[str, object]],
    top_k: int = 3,
) -> list[dict]:
    """Retrieve the most relevant document chunks using BM25.

    Args:
        question: User query to search for.
        documents: Chunk strings or dictionaries containing a ``text`` key.
        top_k: Maximum number of matching chunks to return.

    Returns:
        Ranked dictionaries containing rank, chunk index, BM25 score, text,
        and any metadata supplied in an input dictionary.

    Raises:
        ValueError: If no documents are supplied or the question is empty.
    """
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")
    if not documents:
        raise ValueError("At least one document chunk is required.")
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    document_texts = [
        str(document["text"]) if isinstance(document, Mapping)
        else str(document)
        for document in documents
    ]
    tokenized_corpus = [tokenize(text) for text in document_texts]
    bm25_index = BM25Okapi(tokenized_corpus)
    scores = bm25_index.get_scores(tokenize(question))

    top_indices = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True,
    )[:top_k]

    results = []
    for rank, index in enumerate(top_indices, start=1):
        result = {
            "rank": rank,
            "chunk_index": index,
            "score": float(scores[index]),
            "text": document_texts[index],
        }
        if isinstance(documents[index], Mapping):
            result.update({
                key: value
                for key, value in documents[index].items()
                if key != "text"
            })
        results.append(result)
    return results
