"""Recherche sémantique des segments dans l'index FAISS."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from sentence_transformers import SentenceTransformer

from de_rag_assistant.indexing import DEFAULT_INDEX_DIR, LoadedIndex, load_faiss_index


_IDENTIFIER = re.compile(r"\b[a-zA-Z][a-zA-Z0-9]*(?:[._][a-zA-Z0-9]+)+\b")


@dataclass(frozen=True)
class SearchResult:
    """Segment retrouvé avec son score et ses métadonnées de provenance."""

    chunk_id: str
    text: str
    metadata: Mapping[str, Any]
    page_number: int | None
    score: float


def search_index(
    loaded_index: LoadedIndex,
    query_embedding: np.ndarray,
    top_k: int = 5,
    min_score: float | None = None,
    query_text: str = "",
) -> list[SearchResult]:
    """Recherche les vecteurs les plus proches et retourne leur provenance."""
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k doit être un entier supérieur à zéro")
    if min_score is not None and not -1.0 <= min_score <= 1.0:
        raise ValueError("min_score doit être compris entre -1 et 1")

    query = np.asarray(query_embedding, dtype=np.float32)
    if query.ndim == 1:
        query = query.reshape(1, -1)
    if query.shape != (1, loaded_index.index.d) or not np.isfinite(query).all():
        raise ValueError("L'embedding de la question ne correspond pas à la dimension de l'index")
    if not np.allclose(np.linalg.norm(query, axis=1), 1.0, atol=1e-3):
        raise ValueError("L'embedding de la question doit être normalisé")

    names = set(_IDENTIFIER.findall(query_text.casefold()))
    candidate_count = loaded_index.index.ntotal if names else min(top_k, loaded_index.index.ntotal)
    scores, positions = loaded_index.index.search(query, candidate_count)
    results = []
    for score, position in zip(scores[0], positions[0]):
        if position < 0:
            continue
        score = float(score)
        if min_score is not None and score < min_score:
            continue

        chunk = loaded_index.chunks[int(position)]
        results.append(
            SearchResult(
                chunk_id=chunk["chunk_id"],
                text=chunk["text"],
                metadata=dict(chunk["metadata"]),
                page_number=chunk.get("page_number"),
                score=score,
            )
        )
    if names:
        # Le tri stable conserve l'ordre de similarité à nombre de noms égal.
        results.sort(
            key=lambda result: len(names.intersection(_IDENTIFIER.findall(result.text.casefold()))),
            reverse=True,
        )
    return results[:top_k]


class Retriever:
    """Charge une fois le modèle et l'index pour effectuer plusieurs recherches."""

    def __init__(self, index_dir: Path = DEFAULT_INDEX_DIR) -> None:
        self._loaded_index = load_faiss_index(index_dir)
        self._model = SentenceTransformer(self._loaded_index.model_name, device="cpu")

    @property
    def chunks(self) -> list[dict[str, Any]]:
        """Passages indexés, avec leur texte et leurs métadonnées."""
        return self._loaded_index.chunks

    def search(
        self,
        query: str,
        top_k: int = 5,
        min_score: float | None = None,
    ) -> list[SearchResult]:
        if not query.strip():
            raise ValueError("La question ne peut pas être vide")
        query_embedding = self._model.encode(
            [self._loaded_index.query_prefix + query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return search_index(self._loaded_index, query_embedding, top_k, min_score, query)

    def document_passages(self, document_id: str) -> tuple[list[dict[str, Any]], np.ndarray]:
        """Passages d'un document dans l'ordre du texte, avec leurs vecteurs indexés."""
        loaded = self._loaded_index
        positions = [
            position for position, chunk in enumerate(loaded.chunks)
            if chunk["metadata"].get("document_id") == document_id
        ]
        if not positions:
            return [], np.empty((0, loaded.index.d), dtype=np.float32)
        vectors = np.vstack([loaded.index.reconstruct(position) for position in positions])
        return [loaded.chunks[position] for position in positions], vectors


def main() -> None:
    """Exécute une recherche depuis la ligne de commande."""
    parser = argparse.ArgumentParser(description="Recherche sémantique dans le corpus DE-RAG.")
    parser.add_argument("query", help="Question en français ou en anglais")
    parser.add_argument("--top-k", type=int, default=5, help="Nombre maximal de résultats (défaut: 5)")
    parser.add_argument(
        "--min-score",
        type=float,
        default=None,
        help="Seuil cosinus optionnel entre -1 et 1 (aucun seuil par défaut)",
    )
    arguments = parser.parse_args()

    retriever = Retriever()
    results = retriever.search(arguments.query, arguments.top_k, arguments.min_score)
    print(json.dumps([asdict(result) for result in results], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
