"""Génération d'embeddings et persistance d'un index FAISS."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# Choix justifié par l'évaluation (docs/evaluation.md) : multilingue, 512 jetons, CPU.
DEFAULT_MODEL = "intfloat/multilingual-e5-small"
# Préfixes attendus par les modèles entraînés avec instructions (famille E5).
_MODEL_PREFIXES = {
    "intfloat/multilingual-e5-small": ("query: ", "passage: "),
    "intfloat/multilingual-e5-base": ("query: ", "passage: "),
}
DEFAULT_CHUNKS_PATH = Path("data/processed/chunks.json")
DEFAULT_INDEX_DIR = Path("data/index")
_INDEX_FILENAME = "chunks.faiss"
_METADATA_FILENAME = "metadata.json"
_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class LoadedIndex:
    """Index vectoriel et enregistrements alignés sur l'ordre FAISS."""

    index: faiss.Index
    chunks: list[dict[str, Any]]
    model_name: str
    query_prefix: str = ""


def model_prefixes(model_name: str) -> tuple[str, str]:
    """Préfixes (question, passage) que le modèle attend devant le texte encodé."""
    return _MODEL_PREFIXES.get(model_name, ("", ""))


def encode_passages(
    model: SentenceTransformer,
    model_name: str,
    texts: Sequence[str],
    batch_size: int = 32,
    show_progress_bar: bool = False,
    allow_truncation: bool = False,
) -> np.ndarray:
    """Encode des passages après avoir vérifié qu'aucun ne dépasse la limite du modèle.

    Un passage trop long serait tronqué en silence : la fin ne serait jamais retrouvée.
    """
    _, passage_prefix = model_prefixes(model_name)
    inputs = [passage_prefix + text for text in texts]
    limit = model.max_seq_length
    lengths = [len(model.tokenizer(text)["input_ids"]) for text in inputs]
    too_long = sum(length > limit for length in lengths)
    if too_long and not allow_truncation:
        raise ValueError(
            f"{too_long} segments dépassent la limite de {limit} jetons du modèle {model_name}; "
            "réduisez la taille des segments"
        )
    return model.encode(
        inputs,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=show_progress_bar,
    )


def _validate_chunks(chunks: Any) -> list[dict[str, Any]]:
    if not isinstance(chunks, list) or not chunks:
        raise ValueError("Le fichier de segments doit contenir une liste non vide")

    chunk_ids = []
    for position, chunk in enumerate(chunks):
        if not isinstance(chunk, dict):
            raise ValueError(f"Segment invalide à la position {position}")
        if not isinstance(chunk.get("chunk_id"), str) or not chunk["chunk_id"]:
            raise ValueError(f"Identifiant manquant pour le segment à la position {position}")
        if not isinstance(chunk.get("text"), str) or not chunk["text"].strip():
            raise ValueError(f"Texte manquant pour le segment {chunk['chunk_id']}")
        if not isinstance(chunk.get("metadata"), dict):
            raise ValueError(f"Métadonnées invalides pour le segment {chunk['chunk_id']}")
        chunk_ids.append(chunk["chunk_id"])

    if len(set(chunk_ids)) != len(chunk_ids):
        raise ValueError("Les identifiants de segments doivent être uniques")
    return chunks


def load_chunks(chunks_path: Path = DEFAULT_CHUNKS_PATH) -> list[dict[str, Any]]:
    """Charge et valide les segments JSON produits par le module de découpage."""
    with Path(chunks_path).open(encoding="utf-8") as chunks_file:
        return _validate_chunks(json.load(chunks_file))


def create_faiss_index(embeddings: np.ndarray) -> faiss.Index:
    """Crée un index Inner Product à partir de vecteurs déjà normalisés."""
    vectors = np.asarray(embeddings, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] == 0 or vectors.shape[1] == 0:
        raise ValueError("Les embeddings doivent former une matrice non vide")
    if not np.isfinite(vectors).all():
        raise ValueError("Les embeddings contiennent des valeurs non finies")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-3):
        raise ValueError("Les embeddings doivent être normalisés avant l'indexation")

    vectors = np.ascontiguousarray(vectors)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def save_faiss_index(
    index: faiss.Index,
    chunks: Sequence[dict[str, Any]],
    model_name: str,
    index_dir: Path = DEFAULT_INDEX_DIR,
) -> None:
    """Enregistre l'index et les métadonnées des segments dans le même répertoire."""
    chunks = _validate_chunks(list(chunks))
    if index.metric_type != faiss.METRIC_INNER_PRODUCT:
        raise ValueError("L'index doit utiliser la similarité Inner Product")
    if index.ntotal != len(chunks):
        raise ValueError("Le nombre de vecteurs ne correspond pas au nombre de segments")

    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_dir / _INDEX_FILENAME))

    query_prefix, passage_prefix = model_prefixes(model_name)
    metadata = {
        "schema_version": _SCHEMA_VERSION,
        "model_name": model_name,
        "query_prefix": query_prefix,
        "passage_prefix": passage_prefix,
        "metric": "inner_product",
        "vectors_normalized": True,
        "embedding_dimension": index.d,
        "vector_count": index.ntotal,
        "chunks": chunks,
    }
    with (index_dir / _METADATA_FILENAME).open("w", encoding="utf-8", newline="\n") as metadata_file:
        json.dump(metadata, metadata_file, ensure_ascii=False, indent=2)
        metadata_file.write("\n")


def load_faiss_index(index_dir: Path = DEFAULT_INDEX_DIR) -> LoadedIndex:
    """Recharge l'index et vérifie l'alignement entre vecteurs et métadonnées."""
    index_dir = Path(index_dir)
    with (index_dir / _METADATA_FILENAME).open(encoding="utf-8") as metadata_file:
        metadata = json.load(metadata_file)
    if metadata.get("schema_version") != _SCHEMA_VERSION:
        raise ValueError("Version de métadonnées FAISS non prise en charge")
    if metadata.get("metric") != "inner_product" or metadata.get("vectors_normalized") is not True:
        raise ValueError("Configuration de similarité FAISS invalide")

    chunks = _validate_chunks(metadata.get("chunks"))
    index = faiss.read_index(str(index_dir / _INDEX_FILENAME))
    if index.metric_type != faiss.METRIC_INNER_PRODUCT:
        raise ValueError("L'index FAISS enregistré n'utilise pas Inner Product")
    if index.ntotal != len(chunks) or index.d != metadata.get("embedding_dimension"):
        raise ValueError("L'index et ses métadonnées ne correspondent pas")
    if index.ntotal != metadata.get("vector_count"):
        raise ValueError("Le nombre de vecteurs enregistré est incohérent")

    model_name = metadata.get("model_name")
    if not isinstance(model_name, str) or not model_name:
        raise ValueError("Nom du modèle d'embeddings manquant dans les métadonnées")
    query_prefix = metadata.get("query_prefix", "")
    if not isinstance(query_prefix, str):
        raise ValueError("Préfixe de question invalide dans les métadonnées")
    return LoadedIndex(index=index, chunks=chunks, model_name=model_name, query_prefix=query_prefix)


def build_index(
    chunks_path: Path = DEFAULT_CHUNKS_PATH,
    index_dir: Path = DEFAULT_INDEX_DIR,
    model_name: str = DEFAULT_MODEL,
    batch_size: int = 32,
) -> tuple[int, int]:
    """Encode les segments sur CPU et enregistre l'index et leurs métadonnées."""
    if batch_size <= 0:
        raise ValueError("batch_size doit être supérieur à zéro")
    chunks = load_chunks(chunks_path)
    model = SentenceTransformer(model_name, device="cpu")
    embeddings = encode_passages(
        model, model_name, [chunk["text"] for chunk in chunks], batch_size, show_progress_bar=True
    )
    index = create_faiss_index(embeddings)
    save_faiss_index(index, chunks, model_name, index_dir)
    return index.ntotal, index.d


def main() -> None:
    """Construit l'index du corpus avec le modèle multilingue par défaut."""
    count, dimension = build_index()
    print(f"Index FAISS créé: {count} vecteurs, dimension {dimension}, appareil CPU")


if __name__ == "__main__":
    main()
