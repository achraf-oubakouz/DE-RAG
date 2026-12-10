"""Nettoyage du texte extrait et création de segments avec provenance."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from de_rag_assistant.ingestion import IngestedDocument, ingest_corpus

# Fin de phrase suivie d'une majuscule, d'un chiffre ou d'une ouverture.
_SENTENCE_BOUNDARY = re.compile(r"""[.!?]["')\]»]*\s+(?=[A-ZÀ-Ý0-9«"(\[])""")
# Choix justifiés par l'évaluation (docs/evaluation.md) : jetons du modèle d'embeddings.
DEFAULT_CHUNK_TOKENS = 250
DEFAULT_OVERLAP_TOKENS = 40


@dataclass(frozen=True)
class TextChunk:
    """Segment de texte associé à ses métadonnées et à sa page source."""

    chunk_id: str
    text: str
    metadata: Mapping[str, str]
    page_number: int | None


def clean_text(text: str) -> str:
    """Normalise Unicode et espaces sans supprimer les retours à la ligne utiles."""
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    lines = [re.sub(r"[ \t\f\v]+", " ", line).strip() for line in text.split("\n")]

    cleaned_lines = []
    previous_line_was_blank = False
    for line in lines:
        is_blank = not line
        if is_blank and previous_line_was_blank:
            continue
        cleaned_lines.append(line)
        previous_line_was_blank = is_blank

    return "\n".join(cleaned_lines).strip()


Tokenizer = Callable[[str], Sequence[Any]]


def _characters(text: str) -> list[str]:
    return list(text)


def split_sentences(text: str) -> list[str]:
    """Découpe en phrases (français et anglais) en gardant les espaces de chaque phrase.

    Remplace le découpeur NLTK de LlamaIndex : même résultat sur toutes les machines,
    sans fichier de données à télécharger.
    """
    sentences, start = [], 0
    for match in _SENTENCE_BOUNDARY.finditer(text):
        sentences.append(text[start:match.end()])
        start = match.end()
    if start < len(text):
        sentences.append(text[start:])
    return sentences


def embedding_tokenizer(model_name: str) -> Tokenizer:
    """Compte les jetons avec le tokenizer du modèle d'embeddings, sans jetons spéciaux."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return lambda text: tokenizer.encode(text, add_special_tokens=False)


def split_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_TOKENS,
    chunk_overlap: int = DEFAULT_OVERLAP_TOKENS,
    tokenizer: Tokenizer | None = None,
) -> list[str]:
    """Découpe un texte avec le SentenceSplitter de LlamaIndex.

    La taille est mesurée avec ``tokenizer`` (jetons du modèle d'embeddings) ou, à
    défaut, en caractères. Les frontières de paragraphe puis de phrase sont privilégiées.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size doit être supérieur à zéro")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap doit être compris entre zéro et chunk_size exclu")

    text = clean_text(text)
    if not text:
        return []

    from llama_index.core.node_parser import SentenceSplitter

    splitter = SentenceSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        tokenizer=tokenizer or _characters,
        paragraph_separator="\n\n",
        chunking_tokenizer_fn=split_sentences,
    )
    return [chunk.strip() for chunk in splitter.split_text(text) if chunk.strip()]


def chunk_documents(
    documents: Sequence[IngestedDocument],
    chunk_size: int = DEFAULT_CHUNK_TOKENS,
    chunk_overlap: int = DEFAULT_OVERLAP_TOKENS,
    tokenizer: Tokenizer | None = None,
) -> list[TextChunk]:
    """Nettoie et segmente les pages sans mélanger documents ni numéros de page."""
    chunks = []
    for document in documents:
        document_id = document.metadata.get("document_id")
        if not document_id:
            raise ValueError("Une métadonnée document_id est requise pour créer les segments")

        document_chunks = []
        for page in document.pages:
            page_chunks = split_text(page.text, chunk_size, chunk_overlap, tokenizer)
            for chunk_number, text in enumerate(page_chunks, start=1):
                page_label = str(page.page_number) if page.page_number is not None else "html"
                document_chunks.append(
                    TextChunk(
                        chunk_id=f"{document_id}-p{page_label}-c{chunk_number:04d}",
                        text=text,
                        metadata=dict(document.metadata),
                        page_number=page.page_number,
                    )
                )

        if not document_chunks:
            raise ValueError(f"Aucun texte exploitable pour le document {document_id}")
        chunks.extend(document_chunks)

    return chunks


def save_chunks(chunks: Sequence[TextChunk], output_path: Path) -> None:
    """Enregistre les segments et leur provenance dans un fichier JSON UTF-8."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as output_file:
        json.dump([asdict(chunk) for chunk in chunks], output_file, ensure_ascii=False, indent=2)
        output_file.write("\n")


def main() -> None:
    """Extrait et segmente le corpus dans data/processed/chunks.json."""
    from de_rag_assistant.indexing import DEFAULT_MODEL

    manifest_path = Path("data/manifest.csv")
    documents = ingest_corpus(manifest_path)
    chunks = chunk_documents(documents, tokenizer=embedding_tokenizer(DEFAULT_MODEL))
    output_path = manifest_path.parent / "processed" / "chunks.json"
    save_chunks(chunks, output_path)
    print(f"{len(chunks)} segments enregistrés dans {output_path}")


if __name__ == "__main__":
    main()
