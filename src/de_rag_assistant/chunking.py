"""Nettoyage du texte extrait et création de segments avec provenance."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

from de_rag_assistant.ingestion import IngestedDocument, ingest_manifest

_SENTENCE_BOUNDARY = re.compile(r"""[.!?]["')\]]*\s+""")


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


def split_text(text: str, max_chars: int = 1200, overlap: int = 150) -> list[str]:
    """Découpe un texte en segments bornés, en privilégiant les frontières naturelles."""
    if max_chars <= 0:
        raise ValueError("max_chars doit être supérieur à zéro")
    if overlap < 0 or overlap >= max_chars:
        raise ValueError("overlap doit être compris entre zéro et max_chars exclu")

    text = clean_text(text)
    if not text:
        return []

    chunks = []
    start = 0
    while start < len(text):
        hard_end = min(start + max_chars, len(text))
        end = hard_end

        if hard_end < len(text):
            boundary_floor = start + int(max_chars * 0.7)
            paragraph_end = text.rfind("\n\n", boundary_floor, hard_end)
            if paragraph_end > boundary_floor:
                end = paragraph_end
            else:
                sentence_matches = list(
                    _SENTENCE_BOUNDARY.finditer(text, boundary_floor, hard_end)
                )
                if sentence_matches:
                    end = sentence_matches[-1].end()
                else:
                    line_end = text.rfind("\n", boundary_floor, hard_end)
                    word_end = text.rfind(" ", boundary_floor, hard_end)
                    natural_end = max(line_end, word_end)
                    if natural_end > boundary_floor:
                        end = natural_end

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end == len(text):
            break

        next_start = max(start + 1, end - overlap)
        preceding_space = max(
            text.rfind(" ", start, next_start),
            text.rfind("\n", start, next_start),
        )
        if preceding_space >= start:
            next_start = preceding_space + 1
        while next_start < end and text[next_start].isspace():
            next_start += 1
        start = next_start

    return chunks


def chunk_documents(
    documents: Sequence[IngestedDocument],
    max_chars: int = 1200,
    overlap: int = 150,
) -> list[TextChunk]:
    """Nettoie et segmente les pages sans mélanger documents ni numéros de page."""
    chunks = []
    for document in documents:
        document_id = document.metadata.get("document_id")
        if not document_id:
            raise ValueError("Une métadonnée document_id est requise pour créer les segments")

        document_chunks = []
        for page in document.pages:
            page_chunks = split_text(page.text, max_chars=max_chars, overlap=overlap)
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
    manifest_path = Path("data/manifest.csv")
    documents = ingest_manifest(manifest_path)
    chunks = chunk_documents(documents)
    output_path = manifest_path.parent / "processed" / "chunks.json"
    save_chunks(chunks, output_path)
    print(f"{len(chunks)} segments enregistrés dans {output_path}")


if __name__ == "__main__":
    main()
