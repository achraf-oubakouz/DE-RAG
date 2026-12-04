"""Extraction du texte et des métadonnées des documents du corpus."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path, PureWindowsPath
from typing import Mapping

import pymupdf
from bs4 import BeautifulSoup

_REQUIRED_COLUMNS = {
    "document_id",
    "title",
    "subject",
    "language",
    "format",
    "source_url",
    "local_path",
}
_CONTENT_SELECTORS = (
    '[role="main"]',
    "main",
    "article",
    "#content",
    "#docContent",
    ".content",
    ".document",
)
_IRRELEVANT_SELECTORS = (
    "script",
    "style",
    "noscript",
    "svg",
    "nav",
    "aside",
    "footer",
    "#markdown-toc",
    ".headerlink",
    ".navheader",
    ".navfooter",
    ".id_link",
)


@dataclass(frozen=True)
class ExtractedPage:
    """Texte extrait d'une page; le numéro est absent pour les sources HTML."""

    text: str
    page_number: int | None = None


@dataclass(frozen=True)
class IngestedDocument:
    """Document extrait avec ses métadonnées originales du manifeste."""

    metadata: Mapping[str, str]
    extracted_title: str
    pages: list[ExtractedPage]


def _read_manifest(manifest_path: Path) -> list[dict[str, str]]:
    try:
        with manifest_path.open(encoding="utf-8-sig", newline="") as manifest_file:
            reader = csv.DictReader(manifest_file)
            if reader.fieldnames is None:
                raise ValueError(f"Le manifeste est vide: {manifest_path}")

            missing_columns = _REQUIRED_COLUMNS.difference(reader.fieldnames)
            if missing_columns:
                columns = ", ".join(sorted(missing_columns))
                raise ValueError(f"Colonnes manquantes dans {manifest_path}: {columns}")

            rows = [
                {key: (value or "").strip() for key, value in row.items() if key}
                for row in reader
                if any(value and value.strip() for value in row.values() if value)
            ]
    except OSError as error:
        raise OSError(f"Impossible de lire le manifeste {manifest_path}") from error

    for row_number, row in enumerate(rows, start=2):
        missing_values = [column for column in _REQUIRED_COLUMNS if not row.get(column)]
        if missing_values:
            columns = ", ".join(sorted(missing_values))
            raise ValueError(f"Valeurs manquantes à la ligne {row_number} du manifeste: {columns}")
    return rows


def _source_path(project_root: Path, local_path: str) -> Path:
    relative_path = PureWindowsPath(local_path)
    if relative_path.is_absolute() or relative_path.root or ".." in relative_path.parts:
        raise ValueError(f"Chemin de document invalide dans le manifeste: {local_path}")

    source_path = project_root.joinpath(*relative_path.parts)
    if not source_path.is_file():
        raise FileNotFoundError(f"Document introuvable: {source_path}")
    return source_path


def _extract_html(path: Path, metadata: Mapping[str, str]) -> IngestedDocument:
    soup = BeautifulSoup(path.read_bytes(), "html.parser")
    title = soup.title.get_text(" ", strip=True) if soup.title else metadata["title"]
    content = None
    for selector in _CONTENT_SELECTORS:
        content = soup.select_one(selector)
        if content is not None:
            break
    if content is None:
        content = soup.body or soup

    for element in content.select(",".join(_IRRELEVANT_SELECTORS)):
        element.decompose()

    text = content.get_text(separator="\n", strip=True)
    return IngestedDocument(
        metadata=dict(metadata),
        extracted_title=title,
        pages=[ExtractedPage(text=text)],
    )


def _extract_pdf(path: Path, metadata: Mapping[str, str]) -> IngestedDocument:
    with pymupdf.open(path) as pdf:
        title = (pdf.metadata or {}).get("title", "").strip() or metadata["title"]
        pages = [
            ExtractedPage(text=page.get_text("text", sort=True), page_number=page_number)
            for page_number, page in enumerate(pdf, start=1)
        ]
    return IngestedDocument(metadata=dict(metadata), extracted_title=title, pages=pages)


def ingest_manifest(manifest_path: Path) -> list[IngestedDocument]:
    """Extrait les documents référencés par un manifeste situé dans ``data``."""
    manifest_path = Path(manifest_path)
    project_root = manifest_path.resolve().parent.parent
    rows = _read_manifest(manifest_path)
    documents = []

    for metadata in rows:
        source_path = _source_path(project_root, metadata["local_path"])
        document_format = metadata["format"].upper()
        if document_format == "HTML":
            document = _extract_html(source_path, metadata)
        elif document_format == "PDF":
            document = _extract_pdf(source_path, metadata)
        else:
            raise ValueError(
                f"Format non pris en charge pour {metadata['document_id']}: {metadata['format']}"
            )
        documents.append(document)

    return documents


def save_documents(documents: list[IngestedDocument], output_path: Path) -> None:
    """Enregistre le texte extrait et ses métadonnées dans un fichier JSON."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as output_file:
        json.dump(
            [asdict(document) for document in documents],
            output_file,
            ensure_ascii=False,
            indent=2,
        )
        output_file.write("\n")


def main() -> None:
    """Extrait le manifeste du projet et enregistre le résultat dans data/processed/."""
    manifest_path = Path("data/manifest.csv")
    documents = ingest_manifest(manifest_path)
    output_path = manifest_path.parent / "processed" / "documents.json"
    save_documents(documents, output_path)
    print(f"{len(documents)} documents extraits dans {output_path}")


if __name__ == "__main__":
    main()
