"""Extraction du texte et des métadonnées des documents du corpus."""

from __future__ import annotations

import csv
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path, PureWindowsPath
from typing import Mapping

import pymupdf
from bs4 import BeautifulSoup, NavigableString, Tag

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
    # Documentation PostgreSQL : le chapitre complet, sans le menu du site.
    "div.sect1",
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
    "button",
    # Barre d'outils, bandeaux et pied d'article de Microsoft Learn.
    "#ms--content-header",
    "#article-header-page-actions",
    "#article-metadata",
    ".notification",
    "[hidden]",
    "template",
    # Bandeau de version (Kafka) et fil d'Ariane (Airflow, Sphinx).
    ".pageinfo",
    ".taxonomy",
    "#article-header",
    ".breadcrumb",
    ".breadcrumbs",
    '[aria-label="breadcrumbs"]',
)
# Éléments de bloc : un retour à la ligne les sépare, le reste du texte reste sur sa ligne.
_BLOCK_TAGS = {
    "address", "article", "blockquote", "dd", "div", "dl", "dt", "figcaption", "figure",
    "footer", "h1", "h2", "h3", "h4", "h5", "h6", "header", "hr", "li", "main", "ol",
    "p", "pre", "section", "table", "tbody", "thead", "tr", "ul",
}
_CELL_TAGS = {"td", "th"}
INTERNAL_DIR = Path("data/raw/internal")
INTERNAL_EXTENSIONS = (".md", ".txt", ".docx", ".pdf")
_FRENCH_HINTS = re.compile(r"\b(le|la|les|des|une|est|pour|avec|dans|que|sont)\b", re.IGNORECASE)
_ENGLISH_HINTS = re.compile(r"\b(the|and|is|for|with|in|that|are|of|to)\b", re.IGNORECASE)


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

    return IngestedDocument(
        metadata=dict(metadata),
        extracted_title=title,
        pages=[ExtractedPage(text=_html_to_text(content))],
    )


def _html_to_text(content: Tag) -> str:
    """Convertit le HTML en texte sans couper les phrases ni le code en ligne.

    Les espaces du source HTML sont réduits hors des blocs <pre>; les éléments de bloc
    et les retours <br> deviennent des retours à la ligne, les cellules sont séparées.
    """
    for node in list(content.find_all(string=True)):
        if type(node) is not NavigableString:
            node.extract()  # commentaires, CDATA, déclarations
        elif node.find_parent("pre") is None:
            node.replace_with(re.sub(r"\s+", " ", str(node)))
    for br in content.find_all("br"):
        br.replace_with("\n")
    for element in content.find_all(True):
        if element.name in _BLOCK_TAGS:
            element.insert_before(NavigableString("\n\n"))
            element.append(NavigableString("\n\n"))
        elif element.name in _CELL_TAGS:
            element.append(NavigableString(" | "))
    return content.get_text()


def _guess_language(text: str) -> str:
    sample = text[:5000]
    return "fr" if len(_FRENCH_HINTS.findall(sample)) >= len(_ENGLISH_HINTS.findall(sample)) else "en"


def ingest_internal_directory(directory: Path = INTERNAL_DIR) -> list[IngestedDocument]:
    """Charge les documents internes (Markdown, texte, Word, PDF) avec LlamaIndex.

    Aucun manifeste n'est nécessaire : l'identifiant, le titre et la langue sont
    déduits du fichier. Les pages des PDF restent séparées pour les citations.
    """
    directory = Path(directory)
    if not directory.is_dir():
        return []
    files = sorted(
        path for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in INTERNAL_EXTENSIONS
    )
    if not files:
        return []

    from llama_index.core import SimpleDirectoryReader

    documents = []
    for path in files:
        loaded = SimpleDirectoryReader(input_files=[str(path)]).load_data()
        pages = []
        for position, item in enumerate(loaded, start=1):
            text = item.get_content()
            if not text.strip():
                continue
            page_label = item.metadata.get("page_label")
            page_number = None
            if path.suffix.lower() == ".pdf":
                page_number = int(page_label) if str(page_label).isdigit() else position
            pages.append(ExtractedPage(text=text, page_number=page_number))
        if not pages:
            raise ValueError(f"Aucun texte exploitable dans le document interne {path}")

        full_text = "\n".join(page.text for page in pages)
        heading = next(
            (line.lstrip("# ").strip() for line in full_text.splitlines() if line.strip()),
            path.stem,
        )
        slug = re.sub(r"[^A-Za-z0-9]+", "-", path.stem).strip("-").upper()
        metadata = {
            "document_id": f"INTERNE-{slug}",
            "title": heading[:120] or path.stem,
            "subject": "Base interne",
            "language": _guess_language(full_text),
            "format": path.suffix.lstrip(".").upper(),
            "source_url": "",
            "local_path": path.as_posix(),
            "source_type": "Internal document",
        }
        documents.append(IngestedDocument(metadata=metadata, extracted_title=metadata["title"], pages=pages))
    return documents


def ingest_corpus(
    manifest_path: Path = Path("data/manifest.csv"),
    internal_dir: Path = INTERNAL_DIR,
) -> list[IngestedDocument]:
    """Corpus complet : documents publics du manifeste et base documentaire interne."""
    documents = ingest_manifest(manifest_path) + ingest_internal_directory(internal_dir)
    identifiers = [document.metadata["document_id"] for document in documents]
    duplicates = {identifier for identifier in identifiers if identifiers.count(identifier) > 1}
    if duplicates:
        raise ValueError(f"Identifiants de documents en double: {', '.join(sorted(duplicates))}")
    return documents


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
    """Extrait le corpus du projet et enregistre le résultat dans data/processed/."""
    manifest_path = Path("data/manifest.csv")
    documents = ingest_corpus(manifest_path)
    output_path = manifest_path.parent / "processed" / "documents.json"
    save_documents(documents, output_path)
    print(f"{len(documents)} documents extraits dans {output_path}")


if __name__ == "__main__":
    main()
