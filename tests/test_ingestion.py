import csv
import json
import tempfile
import unittest
from pathlib import Path

import pymupdf

from de_rag_assistant.ingestion import ingest_manifest, save_documents


class IngestionTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        (self.root / "data" / "raw" / "html").mkdir(parents=True)
        (self.root / "data" / "raw" / "pdf").mkdir(parents=True)
        self.manifest_path = self.root / "data" / "manifest.csv"

    def tearDown(self):
        self.temporary_directory.cleanup()

    def _write_manifest(self, rows):
        fieldnames = [
            "document_id",
            "title",
            "subject",
            "language",
            "format",
            "source_url",
            "local_path",
        ]
        with self.manifest_path.open("w", encoding="utf-8", newline="") as manifest_file:
            writer = csv.DictWriter(manifest_file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    def test_extracts_html_content_and_preserves_manifest_metadata(self):
        html_path = self.root / "data" / "raw" / "html" / "sample.html"
        html_path.write_text(
            "<html><head><title>Titre de la page</title></head><body>"
            "<nav>Navigation ignorée</nav><main>"
            "<div class='navheader'>Prev Up Home Next</div>"
            "<ul id='markdown-toc'><li>Sommaire ignoré</li></ul>"
            "<h1>Contenu utile<a class='headerlink'>¶</a><a class='id_link'>#</a></h1>"
            "<script>Code ignoré</script><p>Texte extrait.</p>"
            "<div class='navfooter'>Prev Up Next</div></main></body></html>",
            encoding="utf-8",
        )
        self._write_manifest(
            [
                {
                    "document_id": "HTML-01",
                    "title": "Titre du manifeste",
                    "subject": "Python",
                    "language": "fr",
                    "format": "HTML",
                    "source_url": "https://example.com/doc",
                    "local_path": r"data\raw\html\sample.html",
                }
            ]
        )

        [document] = ingest_manifest(self.manifest_path)

        self.assertEqual(document.extracted_title, "Titre de la page")
        self.assertEqual(document.metadata["source_url"], "https://example.com/doc")
        self.assertIn("Contenu utile", document.pages[0].text)
        self.assertNotIn("Navigation ignorée", document.pages[0].text)
        self.assertNotIn("Sommaire ignoré", document.pages[0].text)
        self.assertNotIn("¶", document.pages[0].text)
        self.assertNotIn("Prev Up", document.pages[0].text)
        self.assertNotIn("#", document.pages[0].text)
        self.assertIsNone(document.pages[0].page_number)

    def test_extracts_pdf_text_with_one_based_page_numbers(self):
        pdf_path = self.root / "data" / "raw" / "pdf" / "sample.pdf"
        with pymupdf.open() as pdf:
            first_page = pdf.new_page()
            first_page.insert_text((72, 72), "Texte de la première page")
            second_page = pdf.new_page()
            second_page.insert_text((72, 72), "Texte de la deuxième page")
            pdf.set_metadata({"title": "Titre PDF intégré"})
            pdf.save(pdf_path)
        self._write_manifest(
            [
                {
                    "document_id": "PDF-01",
                    "title": "Titre du manifeste",
                    "subject": "Spark",
                    "language": "en",
                    "format": "PDF",
                    "source_url": "https://example.com/doc.pdf",
                    "local_path": r"data\raw\pdf\sample.pdf",
                }
            ]
        )

        [document] = ingest_manifest(self.manifest_path)

        self.assertEqual(document.extracted_title, "Titre PDF intégré")
        self.assertEqual([page.page_number for page in document.pages], [1, 2])
        self.assertIn("première page", document.pages[0].text)
        self.assertIn("deuxième page", document.pages[1].text)

    def test_reports_missing_source_file(self):
        self._write_manifest(
            [
                {
                    "document_id": "HTML-01",
                    "title": "Titre",
                    "subject": "Python",
                    "language": "fr",
                    "format": "HTML",
                    "source_url": "https://example.com/doc",
                    "local_path": r"data\raw\html\absent.html",
                }
            ]
        )

        with self.assertRaises(FileNotFoundError):
            ingest_manifest(self.manifest_path)

    def test_saves_extracted_documents_as_utf8_json(self):
        html_path = self.root / "data" / "raw" / "html" / "sample.html"
        html_path.write_text(
            "<html><head><title>Documentation française</title></head>"
            "<body><main><p>Texte avec des accents: données.</p></main></body></html>",
            encoding="utf-8",
        )
        self._write_manifest(
            [
                {
                    "document_id": "HTML-01",
                    "title": "Titre",
                    "subject": "Python",
                    "language": "fr",
                    "format": "HTML",
                    "source_url": "https://example.com/doc",
                    "local_path": r"data\raw\html\sample.html",
                }
            ]
        )
        output_path = self.root / "data" / "processed" / "documents.json"

        save_documents(ingest_manifest(self.manifest_path), output_path)

        [saved_document] = json.loads(output_path.read_text(encoding="utf-8"))
        self.assertEqual(saved_document["metadata"]["language"], "fr")
        self.assertEqual(saved_document["extracted_title"], "Documentation française")
        self.assertIn("données", saved_document["pages"][0]["text"])


if __name__ == "__main__":
    unittest.main()
