import json
import tempfile
import unittest
from pathlib import Path

from de_rag_assistant.chunking import chunk_documents, clean_text, save_chunks, split_text
from de_rag_assistant.ingestion import ExtractedPage, IngestedDocument


class ChunkingTests(unittest.TestCase):
    def test_clean_text_normalizes_spacing_and_repeated_blank_lines(self):
        cleaned = clean_text("  Première   ligne  \r\n\r\n\r\n Deuxième\tligne ")

        self.assertEqual(cleaned, "Première ligne\n\nDeuxième ligne")

    def test_split_text_respects_size_and_overlap_settings(self):
        text = "Une phrase technique qui décrit un traitement de données. " * 20

        chunks = split_text(text, max_chars=100, overlap=20)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(0 < len(chunk) <= 100 for chunk in chunks))
        self.assertTrue(any(chunks[index][-10:] in chunks[index + 1] for index in range(len(chunks) - 1)))

    def test_chunks_preserve_document_and_page_provenance(self):
        document = IngestedDocument(
            metadata={
                "document_id": "PDF-01",
                "title": "Guide technique",
                "source_url": "https://example.com/guide.pdf",
                "language": "fr",
            },
            extracted_title="Guide technique",
            pages=[
                ExtractedPage(text="Données distribuées. " * 10, page_number=1),
                ExtractedPage(text="Traitement par lots. " * 10, page_number=2),
            ],
        )

        chunks = chunk_documents([document], max_chars=80, overlap=10)

        self.assertTrue(all(chunk.metadata["document_id"] == "PDF-01" for chunk in chunks))
        self.assertEqual({chunk.page_number for chunk in chunks}, {1, 2})
        self.assertEqual(len({chunk.chunk_id for chunk in chunks}), len(chunks))
        self.assertTrue(all(len(chunk.text) <= 80 for chunk in chunks))

    def test_saves_chunks_as_utf8_json(self):
        document = IngestedDocument(
            metadata={"document_id": "HTML-01", "language": "fr"},
            extracted_title="Données",
            pages=[ExtractedPage(text="Les données sont utiles.")],
        )
        chunks = chunk_documents([document])

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "chunks.json"
            save_chunks(chunks, output_path)
            [saved_chunk] = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(saved_chunk["chunk_id"], "HTML-01-phtml-c0001")
        self.assertEqual(saved_chunk["metadata"]["language"], "fr")
        self.assertIn("données", saved_chunk["text"])


if __name__ == "__main__":
    unittest.main()
