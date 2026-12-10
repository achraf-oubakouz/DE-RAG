import json
import tempfile
import unittest
from pathlib import Path

from de_rag_assistant.chunking import (
    chunk_documents,
    clean_text,
    save_chunks,
    split_sentences,
    split_text,
)
from de_rag_assistant.ingestion import ExtractedPage, IngestedDocument


class ChunkingTests(unittest.TestCase):
    def test_clean_text_normalizes_spacing_and_repeated_blank_lines(self):
        cleaned = clean_text("  Première   ligne  \r\n\r\n\r\n Deuxième\tligne ")

        self.assertEqual(cleaned, "Première ligne\n\nDeuxième ligne")

    def test_split_text_respects_size_and_overlap_settings(self):
        text = "Une phrase technique qui décrit un traitement de données. " * 20

        chunks = split_text(text, chunk_size=100, chunk_overlap=20)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(0 < len(chunk) <= 100 for chunk in chunks))
        self.assertTrue(any(chunks[index][-10:] in chunks[index + 1] for index in range(len(chunks) - 1)))

    def test_split_text_counts_size_with_the_given_tokenizer(self):
        text = "Kafka réplique les partitions entre les brokers. " * 40
        words = lambda value: value.split()

        chunks = split_text(text, chunk_size=30, chunk_overlap=5, tokenizer=words)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(words(chunk)) <= 30 for chunk in chunks))

    def test_split_text_prefers_paragraph_boundaries(self):
        first = "Premier paragraphe sur les transactions. " * 3
        second = "Second paragraphe sur Kafka. " * 3

        chunks = split_text(first + "\n\n" + second, chunk_size=160, chunk_overlap=0)

        self.assertEqual(chunks, [first.strip(), second.strip()])

    def test_split_sentences_keeps_spacing_and_abbreviation_like_tokens(self):
        sentences = split_sentences("Utilisez list.append(x). Ensuite, appelez pop(). fin")

        self.assertEqual("".join(sentences), "Utilisez list.append(x). Ensuite, appelez pop(). fin")
        self.assertEqual(sentences[0], "Utilisez list.append(x). ")

    def test_rejects_invalid_chunk_settings(self):
        with self.assertRaises(ValueError):
            split_text("texte", chunk_size=0)
        with self.assertRaises(ValueError):
            split_text("texte", chunk_size=10, chunk_overlap=10)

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

        chunks = chunk_documents([document], chunk_size=80, chunk_overlap=10)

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
