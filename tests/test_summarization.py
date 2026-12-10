import tempfile
import unittest
from pathlib import Path

import numpy as np

from de_rag_assistant.summarization import SourceSummarizer, select_passages
from tests.fakes import RecordingChatModel


class FakeDocumentRetriever:
    def __init__(self, chunks, vectors):
        self.chunks, self.vectors = chunks, vectors

    def document_passages(self, document_id):
        if document_id != "DOC-01":
            return [], np.empty((0, 2), dtype=np.float32)
        return self.chunks, self.vectors


def _chunk(number, text):
    return {
        "chunk_id": f"DOC-01-phtml-c{number:04d}",
        "text": text,
        "metadata": {"document_id": "DOC-01", "title": "Guide Kafka", "source_url": "https://example.com"},
        "page_number": None,
    }


class SelectPassagesTests(unittest.TestCase):
    def test_keeps_every_passage_when_the_document_fits(self):
        vectors = np.eye(3, dtype=np.float32)

        self.assertEqual(select_passages(vectors, [10, 10, 10], budget_chars=100), [0, 1, 2])

    def test_prefers_varied_passages_within_budget_in_text_order(self):
        # Deux passages quasi identiques (0 et 1) et un passage différent (2).
        vectors = np.array([[1.0, 0.0], [0.999, 0.045], [0.0, 1.0]], dtype=np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)

        selected = select_passages(vectors, [50, 50, 50], budget_chars=100)

        self.assertEqual(len(selected), 2)
        self.assertIn(2, selected)
        self.assertEqual(selected, sorted(selected))


class SummarizerTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.cache = Path(self.directory.name) / "summaries.json"
        chunks = [_chunk(1, "Kafka stocke les événements."), _chunk(2, "Les partitions sont répliquées.")]
        self.retriever = FakeDocumentRetriever(chunks, np.eye(2, dtype=np.float32))

    def tearDown(self):
        self.directory.cleanup()

    def _summarizer(self, llm):
        return SourceSummarizer(
            retriever=self.retriever, llm=llm, model_name="test-model",
            cache_path=self.cache, index_dir=Path(self.directory.name),
        )

    def test_summary_cites_passages_and_is_cached_after_one_call(self):
        llm = RecordingChatModel(responses=["Ce guide présente Kafka.\n- Stockage [S1]\n- Réplication [S2]"])

        first = self._summarizer(llm).summarize("DOC-01")
        second = self._summarizer(RecordingChatModel(responses=["ne doit pas servir"])).summarize("DOC-01")

        self.assertEqual(len(llm.calls), 1)
        self.assertIn("Write in French", llm.calls[0][0].content)
        self.assertEqual([citation.source_id for citation in first.citations], ["S1", "S2"])
        self.assertFalse(first.cached)
        self.assertTrue(second.cached)
        self.assertEqual(second.summary, first.summary)
        self.assertEqual((second.passages_used, second.passages_total), (2, 2))

    def test_unknown_document_is_reported(self):
        with self.assertRaises(KeyError):
            self._summarizer(RecordingChatModel(responses=["x"])).summarize("INCONNU")


if __name__ == "__main__":
    unittest.main()
