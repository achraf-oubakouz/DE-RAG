import unittest

import numpy as np

from de_rag_assistant.indexing import LoadedIndex, create_faiss_index
from de_rag_assistant.retrieval import search_index


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.chunks = [
            {
                "chunk_id": "SQL-01-phtml-c0001",
                "text": "Transactions SQL et validation des changements.",
                "metadata": {
                    "document_id": "SQL-01",
                    "title": "Transactions",
                    "source_url": "https://example.com/transactions",
                    "language": "fr",
                },
                "page_number": None,
            },
            {
                "chunk_id": "KAFKA-01-phtml-c0001",
                "text": "Kafka topics and event streams.",
                "metadata": {
                    "document_id": "KAFKA-01",
                    "title": "Kafka",
                    "source_url": "https://example.com/kafka",
                    "language": "en",
                },
                "page_number": None,
            },
            {
                "chunk_id": "PDF-01-p2-c0001",
                "text": "Page two about batch processing.",
                "metadata": {
                    "document_id": "PDF-01",
                    "title": "Batch processing",
                    "source_url": "https://example.com/batch.pdf",
                    "language": "en",
                },
                "page_number": 2,
            },
        ]
        vectors = np.array(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [0.8, 0.6],
            ],
            dtype=np.float32,
        )
        self.loaded_index = LoadedIndex(
            index=create_faiss_index(vectors),
            chunks=self.chunks,
            model_name="test-model",
        )

    def test_returns_top_k_with_scores_and_source_metadata(self):
        results = search_index(self.loaded_index, np.array([1.0, 0.0]), top_k=2)

        self.assertEqual([result.chunk_id for result in results], [
            "SQL-01-phtml-c0001",
            "PDF-01-p2-c0001",
        ])
        self.assertAlmostEqual(results[0].score, 1.0)
        self.assertEqual(results[0].metadata["source_url"], "https://example.com/transactions")
        self.assertEqual(results[1].page_number, 2)

    def test_optional_similarity_threshold_filters_results(self):
        results = search_index(
            self.loaded_index,
            np.array([1.0, 0.0]),
            top_k=3,
            min_score=0.75,
        )

        self.assertEqual(
            [result.chunk_id for result in results],
            ["SQL-01-phtml-c0001", "PDF-01-p2-c0001"],
        )

    def test_exact_identifier_outside_semantic_top_k(self):
        self.chunks[0]["text"] = "spark.sql.shuffle.partitions.extra"
        self.chunks[1]["text"] = "Use spark.sql.shuffle.partitions."
        results = search_index(
            self.loaded_index, np.array([1.0, 0.0]), top_k=1,
            query_text="How to set SPARK.SQL.SHUFFLE.PARTITIONS?",
        )
        self.assertEqual(results[0].chunk_id, self.chunks[1]["chunk_id"])
        self.assertEqual(results[0].score, 0.0)

    def test_rejects_invalid_search_parameters(self):
        with self.assertRaises(ValueError):
            search_index(self.loaded_index, np.array([1.0, 0.0]), top_k=0)
        with self.assertRaises(ValueError):
            search_index(self.loaded_index, np.array([1.0, 0.0]), min_score=1.1)
        with self.assertRaises(ValueError):
            search_index(self.loaded_index, np.array([1.0, 0.0, 0.0]))


if __name__ == "__main__":
    unittest.main()
