import tempfile
import unittest
from pathlib import Path

import numpy as np

from de_rag_assistant.indexing import (
    create_faiss_index,
    encode_passages,
    load_faiss_index,
    save_faiss_index,
)


class IndexingTests(unittest.TestCase):
    def test_faiss_index_round_trip_preserves_chunk_alignment(self):
        chunks = [
            {
                "chunk_id": "DOC-01-p1-c0001",
                "text": "Données distribuées",
                "metadata": {"document_id": "DOC-01", "language": "fr"},
                "page_number": 1,
            },
            {
                "chunk_id": "DOC-02-phtml-c0001",
                "text": "Event streaming",
                "metadata": {"document_id": "DOC-02", "language": "en"},
                "page_number": None,
            },
        ]
        vectors = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        index = create_faiss_index(vectors)

        with tempfile.TemporaryDirectory() as temporary_directory:
            index_dir = Path(temporary_directory)
            save_faiss_index(index, chunks, "test-model", index_dir)
            loaded = load_faiss_index(index_dir)
            scores, positions = loaded.index.search(
                np.array([[0.9, 0.1]], dtype=np.float32),
                1,
            )

        self.assertEqual(loaded.model_name, "test-model")
        self.assertEqual(loaded.chunks[0]["chunk_id"], chunks[0]["chunk_id"])
        self.assertEqual(loaded.chunks[1]["metadata"]["language"], "en")
        self.assertEqual(int(positions[0][0]), 0)
        self.assertAlmostEqual(float(scores[0][0]), 0.9, places=5)

    def test_refuses_passages_longer_than_the_model_limit(self):
        class FakeModel:
            max_seq_length = 4

            def tokenizer(self, text):
                return {"input_ids": text.split()}

            def encode(self, texts, **kwargs):
                return np.ones((len(texts), 2), dtype=np.float32) / np.sqrt(2)

        with self.assertRaisesRegex(ValueError, "1 segments dépassent"):
            encode_passages(FakeModel(), "intfloat/multilingual-e5-small", ["un deux", "un deux trois quatre"])
        vectors = encode_passages(FakeModel(), "test-model", ["un deux trois quatre"])
        self.assertEqual(vectors.shape, (1, 2))

    def test_index_rejects_non_normalized_vectors(self):
        with self.assertRaises(ValueError):
            create_faiss_index(np.array([[2.0, 0.0]], dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
