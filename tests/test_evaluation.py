import unittest

from de_rag_assistant.evaluation import cited_sentences, first_relevant_rank, retrieval_metrics


class EvaluationTests(unittest.TestCase):
    def test_first_relevant_rank_is_one_based(self):
        self.assertEqual(first_relevant_rank(["A", "B", "C"], ["B", "C"]), 2)
        self.assertIsNone(first_relevant_rank(["A"], ["B"]))

    def test_retrieval_metrics(self):
        metrics = retrieval_metrics([1, 2, None, 4])

        self.assertEqual(metrics["hit@1"], 0.25)
        self.assertEqual(metrics["hit@3"], 0.5)
        self.assertEqual(metrics["hit@5"], 0.75)
        self.assertAlmostEqual(metrics["mrr@10"], (1 + 1 / 2 + 1 / 4) / 4)

    def test_cited_sentences_pairs_each_claim_with_its_labels(self):
        answer = (
            "Une transaction est atomique [S1]. ROLLBACK annule les changements [S1, S3].\n"
            "Phrase sans citation. Ok [S2]."
        )

        self.assertEqual(cited_sentences(answer), [
            ("Une transaction est atomique .", ["S1"]),
            ("ROLLBACK annule les changements .", ["S1", "S3"]),
            ("Phrase sans citation.", ["S2"]),
        ])

    def test_citation_alone_on_its_line_supports_the_text_before_it(self):
        answer = "Utilisez une fenêtre glissante :\nbeam.WindowInto(SlidingWindows(30, 5))\n[S5]"

        self.assertEqual(cited_sentences(answer), [("beam.WindowInto(SlidingWindows(30, 5))", ["S5"])])


if __name__ == "__main__":
    unittest.main()
