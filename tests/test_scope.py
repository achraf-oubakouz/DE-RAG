import tempfile
import unittest
from pathlib import Path

import numpy as np

from de_rag_assistant.generation import AnswerGenerator
from de_rag_assistant.retrieval import SearchResult
from de_rag_assistant.scope import (
    FEATURE_NAMES,
    HandRule,
    ScopeDecision,
    ScopeDetector,
    ThresholdBaseline,
    corpus_vocabulary,
    extract_features,
    feature_vector,
    load_scope_dataset,
    question_names,
    question_terms,
    train_and_save,
)
from tests.fakes import FakeRetriever, RecordingChatModel

CORPUS = [
    "A Kafka consumer group shares the partitions of a topic between consumers.",
    "spark.sql.shuffle.partitions configures the number of partitions used for joins.",
    "Une transaction PostgreSQL se valide avec COMMIT et s'annule avec ROLLBACK.",
]


def result(document_id, score, text="Kafka consumer group partitions", language="en"):
    return SearchResult(chunk_id=f"{document_id}-c1", text=text,
                        metadata={"document_id": document_id, "language": language, "title": document_id},
                        page_number=None, score=score)


class FixedModel:
    """Modèle qui renvoie une probabilité fixée, pour tester la décision."""

    def __init__(self, probability):
        self.probability = probability

    def predict_proba(self, features):
        return np.array([[1 - self.probability, self.probability]] * len(features))


class TextFeaturesTest(unittest.TestCase):
    def test_question_terms_drop_stopwords_and_keep_technical_names(self):
        terms = question_terms("Comment annuler une transaction avec spark.sql.shuffle.partitions ?")
        self.assertIn("transaction", terms)
        self.assertIn("spark.sql.shuffle.partitions", terms)
        self.assertNotIn("comment", terms)
        self.assertNotIn("une", terms)

    def test_question_names_find_tools_but_not_ordinary_words(self):
        self.assertEqual(question_names("How do I set up a Jenkins pipeline?"), ["jenkins"])
        self.assertEqual(question_names("How do I index a MongoDB collection?"), ["mongodb"])
        self.assertEqual(question_names("Qu'est-ce qu'une jointure externe gauche ?"), [])

    def test_vocabulary_splits_dotted_names_and_ignores_accents(self):
        vocabulary = corpus_vocabulary(CORPUS)
        self.assertIn("spark.sql.shuffle.partitions", vocabulary)
        self.assertIn("shuffle", vocabulary)
        self.assertIn("annule", vocabulary)

    def test_features_flag_unknown_tool_and_weak_lexical_support(self):
        vocabulary = corpus_vocabulary(CORPUS)
        results = [result("KAFKA-01", 0.85), result("SPARK-01", 0.84), result("POSTGRES-01", 0.83),
                   result("KAFKA-01", 0.82), result("SPARK-02", 0.81)]
        inside = extract_features("What is a Kafka consumer group?", results, vocabulary)
        outside = extract_features("How do I set up a Jenkins pipeline?", results, vocabulary)
        self.assertEqual(inside["unknown_names"], 0.0)
        self.assertEqual(outside["unknown_names"], 1.0)
        self.assertGreater(inside["overlap_top1"], outside["overlap_top1"])
        self.assertAlmostEqual(inside["gap12"], 0.01)
        self.assertAlmostEqual(inside["top_doc_share"], 0.4)
        self.assertEqual(len(feature_vector(inside)), len(FEATURE_NAMES))

    def test_features_without_results_mean_out_of_corpus(self):
        features = extract_features("Quelle météo demain ?", [], set())
        self.assertEqual(features["top1"], 0.0)
        self.assertEqual(features["unknown_share"], 1.0)


class BaselinesTest(unittest.TestCase):
    def setUp(self):
        self.features = np.zeros((4, len(FEATURE_NAMES)))
        self.features[:, FEATURE_NAMES.index("top1")] = [0.90, 0.88, 0.80, 0.78]
        self.target = np.array([0, 0, 1, 1])

    def test_threshold_baseline_learns_the_separating_score(self):
        model = ThresholdBaseline().fit(self.features, self.target)
        self.assertEqual(model.predict_proba(self.features)[:, 1].tolist(), [0, 0, 1, 1])

    def test_hand_rule_also_blocks_unknown_tool_names(self):
        features = self.features.copy()
        features[0, FEATURE_NAMES.index("unknown_names")] = 1
        model = HandRule().fit(self.features, self.target)
        self.assertEqual(model.predict_proba(features)[:, 1].tolist(), [1, 0, 1, 1])


class DatasetTest(unittest.TestCase):
    def test_dataset_has_both_classes_and_unique_ids(self):
        rows = load_scope_dataset()
        self.assertGreaterEqual(sum(row["in_corpus"] for row in rows), 70)
        self.assertGreaterEqual(sum(not row["in_corpus"] for row in rows), 50)
        self.assertEqual(len({row["id"] for row in rows}), len(rows))
        self.assertTrue({"off_topic", "near_domain", "uncovered"} <= {row["category"] for row in rows})


class DetectorTest(unittest.TestCase):
    def test_detector_uses_its_threshold(self):
        results = [result("KAFKA-01", 0.9)]
        self.assertTrue(ScopeDetector(FixedModel(0.7), set(), threshold=0.6).decide("q", results).out_of_scope)
        self.assertFalse(ScopeDetector(FixedModel(0.5), set(), threshold=0.6).decide("q", results).out_of_scope)

    def test_saved_model_round_trip(self):
        rng = np.random.default_rng(0)
        features = rng.normal(size=(40, len(FEATURE_NAMES)))
        target = (features[:, 0] > 0).astype(int)
        with tempfile.TemporaryDirectory() as directory:
            self.assertIsNone(ScopeDetector.load(CORPUS_CHUNKS, Path(directory)))
            train_and_save(features, target, index_dir=Path(directory))
            detector = ScopeDetector.load(CORPUS_CHUNKS, Path(directory))
        self.assertIsNotNone(detector)
        self.assertEqual(detector.threshold, 0.6)
        self.assertIn("kafka", detector.vocabulary)


CORPUS_CHUNKS = [{"text": text} for text in CORPUS]


class FixedDetector:
    def __init__(self, out_of_scope):
        self.out_of_scope = out_of_scope
        self.calls = []

    def decide(self, question, results):
        self.calls.append(question)
        return ScopeDecision(self.out_of_scope, 0.9 if self.out_of_scope else 0.1, {})


class GeneratorIntegrationTest(unittest.TestCase):
    def test_out_of_scope_question_never_reaches_the_llm(self):
        llm = RecordingChatModel(responses=["ne doit pas servir [S1]"])
        generator = AnswerGenerator(retriever=FakeRetriever([result("KAFKA-01", 0.8)]), llm=llm,
                                    scope_detector=FixedDetector(True))
        answer = generator.answer("Donne-moi une recette de couscous")
        self.assertTrue(answer.out_of_scope)
        self.assertEqual(answer.citations, [])
        self.assertIn("sortir du corpus", answer.answer)
        self.assertEqual(llm.calls, [])

    def test_out_of_scope_message_follows_the_question_language(self):
        generator = AnswerGenerator(retriever=FakeRetriever([result("KAFKA-01", 0.8)]),
                                    llm=RecordingChatModel(responses=["x"]),
                                    scope_detector=FixedDetector(True))
        self.assertIn("outside the document corpus",
                      generator.answer("How do I bake a chocolate cake with the oven?").answer)

    def test_in_scope_question_is_answered_by_the_llm(self):
        llm = RecordingChatModel(responses=["Un groupe partage les partitions [S1]."])
        generator = AnswerGenerator(retriever=FakeRetriever([result("KAFKA-01", 0.9)]), llm=llm,
                                    scope_detector=FixedDetector(False))
        answer = generator.answer("Qu'est-ce qu'un consumer group Kafka ?")
        self.assertFalse(answer.out_of_scope)
        self.assertEqual(len(llm.calls), 1)

    def test_detector_is_skipped_when_the_retriever_has_no_corpus(self):
        generator = AnswerGenerator(retriever=FakeRetriever([result("KAFKA-01", 0.9)]),
                                    llm=RecordingChatModel(responses=["Réponse [S1]."]))
        self.assertIsNone(generator._scope)


if __name__ == "__main__":
    unittest.main()
