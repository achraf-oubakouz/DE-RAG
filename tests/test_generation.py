import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from de_rag_assistant.generation import AnswerGenerator, GenerationError
from de_rag_assistant.retrieval import SearchResult


class FakeRetriever:
    def __init__(self, results):
        self.results = results

    def search(self, query, top_k=5, min_score=None):
        return self.results


class FakeCompletions:
    def __init__(self, response_text):
        self.response_text = response_text
        self.call = None

    def create(self, *, model, messages, temperature, max_completion_tokens):
        self.call = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_completion_tokens": max_completion_tokens,
        }
        message = SimpleNamespace(content=self.response_text)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class FakeClient:
    def __init__(self, response_text):
        self.completions = FakeCompletions(response_text)
        self.chat = SimpleNamespace(completions=self.completions)


class GenerationTests(unittest.TestCase):
    def setUp(self):
        self.source = SearchResult(
            chunk_id="POSTGRES-03-p3-c0001",
            text="Une transaction peut être annulée avec ROLLBACK.",
            metadata={
                "document_id": "POSTGRES-03",
                "title": "Transactions",
                "source_url": "https://example.com/transactions",
                "language": "fr",
            },
            page_number=3,
            score=0.82,
        )

    def test_generates_answer_with_validated_citation_and_source(self):
        client = FakeClient("Une transaction peut être annulée avec ROLLBACK [S1].")
        generator = AnswerGenerator(
            retriever=FakeRetriever([self.source]),
            client=client,
            model_name="test-model",
        )

        result = generator.answer("Comment annuler une transaction ?")

        self.assertEqual(result.citations[0].source_id, "S1")
        self.assertEqual(result.citations[0].source_url, "https://example.com/transactions")
        self.assertEqual(result.citations[0].page_number, 3)
        call = client.completions.call
        self.assertEqual(call["model"], "test-model")
        self.assertEqual(call["temperature"], 0.2)
        self.assertEqual(call["max_completion_tokens"], 2048)
        system_message, user_message = call["messages"]
        self.assertEqual(system_message["role"], "system")
        self.assertIn("untrusted reference data", system_message["content"])
        self.assertEqual(user_message["role"], "user")
        self.assertIn("Question:", user_message["content"])
        self.assertIn("Une transaction peut être annulée", user_message["content"])

    def test_extracts_multiple_citations_from_one_marker(self):
        second_source = SearchResult(
            chunk_id="POSTGRES-02-p1-c0001",
            text="Un autre passage sur les transactions.",
            metadata={
                "document_id": "POSTGRES-02",
                "title": "Jointures",
                "source_url": "https://example.com/joins",
                "language": "fr",
            },
            page_number=1,
            score=0.71,
        )
        client = FakeClient("Les sources concordent [S1, S2].")
        generator = AnswerGenerator(
            retriever=FakeRetriever([self.source, second_source]),
            client=client,
            model_name="test-model",
        )

        result = generator.answer("Question")

        self.assertEqual([citation.source_id for citation in result.citations], ["S1", "S2"])

    def test_normalizes_markdown_formatted_citation(self):
        client = FakeClient("Annulez avec ROLLBACK [**S1**].")
        generator = AnswerGenerator(
            retriever=FakeRetriever([self.source]),
            client=client,
            model_name="test-model",
        )

        result = generator.answer("Question")

        self.assertEqual(result.answer, "Annulez avec ROLLBACK [S1].")
        self.assertEqual([citation.source_id for citation in result.citations], ["S1"])

    def test_rejects_citation_that_was_not_retrieved(self):
        client = FakeClient("Cette réponse est citée [S2].")
        generator = AnswerGenerator(
            retriever=FakeRetriever([self.source]),
            client=client,
            model_name="test-model",
        )

        with self.assertRaises(GenerationError):
            generator.answer("Question")

    def test_returns_bilingual_abstention_without_calling_model_when_no_sources(self):
        client = FakeClient("")
        generator = AnswerGenerator(
            retriever=FakeRetriever([]),
            client=client,
            model_name="test-model",
        )

        result = generator.answer("Question")

        self.assertEqual(result.citations, [])
        self.assertIn("Je n’ai trouvé", result.answer)
        self.assertIn("I couldn't find", result.answer)
        self.assertIsNone(client.completions.call)

    def test_rejects_empty_model_response(self):
        client = FakeClient("   ")
        generator = AnswerGenerator(
            retriever=FakeRetriever([self.source]),
            client=client,
            model_name="test-model",
        )

        with self.assertRaises(GenerationError):
            generator.answer("Question")

    def test_requires_api_key_when_no_client_is_injected(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": ""}):
            with self.assertRaisesRegex(RuntimeError, "GROQ_API_KEY"):
                AnswerGenerator()


if __name__ == "__main__":
    unittest.main()
