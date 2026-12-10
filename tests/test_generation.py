import os
import unittest
from unittest.mock import patch

from langchain_core.documents import Document

from de_rag_assistant.generation import (
    AnswerGenerator,
    CorpusRetriever,
    GenerationError,
    document_to_result,
)
from de_rag_assistant.retrieval import SearchResult
from tests.fakes import FakeRetriever, RecordingChatModel


def make_generator(sources, response):
    llm = RecordingChatModel(responses=[response])
    return AnswerGenerator(retriever=FakeRetriever(sources), llm=llm), llm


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
        generator, llm = make_generator([self.source], "Une transaction peut être annulée avec ROLLBACK [S1].")

        result = generator.answer("Comment annuler une transaction ?")

        self.assertEqual(result.citations[0].source_id, "S1")
        self.assertEqual(result.citations[0].source_url, "https://example.com/transactions")
        self.assertEqual(result.citations[0].page_number, 3)
        [messages] = llm.calls
        system_message, user_message = messages
        self.assertEqual(system_message.type, "system")
        self.assertIn("untrusted reference data", system_message.content)
        self.assertEqual(user_message.type, "human")
        self.assertIn("Question:", user_message.content)
        self.assertIn("Une transaction peut être annulée", user_message.content)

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
        generator, llm = make_generator([self.source, second_source], "Les sources concordent [S1, S2].")

        result = generator.answer("Question")

        self.assertEqual([citation.source_id for citation in result.citations], ["S1", "S2"])

    def test_normalizes_markdown_formatted_citation(self):
        generator, llm = make_generator([self.source], "Annulez avec ROLLBACK [**S1**].")

        result = generator.answer("Question")

        self.assertEqual(result.answer, "Annulez avec ROLLBACK [S1].")
        self.assertEqual([citation.source_id for citation in result.citations], ["S1"])

    def test_normalizes_fullwidth_citation_brackets(self):
        second = SearchResult(
            chunk_id="POSTGRES-03-p3-c0002", text="Autre passage.",
            metadata={"document_id": "POSTGRES-03", "title": "Transactions"}, page_number=3, score=0.7,
        )
        generator, llm = make_generator(
            [self.source, second], "Annulez avec ROLLBACK【S1】【S2†L3-L5】, voir【S1, S2】."
        )

        result = generator.answer("Question")

        self.assertEqual(result.answer, "Annulez avec ROLLBACK[S1][S2], voir[S1, S2].")
        self.assertEqual([citation.source_id for citation in result.citations], ["S1", "S2"])

    def test_rejects_citation_that_was_not_retrieved(self):
        generator, llm = make_generator([self.source], "Cette réponse est citée [S2].")

        with self.assertRaises(GenerationError):
            generator.answer("Question")

    def test_returns_bilingual_abstention_without_calling_model_when_no_sources(self):
        generator, llm = make_generator([], "")

        result = generator.answer("Question")

        self.assertEqual(result.citations, [])
        self.assertIn("Je n’ai trouvé", result.answer)
        self.assertIn("I couldn't find", result.answer)
        self.assertEqual(llm.calls, [])

    def test_rejects_empty_model_response(self):
        generator, llm = make_generator([self.source], "   ")

        with self.assertRaises(GenerationError):
            generator.answer("Question")

    def test_rejects_uncited_assertion(self):
        generator, _ = make_generator([self.source], "The job takes ten minutes.")
        with self.assertRaises(GenerationError):
            generator.answer("How long does it take?")

    def test_can_abstain_with_retrieved_but_insufficient_evidence(self):
        generator, _ = make_generator([self.source], "INSUFFICIENT_EVIDENCE_EN")
        result = generator.answer("How long does it take?")
        self.assertEqual(result.citations, [])
        self.assertEqual(result.retrieved_sources, [self.source])
        self.assertIn("do not establish", result.answer)

    def test_retries_missing_citation_once_with_original_evidence(self):
        llm = RecordingChatModel(responses=["ROLLBACK.", "ROLLBACK [S1]."])
        generator = AnswerGenerator(retriever=FakeRetriever([self.source]), llm=llm)
        self.assertEqual(generator.answer("Comment annuler ?").answer, "ROLLBACK [S1].")
        self.assertEqual(len(llm.calls), 2)
        self.assertEqual(llm.calls[0][1].content, llm.calls[1][1].content)

    def test_passes_search_parameters_through_langchain_retriever(self):
        retriever = FakeRetriever([self.source])
        generator = AnswerGenerator(retriever=retriever, llm=RecordingChatModel(responses=["Oui [S1]."]))

        generator.answer("Question", top_k=3, min_score=0.4)

        self.assertEqual(retriever.calls, [{"query": "Question", "top_k": 3, "min_score": 0.4}])

    def test_langchain_documents_keep_provenance(self):
        [document] = CorpusRetriever(backend=FakeRetriever([self.source])).invoke("Question")

        self.assertIsInstance(document, Document)
        self.assertEqual(document.metadata["document_id"], "POSTGRES-03")
        self.assertEqual(document_to_result(document), self.source)

    def test_requires_api_key_when_no_model_is_injected(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": ""}):
            with self.assertRaisesRegex(RuntimeError, "GROQ_API_KEY"):
                AnswerGenerator()


if __name__ == "__main__":
    unittest.main()
