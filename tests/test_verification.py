import json
import unittest

from de_rag_assistant.generation import AnswerGenerator, GenerationError
from de_rag_assistant.retrieval import SearchResult
from tests.fakes import FakeRetriever, RecordingChatModel


class VerificationTests(unittest.TestCase):
    def setUp(self):
        self.source = SearchResult("chunk", "The default is 200.", {}, None, 0.8)

    def generate(self, audit):
        model = RecordingChatModel(responses=["The default is 200 [S1].", json.dumps(audit)])
        generator = AnswerGenerator(retriever=FakeRetriever([self.source]), llm=model)
        return generator.answer("What is the default?", verify=True)

    def test_keeps_only_supported_claims_with_matching_quotes(self):
        result = self.generate({"language": "en", "missing_required": False, "claims": [
            {"text": "The default is 200.", "status": "supported", "source": "S1", "quote": "default is 200"},
            {"text": "It is always optimal.", "status": "insufficient"},
            {"text": "The default is zero.", "status": "contradicted"},
        ]})
        self.assertEqual(result.answer, "The default is 200. [S1]")
        self.assertEqual(result.citations[0].source_id, "S1")

    def test_abstains_if_only_quote_is_invented(self):
        result = self.generate({"language": "en", "missing_required": False, "claims": [
            {"text": "Use 500.", "status": "supported", "source": "S1", "quote": "default is 500"},
        ]})
        self.assertFalse(result.citations)
        self.assertIn("do not establish", result.answer)

    def test_invalid_audit_fails_explicitly(self):
        with self.assertRaises(GenerationError):
            self.generate({})
