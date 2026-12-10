"""Doublures de test partagées : aucun test n'appelle Groq."""

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field


class RecordingChatModel(BaseChatModel):
    """Modèle de chat LangChain qui renvoie des réponses fixées et garde les messages reçus."""

    responses: list[str]
    calls: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "recording"

    def _generate(self, messages: list[BaseMessage], stop: Any = None,
                  run_manager: Any = None, **kwargs: Any) -> ChatResult:
        self.calls.append(list(messages))
        content = self.responses[min(len(self.calls), len(self.responses)) - 1]
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])


class FakeRetriever:
    def __init__(self, results):
        self.results = results
        self.calls = []

    def search(self, query, top_k=5, min_score=None):
        self.calls.append({"query": query, "top_k": top_k, "min_score": min_score})
        return self.results[:top_k]
