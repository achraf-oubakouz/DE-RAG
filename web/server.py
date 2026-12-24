"""Interface HTTP locale du pipeline de génération."""

import argparse
import json
import os
import re
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

from de_rag_assistant.generation import AnswerGenerator
from de_rag_assistant.indexing import DEFAULT_INDEX_DIR
from de_rag_assistant.retrieval import Retriever
from de_rag_assistant.summarization import SourceSummarizer


ASSETS = Path(__file__).parent
ROUTES = {
    "/": ("index.html", "text/html"),
    "/style.css": ("style.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
}
_DOCUMENT_ID = re.compile(r"[A-Z0-9][A-Z0-9-]{0,99}")


_corpus_stats = None


def corpus_stats():
    """Nombre de documents et de passages de l'index, lu une fois au premier appel."""
    global _corpus_stats
    if _corpus_stats is None:
        try:
            metadata = json.loads((DEFAULT_INDEX_DIR / "metadata.json").read_text(encoding="utf-8"))
            chunks = metadata["chunks"]
            _corpus_stats = {
                "documents": len({chunk["metadata"]["document_id"] for chunk in chunks}),
                "passages": len(chunks),
            }
        except (OSError, ValueError, KeyError):
            return {"documents": None, "passages": None}
    return _corpus_stats


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, body, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def json_reply(self, status, payload):
        self.reply(status, json.dumps(payload, ensure_ascii=False).encode(), "application/json")

    def do_GET(self):
        if self.path == "/api/corpus":
            self.json_reply(200, corpus_stats())
            return
        asset = ROUTES.get(self.path)
        if asset is None:
            self.send_error(404)
            return
        filename, content_type = asset
        self.reply(200, (ASSETS / filename).read_bytes(), content_type)

    def read_json(self):
        """Corps JSON de la requête, ou None après avoir répondu par une erreur."""
        if self.headers.get_content_type() != "application/json":
            self.json_reply(415, {"error": "Format JSON requis."})
            return None
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 32768:
                raise ValueError
            payload = json.loads(self.rfile.read(length))
        except (ValueError, UnicodeError):
            self.json_reply(400, {"error": "Requête invalide."})
            return None
        if not isinstance(payload, dict):
            self.json_reply(400, {"error": "Requête invalide."})
            return None
        return payload

    def require_api_key(self):
        if os.getenv("GROQ_API_KEY"):
            return True
        self.json_reply(503, {"error": "Ajoutez GROQ_API_KEY dans le fichier .env puis relancez le service."})
        return False

    def retriever(self):
        # Un seul index et un seul modèle d'embeddings en mémoire pour tout le service.
        if self.server.retriever is None:
            self.server.retriever = Retriever()
        return self.server.retriever

    def do_POST(self):
        if self.path == "/api/question":
            self.answer_question()
        elif self.path == "/api/summary":
            self.summarize_document()
        else:
            self.send_error(404)

    def summarize_document(self):
        payload = self.read_json()
        if payload is None:
            return
        document_id = payload.get("document_id")
        if not isinstance(document_id, str) or not _DOCUMENT_ID.fullmatch(document_id):
            self.json_reply(400, {"error": "Identifiant de document invalide."})
            return
        if not self.require_api_key():
            return
        try:
            with self.server.pipeline_lock:
                if self.server.summarizer is None:
                    self.server.summarizer = SourceSummarizer(retriever=self.retriever())
                result = self.server.summarizer.summarize(document_id)
        except KeyError:
            self.json_reply(404, {"error": "Ce document n'est pas dans le corpus."})
            return
        except Exception as exc:
            self.log_error("Résumé interrompu (%s)", type(exc).__name__)
            self.json_reply(502, {"error": "Le résumé est indisponible. Réessayez dans un instant."})
            return
        self.json_reply(200, asdict(result))

    def answer_question(self):
        payload = self.read_json()
        if payload is None:
            return
        try:
            question = payload.get("question")
            if not isinstance(question, str) or not 0 < len(question.strip()) <= 2000:
                raise ValueError
        except (ValueError, UnicodeError):
            self.json_reply(400, {"error": "Saisissez une question de 1 à 2 000 caractères."})
            return
        if not self.require_api_key():
            return
        try:
            with self.server.pipeline_lock:
                if self.server.generator is None:
                    self.server.generator = AnswerGenerator(retriever=self.retriever())
                result = self.server.generator.answer(question.strip())
        except Exception as exc:
            self.log_error("Génération interrompue (%s)", type(exc).__name__)
            self.json_reply(502, {"error": "La réponse est indisponible. Réessayez dans un instant."})
            return
        self.json_reply(200, {"answer": result.answer, "citations": [asdict(c) for c in result.citations],
                              "out_of_scope": result.out_of_scope})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    with ThreadingHTTPServer((args.host, args.port), Handler) as server:
        server.generator = None
        server.summarizer = None
        server.retriever = None
        server.pipeline_lock = Lock()
        server.serve_forever()
