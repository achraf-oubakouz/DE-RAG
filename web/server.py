"""Interface HTTP locale du pipeline de génération."""

import argparse
import json
import os
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

from de_rag_assistant.generation import AnswerGenerator


ASSETS = Path(__file__).parent
ROUTES = {
    "/": ("index.html", "text/html"),
    "/style.css": ("style.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
}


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
        asset = ROUTES.get(self.path)
        if asset is None:
            self.send_error(404)
            return
        filename, content_type = asset
        self.reply(200, (ASSETS / filename).read_bytes(), content_type)

    def do_POST(self):
        if self.path != "/api/question":
            self.send_error(404)
            return
        if self.headers.get_content_type() != "application/json":
            self.json_reply(415, {"error": "Format JSON requis."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 32768:
                raise ValueError
            payload = json.loads(self.rfile.read(length))
            question = payload.get("question") if isinstance(payload, dict) else None
            if not isinstance(question, str) or not 0 < len(question.strip()) <= 2000:
                raise ValueError
        except (ValueError, UnicodeError):
            self.json_reply(400, {"error": "Saisissez une question de 1 à 2 000 caractères."})
            return
        if not os.getenv("GEMINI_API_KEY"):
            self.json_reply(503, {"error": "Ajoutez GEMINI_API_KEY dans le fichier .env puis relancez le service."})
            return
        try:
            with self.server.pipeline_lock:
                if self.server.generator is None:
                    self.server.generator = AnswerGenerator()
                result = self.server.generator.answer(question.strip())
        except Exception as exc:
            self.log_error("Génération interrompue (%s)", type(exc).__name__)
            self.json_reply(502, {"error": "La réponse est indisponible. Réessayez dans un instant."})
            return
        self.json_reply(200, {"answer": result.answer, "citations": [asdict(c) for c in result.citations]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    with ThreadingHTTPServer((args.host, args.port), Handler) as server:
        server.generator = None
        server.pipeline_lock = Lock()
        server.serve_forever()
