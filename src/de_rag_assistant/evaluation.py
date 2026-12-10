"""Évaluation du découpage, des embeddings et de la pertinence des citations.

Deux évaluations indépendantes :

* ``retrieval`` compare plusieurs configurations (taille des segments, modèle
  d'embeddings) sur un jeu de questions annotées. Tout est calculé localement :
  aucune requête n'est envoyée au LLM.
* ``citations`` génère des réponses avec le pipeline réel (une requête Groq par
  question, mise en cache) puis note chaque citation avec un cross-encoder
  multilingue local : le passage cité soutient-il la phrase qui le cite ?
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean, median
from typing import Any, Sequence

QUESTIONS_PATH = Path("data/eval/questions.jsonl")
RESULTS_DIR = Path("data/eval/results")
ANSWERS_CACHE_PATH = Path("data/eval/answers_cache.json")
ANSWER_RATINGS_PATH = Path("data/eval/answer_ratings.json")
CROSS_ENCODER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
MINILM = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
E5_SMALL = "intfloat/multilingual-e5-small"
E5_BASE = "intfloat/multilingual-e5-base"


@dataclass(frozen=True)
class RetrievalConfig:
    """Une configuration de découpage et d'embeddings à comparer."""

    name: str
    model_name: str
    chunk_size: int
    chunk_overlap: int
    unit: str  # "chars" (ancien découpage) ou "tokens" (jetons du modèle)


RETRIEVAL_CONFIGS = (
    RetrievalConfig("Référence : MiniLM, 1 200 caractères", MINILM, 1200, 150, "chars"),
    RetrievalConfig("MiniLM, 120 jetons", MINILM, 120, 20, "tokens"),
    RetrievalConfig("E5-small, 120 jetons", E5_SMALL, 120, 20, "tokens"),
    RetrievalConfig("E5-small, 250 jetons", E5_SMALL, 250, 40, "tokens"),
    RetrievalConfig("E5-small, 480 jetons", E5_SMALL, 480, 70, "tokens"),
    RetrievalConfig("E5-base, 250 jetons", E5_BASE, 250, 40, "tokens"),
)


def load_questions(path: Path = QUESTIONS_PATH) -> list[dict[str, Any]]:
    """Charge le jeu de questions annotées (une question JSON par ligne)."""
    questions = []
    with Path(path).open(encoding="utf-8") as questions_file:
        for line_number, line in enumerate(questions_file, start=1):
            if not line.strip():
                continue
            question = json.loads(line)
            if not question.get("question") or not question.get("expected_documents"):
                raise ValueError(f"Question incomplète à la ligne {line_number} de {path}")
            questions.append(question)
    return questions


def first_relevant_rank(retrieved_documents: Sequence[str], expected: Sequence[str]) -> int | None:
    """Rang (1 = premier) du premier passage issu d'un document attendu."""
    for rank, document_id in enumerate(retrieved_documents, start=1):
        if document_id in expected:
            return rank
    return None


def is_cross_lingual(question: dict[str, Any], document_languages: dict[str, str | None]) -> bool:
    """La question est-elle posée dans une autre langue que tous ses documents attendus ?"""
    return all(
        document_languages.get(document_id) != question["language"]
        for document_id in question["expected_documents"]
    )


def retrieval_metrics(ranks: Sequence[int | None]) -> dict[str, float]:
    """Hit@k et MRR@10 au niveau document."""
    count = len(ranks)
    if not count:
        raise ValueError("Aucune question à évaluer")
    return {
        "hit@1": sum(rank == 1 for rank in ranks) / count,
        "hit@3": sum(rank is not None and rank <= 3 for rank in ranks) / count,
        "hit@5": sum(rank is not None and rank <= 5 for rank in ranks) / count,
        "mrr@10": sum(1 / rank for rank in ranks if rank is not None and rank <= 10) / count,
    }


def evaluate_retrieval(
    configs: Sequence[RetrievalConfig] = RETRIEVAL_CONFIGS,
    questions_path: Path = QUESTIONS_PATH,
) -> list[dict[str, Any]]:
    """Construit un index en mémoire par configuration et mesure la recherche."""
    from sentence_transformers import SentenceTransformer

    from de_rag_assistant.chunking import chunk_documents, embedding_tokenizer
    from de_rag_assistant.indexing import (
        LoadedIndex,
        create_faiss_index,
        encode_passages,
        model_prefixes,
    )
    from de_rag_assistant.ingestion import ingest_corpus
    from de_rag_assistant.retrieval import search_index

    import gc

    questions = load_questions(questions_path)
    documents = ingest_corpus()
    document_languages = {
        document.metadata["document_id"]: document.metadata.get("language") for document in documents
    }
    model_name, model = None, None
    report = []

    # Un seul modèle en mémoire à la fois : la machine de démonstration a peu de RAM.
    for config in sorted(configs, key=lambda item: item.model_name):
        started = time.perf_counter()
        if config.model_name != model_name:
            model = None
            gc.collect()
            model_name = config.model_name
            model = SentenceTransformer(model_name, device="cpu")
        tokenizer = embedding_tokenizer(config.model_name) if config.unit == "tokens" else None
        chunks = chunk_documents(documents, config.chunk_size, config.chunk_overlap, tokenizer)
        records = [asdict(chunk) for chunk in chunks]
        texts = [chunk.text for chunk in chunks]

        query_prefix, passage_prefix = model_prefixes(config.model_name)
        token_counts = [
            len(model.tokenizer(passage_prefix + text)["input_ids"]) for text in texts
        ]
        limit = model.max_seq_length
        embedded_share = mean(min(1.0, limit / count) for count in token_counts)
        embeddings = encode_passages(
            model, config.model_name, texts, batch_size=16, allow_truncation=config.unit == "chars"
        )
        loaded = LoadedIndex(
            index=create_faiss_index(embeddings),
            chunks=records,
            model_name=config.model_name,
            query_prefix=query_prefix,
        )
        query_vectors = model.encode(
            [query_prefix + question["question"] for question in questions],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        per_question = []
        for question, vector in zip(questions, query_vectors):
            results = search_index(loaded, vector, top_k=10, query_text=question["question"])
            retrieved = [result.metadata["document_id"] for result in results]
            rank = first_relevant_rank(retrieved, question["expected_documents"])
            per_question.append({
                "id": question["id"],
                "rank": rank,
                "cross_lingual": is_cross_lingual(question, document_languages),
                "top_documents": retrieved[:5],
            })

        ranks = [item["rank"] for item in per_question]
        cross = [item["rank"] for item in per_question if item["cross_lingual"]]
        same = [item["rank"] for item in per_question if not item["cross_lingual"]]
        report.append({
            "config": asdict(config),
            "chunk_count": len(chunks),
            "median_tokens": median(token_counts),
            "max_tokens": max(token_counts),
            "model_limit": limit,
            "chunks_over_limit": sum(count > limit for count in token_counts),
            "embedded_share": embedded_share,
            "metrics": retrieval_metrics(ranks),
            "metrics_same_language": retrieval_metrics(same) if same else None,
            "metrics_cross_language": retrieval_metrics(cross) if cross else None,
            "seconds": round(time.perf_counter() - started, 1),
            "questions": per_question,
        })
        metrics = report[-1]["metrics"]
        print(
            f"{config.name}: {len(chunks)} segments, hit@1 {metrics['hit@1']:.0%}, "
            f"hit@5 {metrics['hit@5']:.0%}, MRR {metrics['mrr@10']:.3f}",
            flush=True,
        )
    return report


# --- Pertinence des citations -------------------------------------------------

_CITATION_GROUP = re.compile(r"\[(S\d+(?:\s*,\s*S\d+)*)\]")
_SENTENCE_END = re.compile(r"(?<=[.!?:;])\s+|\n+")


def cited_sentences(answer: str) -> list[tuple[str, list[str]]]:
    """Associe chaque phrase de la réponse aux étiquettes [S1], [S2]... qu'elle cite."""
    pairs = []
    previous_claim = ""
    for sentence in _SENTENCE_END.split(answer):
        labels = [
            label
            for group in _CITATION_GROUP.findall(sentence)
            for label in re.findall(r"S\d+", group)
        ]
        claim = _CITATION_GROUP.sub("", sentence).strip(" -*•\t`")
        if labels and len(claim) < 15:
            # Citation seule sur sa ligne (après un bloc de code) : elle porte sur ce qui précède.
            claim = previous_claim
        if labels and len(claim) >= 15:
            pairs.append((claim, list(dict.fromkeys(labels))))
        if len(claim) >= 15:
            previous_claim = claim
    return pairs


def spread(items: Sequence[Any], count: int) -> list[Any]:
    """``count`` éléments répartis régulièrement (couvre tous les documents du jeu)."""
    if count >= len(items):
        return list(items)
    step = len(items) / count
    return [items[int(position * step)] for position in range(count)]


def _sigmoid(value: float) -> float:
    return 1 / (1 + math.exp(-value))


def _cache_key(question: str, model_name: str, index_fingerprint: str) -> str:
    from de_rag_assistant.generation import _SYSTEM_INSTRUCTION

    raw = json.dumps([question, model_name, index_fingerprint, _SYSTEM_INSTRUCTION], ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _index_fingerprint(index_dir: Path = Path("data/index")) -> str:
    metadata = (Path(index_dir) / "metadata.json").read_bytes()
    return hashlib.sha256(metadata).hexdigest()[:16]


def reviewed_rating(entry: dict, ratings: dict) -> str | None:
    """Ne reprendre une note que pour la réponse et les sources effectivement relues."""
    review = ratings.get(entry["id"])
    if review is None:
        return None
    serialized = json.dumps(entry, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if hashlib.sha256(serialized.encode()).hexdigest() != review["entry_sha256"]:
        return None
    return review["rating"]


def correctness_metrics(rows: Sequence[dict]) -> dict:
    reviewed = [row["answer_rating"] for row in rows if row["answer_rating"] is not None]
    correct = reviewed.count("fully_correct")
    return {
        "answers_reviewed": len(reviewed),
        "fully_correct_answers": correct,
        "fully_correct_answer_rate": correct / len(reviewed) if reviewed else None,
    }


def evaluate_citations(
    max_questions: int = 12,
    questions_path: Path = QUESTIONS_PATH,
    cache_path: Path = ANSWERS_CACHE_PATH,
    delay_seconds: float = 25.0,
    ratings_path: Path = ANSWER_RATINGS_PATH,
) -> dict[str, Any]:
    """Génère (ou relit en cache) les réponses puis note chaque citation localement.

    Une réponse n'est demandée au LLM que si elle n'est pas déjà en cache pour la
    même question, le même modèle et le même index : relancer l'évaluation est gratuit.
    """
    from sentence_transformers import CrossEncoder

    from de_rag_assistant.generation import (
        AnswerGenerator,
        normalize_citations,
        resolved_model_name,
    )
    from de_rag_assistant.retrieval import Retriever

    questions = spread(load_questions(questions_path), max_questions)
    cache_path = Path(cache_path)
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.is_file() else {}
    ratings = json.loads(ratings_path.read_text(encoding="utf-8"))["ratings"] if ratings_path.is_file() else {}
    model_name = resolved_model_name()
    fingerprint = _index_fingerprint()
    retriever = Retriever()
    generator = None
    requests_sent = 0

    for question in questions:
        key = _cache_key(question["question"], model_name, fingerprint)
        if key in cache:
            continue
        if generator is None:
            generator = AnswerGenerator(retriever=retriever)
        elif delay_seconds:
            time.sleep(delay_seconds)  # reste sous la limite de jetons par minute
        result = generator.answer(question["question"])
        requests_sent += 1
        cache[key] = {
            "id": question["id"],
            "question": question["question"],
            "model": model_name,
            "answer": result.answer,
            "abstained": not result.citations,
            "sources": [
                {"label": f"S{position}", "chunk_id": source.chunk_id, "text": source.text,
                 "document_id": source.metadata.get("document_id")}
                for position, source in enumerate(result.retrieved_sources, start=1)
            ],
        }
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{question['id']} : réponse générée", flush=True)

    scorer = CrossEncoder(CROSS_ENCODER_MODEL, device="cpu")
    per_question, citation_scores = [], []
    for question in questions:
        entry = cache[_cache_key(question["question"], model_name, fingerprint)]
        sources = {source["label"]: source for source in entry["sources"]}
        pairs = cited_sentences(normalize_citations(entry["answer"]))
        details = []
        for claim, labels in pairs:
            candidates = list(sources.values())
            raw = scorer.predict([(claim, source["text"]) for source in candidates])
            score_by_label = {
                source["label"]: _sigmoid(float(value)) for source, value in zip(candidates, raw)
            }
            best_label = max(score_by_label, key=score_by_label.get)
            for label in labels:
                if label not in sources:
                    continue
                item = {
                    "claim": claim,
                    "label": label,
                    "document_id": sources[label]["document_id"],
                    "support": score_by_label[label],
                    "is_best_passage": label == best_label,
                    "expected_document": sources[label]["document_id"]
                    in question["expected_documents"],
                }
                details.append(item)
                citation_scores.append(item)
        per_question.append({
            "id": question["id"],
            "question": question["question"],
            "cited_sentences": len(pairs),
            "citations": details,
            "abstained": entry.get("abstained", not entry["sources"]),
            "answer_rating": reviewed_rating(entry, ratings),
        })

    answered = [item for item in per_question if not item["abstained"]]
    summary = {
        **correctness_metrics(per_question),
        "model": model_name,
        "questions": len(per_question),
        "llm_requests_sent": requests_sent,
        "answers_with_citations": (sum(bool(item["citations"]) for item in answered) / len(answered)
                                  if answered else None),
        "citations": len(citation_scores),
        "mean_support": mean(item["support"] for item in citation_scores) if citation_scores else 0.0,
        "supported_share": (
            sum(item["support"] >= 0.5 for item in citation_scores) / len(citation_scores)
            if citation_scores else 0.0
        ),
        "best_passage_share": (
            sum(item["is_best_passage"] for item in citation_scores) / len(citation_scores)
            if citation_scores else 0.0
        ),
        "expected_document_share": (
            sum(item["expected_document"] for item in citation_scores) / len(citation_scores)
            if citation_scores else 0.0
        ),
    }
    return {"summary": summary, "questions": per_question}


def _write(report: Any, name: str) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Évalue la recherche et les citations du RAG.")
    commands = parser.add_subparsers(dest="command", required=True)
    retrieval = commands.add_parser(
        "retrieval", help="Compare découpages et embeddings (local, sans LLM)"
    )
    retrieval.add_argument("--only", type=int, nargs="*",
                           help="Numéros des configurations à évaluer (défaut : toutes)")
    citations = commands.add_parser(
        "citations", help="Note la pertinence des citations (une requête LLM par question non cachée)"
    )
    citations.add_argument("--max-questions", type=int, default=12)
    citations.add_argument("--delay", type=float, default=25.0,
                           help="Pause entre deux requêtes LLM, en secondes (défaut : 25)")
    arguments = parser.parse_args()

    if arguments.command == "retrieval":
        selected = RETRIEVAL_CONFIGS
        if arguments.only:
            selected = tuple(RETRIEVAL_CONFIGS[number] for number in arguments.only)
        report = evaluate_retrieval(selected)
        name = "retrieval" if not arguments.only else "retrieval-" + "-".join(map(str, arguments.only))
        print(f"Résultats : {_write(report, name)}")
    else:
        report = evaluate_citations(arguments.max_questions, delay_seconds=arguments.delay)
        print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
        print(f"Résultats : {_write(report, 'citations')}")


if __name__ == "__main__":
    main()
