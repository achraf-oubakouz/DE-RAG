"""Détection des questions hors corpus, avant tout appel au LLM.

La recherche renvoie toujours les passages « les plus proches », même pour une
question sans rapport avec le corpus, et les scores cosinus d'E5 restent serrés
(une recette de couscous obtient 0,83 contre 0,87 pour une vraie question
PostgreSQL) : un seuil unique sépare mal les deux cas. Ce module combine
plusieurs signaux de la recherche et du vocabulaire du corpus, et compare trois
approches par validation croisée : le meilleur seuil sur le score, une règle
écrite à la main et des modèles d'apprentissage supervisé (scikit-learn). Le
modèle retenu est entraîné sur tout le jeu puis enregistré à côté de l'index :
une question jugée hors corpus reçoit une réponse immédiate, sans requête Groq.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Sequence

import numpy as np

from de_rag_assistant.indexing import DEFAULT_INDEX_DIR

SCOPE_QUESTIONS_PATH = Path("data/eval/scope_questions.jsonl")
EVAL_QUESTIONS_PATH = Path("data/eval/questions.jsonl")
SCOPE_MODEL_FILENAME = "scope_model.joblib"
SCOPE_RESULTS_PATH = Path("data/eval/results/scope.json")
SCOPE_TOP_K = 5
FEATURE_NAMES = (
    "top1",            # meilleur score cosinus
    "gap12",           # avance du 1er passage sur le 2e
    "spread",          # écart entre le 1er et le 5e
    "mean_score",      # score moyen des 5 passages
    "top_doc_share",   # part des 5 passages issus du document du 1er
    "distinct_docs",   # nombre de documents différents parmi les 5 (normalisé)
    "unknown_share",   # part des mots de la question absents du corpus
    "unknown_count",   # nombre de mots absents du corpus (plafonné à 3)
    "unknown_names",   # noms propres ou techniques absents du corpus (Jenkins, MongoDB…), plafonné à 2
    "overlap_top1",    # part des mots de la question présents dans le 1er passage
    "overlap_top5",    # part des mots de la question présents dans l'un des 5
    "same_language",   # la question et le 1er passage sont-ils dans la même langue ?
)
_TOKEN = re.compile(r"[a-z0-9][a-z0-9_.+-]*[a-z0-9]|[a-z0-9]")
# Mots-outils et mots interrogatifs : ils ne disent rien du sujet.
_STOPWORDS = set("""
a an and are as at be by can could do does did for from has have how i if in into is it its
me my of on or should so than that the their them then there these this to was what when where
which who why will with would you your about between does give get make use using vs
au aux avec ce ces cet cette comme comment dans de des du elle en est et être faire faut il ils
je la le les leur lui mais me mon ne ni nos notre on ou où par pas peut pour quand que quel quelle
quelles quels qui quoi sa se ses son sont sur ta te tes ton tu un une vos votre vous y à ça
donne donner moi entre est-ce qu'est-ce quelle différence utiliser
combien pourquoi explique expliquer decris liste write explain describe tell list show
""".split())


def _normalize(text: str) -> str:
    """Minuscules, sans accents, apostrophes typographiques unifiées."""
    text = unicodedata.normalize("NFKD", text.lower().replace("’", "'"))
    return "".join(character for character in text if not unicodedata.combining(character))


def tokens(text: str) -> list[str]:
    """Mots normalisés d'un texte (les noms comme spark.sql ou left-join restent entiers)."""
    return _TOKEN.findall(_normalize(text))


def question_terms(question: str) -> list[str]:
    """Mots porteurs de sens d'une question : sans mots-outils, trois lettres au moins."""
    terms = []
    for token in tokens(question.replace("'", " ")):
        if len(token) >= 3 and token not in _STOPWORDS and not token.isdigit():
            terms.append(token)
    return list(dict.fromkeys(terms))


_NAME = re.compile(r"(?<![\w'’])(?:[A-Z][A-Za-z0-9]*(?:[.+-][A-Za-z0-9]+)*|[a-z]+[A-Z][A-Za-z0-9]*)")


def question_names(question: str) -> list[str]:
    """Noms propres ou techniques d'une question (majuscule ou casse mixte), normalisés.

    Un mot ordinaire absent du corpus est souvent une simple traduction (« jointure »
    pour une question française sur un document anglais) ; un nom d'outil absent
    (Jenkins, MongoDB) signale bien plus sûrement une question hors corpus.
    """
    names = []
    for match in _NAME.findall(question):
        name = _normalize(match)
        if len(name) >= 3 and name not in _STOPWORDS:
            names.append(name)
    return list(dict.fromkeys(names))


def corpus_vocabulary(texts: Iterable[str]) -> set[str]:
    """Vocabulaire du corpus, mots composés et leurs morceaux compris (spark.sql -> spark, sql)."""
    vocabulary: set[str] = set()
    for text in texts:
        for token in tokens(text):
            vocabulary.add(token)
            vocabulary.update(part for part in re.split(r"[._+-]", token) if part)
    return vocabulary


def _known(term: str, vocabulary: set[str]) -> bool:
    if term in vocabulary:
        return True
    # Pluriels et formes proches : « transactions » -> « transaction », « joins » -> « join ».
    return any(term[: -len(end)] in vocabulary for end in ("s", "es", "x") if term.endswith(end) and len(term) > 4)


def guess_language(text: str) -> str:
    from de_rag_assistant.ingestion import _guess_language

    return _guess_language(text)


def extract_features(question: str, results: Sequence[Any], vocabulary: set[str]) -> dict[str, float]:
    """Signaux qui distinguent une question couverte par le corpus d'une question hors corpus."""
    if not results:
        return {name: 0.0 for name in FEATURE_NAMES} | {"unknown_share": 1.0, "unknown_count": 3.0,
                                                        "unknown_names": 2.0}
    scores = sorted((float(result.score) for result in results), reverse=True)
    while len(scores) < SCOPE_TOP_K:
        scores.append(scores[-1])
    best = max(results, key=lambda result: result.score)
    documents = [result.metadata.get("document_id") for result in results]
    best_document = best.metadata.get("document_id")
    terms = question_terms(question)
    unknown = [term for term in terms if not _known(term, vocabulary)]
    unknown_names = [name for name in question_names(question) if not _known(name, vocabulary)]
    best_words = corpus_vocabulary([best.text])
    all_words = corpus_vocabulary(result.text for result in results)

    def overlap(words: set[str]) -> float:
        return sum(_known(term, words) for term in terms) / len(terms) if terms else 0.0

    return {
        "top1": scores[0],
        "gap12": scores[0] - scores[1],
        "spread": scores[0] - scores[SCOPE_TOP_K - 1],
        "mean_score": mean(scores[:SCOPE_TOP_K]),
        "top_doc_share": documents.count(best_document) / len(documents),
        "distinct_docs": len(set(documents)) / len(documents),
        "unknown_share": len(unknown) / len(terms) if terms else 0.0,
        "unknown_count": float(min(len(unknown), 3)),
        "unknown_names": float(min(len(unknown_names), 2)),
        "overlap_top1": overlap(best_words),
        "overlap_top5": overlap(all_words),
        "same_language": float(guess_language(question) == best.metadata.get("language")),
    }


def feature_vector(features: dict[str, float]) -> list[float]:
    return [features[name] for name in FEATURE_NAMES]


# --- Jeu de données ----------------------------------------------------------------


def load_scope_dataset(
    scope_path: Path = SCOPE_QUESTIONS_PATH,
    eval_path: Path = EVAL_QUESTIONS_PATH,
) -> list[dict[str, Any]]:
    """Questions étiquetées : les 41 questions d'évaluation (couvertes) + le jeu dédié."""
    rows = []
    for line in Path(eval_path).read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            item = json.loads(line)
            rows.append({"id": item["id"], "question": item["question"], "language": item["language"],
                         "in_corpus": True, "category": "in_corpus"})
    for line in Path(scope_path).read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    identifiers = [row["id"] for row in rows]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Identifiants de questions en double dans le jeu hors corpus")
    return rows


def build_features(rows: Sequence[dict], retriever: Any) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Matrice de signaux X et cible y (1 = hors corpus) pour chaque question."""
    vocabulary = corpus_vocabulary(chunk["text"] for chunk in retriever.chunks)
    table, target, details = [], [], []
    for row in rows:
        results = retriever.search(row["question"], top_k=SCOPE_TOP_K)
        features = extract_features(row["question"], results, vocabulary)
        table.append(feature_vector(features))
        target.append(0 if row["in_corpus"] else 1)
        details.append({"id": row["id"], "category": row["category"], **features})
    return np.array(table, dtype=float), np.array(target), details


# --- Modèles comparés -------------------------------------------------------------


class ThresholdBaseline:
    """Référence 1 : hors corpus si le meilleur score est sous un seuil appris."""

    def fit(self, features: np.ndarray, target: np.ndarray) -> "ThresholdBaseline":
        top1 = features[:, FEATURE_NAMES.index("top1")]
        candidates = np.unique(top1)
        self.threshold_ = max(candidates, key=lambda t: _balanced_accuracy(target, (top1 < t).astype(int)))
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        out = (features[:, FEATURE_NAMES.index("top1")] < self.threshold_).astype(float)
        return np.column_stack([1 - out, out])


class HandRule:
    """Référence 2 : règle écrite à la main (nom d'outil inconnu du corpus, ou score faible)."""

    def fit(self, features: np.ndarray, target: np.ndarray) -> "HandRule":
        self.threshold_ = ThresholdBaseline().fit(features, target).threshold_
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        unknown = features[:, FEATURE_NAMES.index("unknown_names")] >= 1
        low = features[:, FEATURE_NAMES.index("top1")] < self.threshold_
        out = (unknown | low).astype(float)
        return np.column_stack([1 - out, out])


def candidate_models() -> dict[str, Any]:
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    return {
        "Seuil sur le score (référence)": ThresholdBaseline(),
        "Règle manuelle (référence)": HandRule(),
        "Régression logistique": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0)),
        "SVM (noyau RBF)": make_pipeline(StandardScaler(), SVC(probability=True, C=1.0, random_state=0)),
        "Forêt aléatoire": RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=0),
        "Gradient boosting": GradientBoostingClassifier(random_state=0),
    }


def _balanced_accuracy(target: np.ndarray, predicted: np.ndarray) -> float:
    recalls = [np.mean(predicted[target == label] == label) for label in (0, 1) if np.any(target == label)]
    return float(np.mean(recalls))


def cross_validate(features: np.ndarray, target: np.ndarray, categories: Sequence[str],
                   folds: int = 5, repeats: int = 10) -> dict[str, dict[str, Any]]:
    """Validation croisée stratifiée répétée : chaque question est prédite sans avoir été vue."""
    from sklearn.base import clone
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import RepeatedStratifiedKFold

    splitter = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=42)
    categories = np.array(categories)
    report = {}
    for name, model in candidate_models().items():
        probabilities = np.zeros((repeats, len(target)))
        for split, (train, test) in enumerate(splitter.split(features, target)):
            fitted = clone(model) if hasattr(model, "get_params") else type(model)()
            fitted.fit(features[train], target[train])
            probabilities[split // folds, test] = fitted.predict_proba(features[test])[:, 1]
        runs = []
        for run in probabilities:
            predicted = (run >= 0.5).astype(int)
            true_out = np.sum((predicted == 1) & (target == 1))
            runs.append({
                "accuracy": float(np.mean(predicted == target)),
                "balanced_accuracy": _balanced_accuracy(target, predicted),
                "precision_out": float(true_out / max(1, np.sum(predicted == 1))),
                "recall_out": float(true_out / max(1, np.sum(target == 1))),
                "false_refusal_rate": float(np.mean(predicted[target == 0] == 1)),
                "roc_auc": float(roc_auc_score(target, run)) if len(set(run)) > 1 else 0.5,
                "per_category": {
                    category: float(np.mean(predicted[categories == category] == target[categories == category]))
                    for category in sorted(set(categories))
                },
            })
        summary = {metric: float(np.mean([run[metric] for run in runs])) for metric in runs[0] if metric != "per_category"}
        summary["f1_out"] = (2 * summary["precision_out"] * summary["recall_out"]
                             / max(1e-9, summary["precision_out"] + summary["recall_out"]))
        summary["per_category"] = {
            category: float(np.mean([run["per_category"][category] for run in runs]))
            for category in runs[0]["per_category"]
        }
        summary["mean_probability"] = probabilities.mean(axis=0).tolist()
        report[name] = summary
    return report


# --- Modèle de production ------------------------------------------------------------


@dataclass
class ScopeDecision:
    out_of_scope: bool
    probability: float
    features: dict[str, float]


class ScopeDetector:
    """Modèle entraîné, chargé à côté de l'index ; décide avant l'appel au LLM."""

    def __init__(self, model: Any, vocabulary: set[str], threshold: float = 0.5) -> None:
        self.model = model
        self.vocabulary = vocabulary
        self.threshold = threshold

    def decide(self, question: str, results: Sequence[Any]) -> ScopeDecision:
        features = extract_features(question, results, self.vocabulary)
        probability = float(self.model.predict_proba(np.array([feature_vector(features)]))[0, 1])
        return ScopeDecision(probability >= self.threshold, probability, features)

    @classmethod
    def load(cls, chunks: Iterable[dict], index_dir: Path = DEFAULT_INDEX_DIR) -> "ScopeDetector | None":
        """Détecteur enregistré, ou ``None`` s'il n'a pas été entraîné (le RAG marche sans)."""
        path = Path(index_dir) / SCOPE_MODEL_FILENAME
        if not path.is_file():
            return None
        import joblib

        saved = joblib.load(path)
        if tuple(saved["features"]) != FEATURE_NAMES:
            return None
        return cls(saved["model"], corpus_vocabulary(chunk["text"] for chunk in chunks), saved["threshold"])


# Modèle retenu après la comparaison, et seuil de décision : 0,6 plutôt que 0,5, car refuser
# à tort une vraie question coûte plus cher qu'une requête Groq dépensée pour rien.
PRODUCTION_MODEL = "Régression logistique"
PRODUCTION_THRESHOLD = 0.6


def train_and_save(features: np.ndarray, target: np.ndarray, model_name: str = PRODUCTION_MODEL,
                   index_dir: Path = DEFAULT_INDEX_DIR, threshold: float = PRODUCTION_THRESHOLD) -> Path:
    import joblib
    from sklearn.base import clone

    model = clone(candidate_models()[model_name]).fit(features, target)
    path = Path(index_dir) / SCOPE_MODEL_FILENAME
    joblib.dump({"model": model, "model_name": model_name, "features": list(FEATURE_NAMES),
                 "threshold": threshold, "examples": int(len(target))}, path)
    return path


def operating_point(probabilities: Sequence[float], target: np.ndarray, categories: Sequence[str],
                    threshold: float = PRODUCTION_THRESHOLD) -> dict[str, Any]:
    """Comportement attendu au seuil de production (probabilités issues de la validation croisée)."""
    predicted = np.asarray(probabilities) >= threshold
    categories = np.asarray(categories)
    return {
        "threshold": threshold,
        "false_refusal_rate": float(np.mean(predicted[target == 0])),
        "blocked_share": {category: float(np.mean(predicted[categories == category]))
                          for category in sorted(set(categories)) if category != "in_corpus"},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Détecteur de questions hors corpus.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("evaluate", help="Compare seuil, règle et modèles par validation croisée")
    commands.add_parser("train", help="Entraîne le modèle retenu et l'enregistre à côté de l'index")
    arguments = parser.parse_args()

    from de_rag_assistant.retrieval import Retriever

    retriever = Retriever()
    rows = load_scope_dataset()
    features, target, details = build_features(rows, retriever)
    if arguments.command == "train":
        path = train_and_save(features, target, PRODUCTION_MODEL)
        print(f"{PRODUCTION_MODEL} entraînée sur {len(target)} questions : {path}")
        return

    categories = [row["category"] for row in rows]
    report = cross_validate(features, target, categories)
    production = operating_point(report[PRODUCTION_MODEL]["mean_probability"], target, categories)
    for name, metrics in report.items():
        print(f"{name:32s} exactitude équilibrée {metrics['balanced_accuracy']:.1%}  "
              f"F1 hors corpus {metrics['f1_out']:.1%}  refus à tort {metrics['false_refusal_rate']:.1%}  "
              f"AUC {metrics['roc_auc']:.3f}")
    SCOPE_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SCOPE_RESULTS_PATH.write_text(json.dumps({
        "questions": len(target), "in_corpus": int(np.sum(target == 0)), "out_of_corpus": int(np.sum(target == 1)),
        "features": list(FEATURE_NAMES), "production_model": PRODUCTION_MODEL,
        "production_operating_point": production, "models": report, "details": details,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Résultats : {SCOPE_RESULTS_PATH}")


if __name__ == "__main__":
    main()
