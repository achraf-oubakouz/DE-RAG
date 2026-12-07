"""Démonstration reproductible du conteneur depuis un clone vierge."""

import os

from de_rag_assistant.generation import AnswerGenerator
from de_rag_assistant.retrieval import Retriever


def main() -> None:
    retriever = Retriever()
    question = "Comment annuler une transaction PostgreSQL avant sa validation ?"
    print(question, flush=True)
    passages = retriever.search(question)
    source = next((p for p in passages if p.metadata["document_id"] == "POSTGRES-03"
                   and "ROLLBACK" in p.text), None)
    if source is None:
        raise RuntimeError("Le passage attendu sur ROLLBACK est absent.")
    print(source.text, source.metadata["source_url"], sep="\n")
    generator = AnswerGenerator(retriever=retriever) if os.getenv("GEMINI_API_KEY") else None
    if generator:
        answer = generator.answer(question)
        print(answer.answer)
        if not answer.citations:
            raise RuntimeError("La réponse obtenue ne cite aucune source.")
        for citation in answer.citations:
            print(citation.source_id, citation.source_url)
    else:
        print("Mode recherche locale : clé Gemini absente.")

    print("Cas dégradé : question hors corpus avec seuil de démonstration de 0,99.")
    degraded_question = "Quelle météo est prévue demain à Casablanca ?"
    if generator:
        answer = generator.answer(degraded_question, min_score=0.99)
        if answer.retrieved_sources or answer.citations:
            raise RuntimeError("Une source inattendue accompagne la réponse.")
        print(answer.answer)
    elif retriever.search(degraded_question, min_score=0.99):
        raise RuntimeError("Un passage inattendu dépasse le seuil.")
    else:
        print("Aucun passage suffisamment pertinent.")


if __name__ == "__main__":
    main()
