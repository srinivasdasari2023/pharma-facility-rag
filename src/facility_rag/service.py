"""The question-answering flow, from question to checked and logged answer."""

from facility_rag.answering import grounding
from facility_rag.answering.conversation import resolve
from facility_rag.answering.generators import (
    NOT_FOUND,
    ChatGenerator,
    ExtractiveGenerator,
    GenerationError,
    Generator,
)
from facility_rag.config import Principal, Settings
from facility_rag.models import Answer, Citation, RetrievedChunk
from facility_rag.records import answer_from_records, asset_context, find_tags
from facility_rag.retrieval.embeddings import Embedder, MiniLMEmbedder
from facility_rag.retrieval.search import Retriever
from facility_rag.store import Store

NOT_FOUND_TEXT = (
    "I could not find this in the documents you can read. "
    "Check with the document owner before you act."
)


class QuestionService:
    def __init__(
        self,
        store: Store,
        embedder: Embedder,
        llm: Generator | None,
        *,
        top_k: int,
        candidate_k: int,
        min_similarity: float,
    ) -> None:
        self.store = store
        self.retriever = Retriever(store, embedder, candidate_k)
        self._extractive = ExtractiveGenerator()
        self._llm = llm
        self._top_k = top_k
        self._min_similarity = min_similarity

    def ask(self, question: str, principal: Principal, session: str | None = None) -> Answer:
        previous = self.store.previous_question(session, principal.user) if session else None
        resolved = resolve(question, previous)
        answer = answer_from_records(self.store, resolved) or self._from_documents(
            resolved, principal.groups
        )
        if session:
            self.store.add_turn(session, principal.user, resolved)
        self.store.record_answer(principal.user, question, answer)
        return answer

    def _from_documents(self, question: str, groups: frozenset[str]) -> Answer:
        if unknown := self._unknown_tags(question, groups):
            return not_found(question, f"Unknown equipment tag: {', '.join(unknown)}")
        result = self.retriever.search(question, groups, self._top_k)
        if result.best_similarity < self._min_similarity:
            return not_found(question, "No passage is close enough to the question")

        notes = []
        if self._llm is not None:
            try:
                draft = self._llm.generate(question, result.chunks)
            except GenerationError as error:
                notes.append(f"The language model was not available ({error}), so this is a quote")
            else:
                if NOT_FOUND in draft:
                    return not_found(question, "The language model found no answer in the sources")
                rejected = grounding.problems(draft, question, result.chunks)
                if not rejected:
                    return answered(question, draft, "llm", result.chunks, notes)
                notes.append("The draft failed the source check, so this is a quote")
                notes += rejected
        text = self._extractive.generate(question, result.chunks)
        if text == NOT_FOUND:
            return not_found(question, "The passages held no text to quote")
        return answered(question, text, "extractive", result.chunks, notes)

    def _unknown_tags(self, question: str, groups: frozenset[str]) -> list[str]:
        """Return tags in neither the register nor any document that the caller can read."""
        return [
            tag
            for tag in find_tags(question)
            if asset_context(self.store, tag) is None and not self.retriever.mentions(tag, groups)
        ]


def answered(
    question: str,
    text: str,
    method: str,
    sources: list[RetrievedChunk],
    notes: list[str],
) -> Answer:
    citations = [
        Citation(number=n, **sources[n - 1].model_dump(exclude={"chunk_id", "status", "score"}))
        for n in sorted(grounding.cited_numbers(text))
    ]
    return Answer.model_validate(
        {
            "outcome": "answered",
            "text": text,
            "citations": citations,
            "method": method,
            "notes": notes,
            "resolved_question": question,
        }
    )


def not_found(question: str, reason: str) -> Answer:
    return Answer(
        outcome="not_found",
        text=NOT_FOUND_TEXT,
        method="none",
        notes=[reason],
        resolved_question=question,
    )


def build_service(settings: Settings) -> QuestionService:
    llm = None
    if settings.llm_base_url:
        llm = ChatGenerator(
            settings.llm_base_url,
            settings.llm_model,
            settings.llm_api_key.get_secret_value(),
            settings.llm_timeout_seconds,
            settings.llm_prompt_suffix,
        )
    return QuestionService(
        Store(settings.database),
        MiniLMEmbedder(settings.model_dir),
        llm,
        top_k=settings.top_k,
        candidate_k=settings.candidate_k,
        min_similarity=settings.min_similarity,
    )
