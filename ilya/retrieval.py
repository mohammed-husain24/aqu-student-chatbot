from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Set

from .config import AppConfig
from .i18n import detect_language, normalize_for_match, tokenize
from .knowledge import KnowledgeBase
from .models import RetrievedChunk


STOPWORDS = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "in",
    "on",
    "for",
    "to",
    "of",
    "from",
    "about",
    "how",
    "what",
    "when",
    "where",
    "which",
    "can",
    "Ù‡Ù„",
    "ÙƒÙŠÙ",
    "Ù…Ø§",
    "Ù…Ø§Ø°Ø§",
    "Ø¹Ù†",
    "ÙÙŠ",
    "Ø¹Ù„Ù‰",
    "Ø§Ù„Ù‰",
    "Ø¥Ù„Ù‰",
}


QUERY_DOC_TYPE_BOOSTS = {
    "admissions_catalog": [
        "program",
        "programs",
        "major",
        "study",
        "eligible",
        "qualify",
        "minimum",
        "average",
        "ØªØ®ØµØµ",
        "Ø¨Ø±Ø§Ù…Ø¬",
        "Ù…Ø¹Ø¯Ù„",
    ],
    "admissions_policy": ["certificate", "certificates", "tawjihi", "bagrut", "accepted", "Ø´Ù‡Ø§Ø¯Ø©", "ØªÙˆØ¬ÙŠÙ‡ÙŠ"],
    "procedure": ["document", "documents", "procedure", "form", "registration", "apply", "application", "fees", "ÙˆØ«Ø§Ø¦Ù‚", "ØªØ³Ø¬ÙŠÙ„", "Ø±Ø³ÙˆÙ…"],
    "scholarship": ["scholarship", "scholarships", "aid", "grant", "Ø§Ù„Ù…Ù†Ø­", "Ù…Ù†Ø­Ø©", "Ù…Ø³Ø§Ø¹Ø¯Ø§Øª"],
    "housing": ["housing", "residence", "dorm", "Ø§Ù„Ø³ÙƒÙ†", "Ø³ÙƒÙ†"],
    "academic_calendar": ["calendar", "semester", "academic year", "Ø§Ù„ØªÙ‚ÙˆÙŠÙ…", "Ø§Ù„ÙØµÙ„"],
    "student_services": ["service", "services", "campus facilities", "Ø®Ø¯Ù…Ø§Øª", "Ù…Ø±Ø§ÙÙ‚"],
    "student_affairs": ["student affairs", "students affairs", "Ø´Ø¤ÙˆÙ† Ø§Ù„Ø·Ù„Ø¨Ø©"],
    "international": ["international", "exchange", "abroad", "Ø¯ÙˆÙ„ÙŠ", "ØªØ¨Ø§Ø¯Ù„"],
    "library": ["library", "books", "Ø§Ù„Ù…ÙƒØªØ¨Ø©"],
    "career": ["career", "jobs", "employment", "training", "ØªÙˆØ¸ÙŠÙ", "ÙˆØ¸Ø§Ø¦Ù", "ØªØ¯Ø±ÙŠØ¨"],
}


def _query_tokens(query: str) -> List[str]:
    return [token for token in tokenize(query) if token not in STOPWORDS and len(token) > 1]


def _keyword_score(query_tokens: Sequence[str], text: str, title: str) -> float:
    if not query_tokens:
        return 0.0
    haystack = normalize_for_match(f"{title} {text}")
    title_norm = normalize_for_match(title)
    hits = sum(1 for token in query_tokens if token in haystack)
    title_hits = sum(1 for token in query_tokens if token in title_norm)
    ratio = hits / max(len(query_tokens), 1)
    title_bonus = title_hits / max(len(query_tokens), 1)
    phrase_bonus = 0.15 if normalize_for_match(" ".join(query_tokens)) in haystack else 0.0
    return min(1.0, ratio + (0.25 * title_bonus) + phrase_bonus)


def _query_is_news(query: str) -> bool:
    normalized = normalize_for_match(query)
    return any(token in normalized for token in ["announcement", "news", "date", "Ù…ÙˆØ¹Ø¯", "Ø¥Ø¹Ù„Ø§Ù†", "Ø§Ø¹Ù„Ø§Ù†", "Ø®Ø¨Ø±"])


def _query_is_staff(query: str) -> bool:
    normalized = normalize_for_match(query)
    return any(token in normalized for token in ["staff", "professor", "doctor", "academic staff", "Ø§Ù„Ø·Ø§Ù‚Ù…", "Ø¯ÙƒØªÙˆØ±", "Ø£Ø³ØªØ§Ø°"])


def _category_boost(doc_type: str, normalized_query: str) -> float:
    tokens = QUERY_DOC_TYPE_BOOSTS.get(doc_type, [])
    if not tokens:
        return 0.0
    return 0.18 if any(token in normalized_query for token in tokens) else 0.0


class Retriever:
    def __init__(self, knowledge_base: KnowledgeBase, config: AppConfig) -> None:
        self.knowledge_base = knowledge_base
        self.config = config

    def search(
        self,
        query: str,
        *,
        top_k: Optional[int] = None,
        include_doc_types: Optional[Iterable[str]] = None,
        exclude_doc_types: Optional[Iterable[str]] = None,
    ) -> List[RetrievedChunk]:
        query = (query or "").strip()
        if not query:
            return []

        query_tokens = _query_tokens(query)
        query_embedding = self.knowledge_base.encode_query(query)
        query_lang = detect_language(query)
        include = set(include_doc_types or [])
        exclude = set(exclude_doc_types or [])
        wants_news = _query_is_news(query)
        wants_staff = _query_is_staff(query)
        normalized_query = normalize_for_match(query)

        scored: List[RetrievedChunk] = []
        embeddings = self.knowledge_base.embeddings

        for idx, chunk in enumerate(self.knowledge_base.chunks):
            doc_type = chunk["doc_type"]
            if include and doc_type not in include:
                continue
            if exclude and doc_type in exclude:
                continue
            if doc_type == "news" and not wants_news and not include:
                continue
            if doc_type == "academic_staff" and not wants_staff and not include:
                continue

            lexical_score = _keyword_score(query_tokens, chunk["text"], chunk["title"])
            semantic_score = 0.0
            if query_embedding is not None and embeddings is not None:
                semantic_score = float(embeddings[idx] @ query_embedding)
                semantic_score = max(0.0, min(1.0, (semantic_score + 1.0) / 2.0))

            score = (
                (semantic_score * self.config.retrieval_semantic_weight)
                + (lexical_score * self.config.retrieval_keyword_weight)
                + float(chunk.get("source_weight", 0.0))
                + _category_boost(doc_type, normalized_query)
            )

            if chunk["language"] == query_lang:
                score += 0.05
            if doc_type == "news" and not wants_news:
                score -= 0.6
            if doc_type == "academic_staff" and not wants_staff:
                score -= 1.0
            if doc_type == "news" and wants_news:
                score += 1.0
            if doc_type == "academic_staff" and wants_staff:
                score += 1.8
            if doc_type == "procedure" and any(token in normalized_query for token in ["document", "procedure", "step", "ÙˆØ«ÙŠÙ‚Ø©", "Ø¥Ø¬Ø±Ø§Ø¡", "Ø§Ù„ÙˆØ«Ø§Ø¦Ù‚"]):
                score += 0.1
            if doc_type == "admissions_catalog" and any(token in normalized_query for token in ["apply", "eligible", "program", "ØªØ®ØµØµ", "Ù…Ø¤Ù‡Ù„", "Ø§Ù‚Ø¯Ù…", "Ø£Ù‚Ø¯Ù…"]):
                score += 0.12

            overlap_count = sum(1 for token in query_tokens if token in normalize_for_match(chunk["text"]))
            scored.append(
                RetrievedChunk(
                    text=chunk["text"],
                    source_path=chunk["source_path"],
                    source_url=chunk.get("source_url"),
                    title=chunk["title"],
                    language=chunk["language"],
                    doc_type=doc_type,
                    score=score,
                    semantic_score=semantic_score,
                    lexical_score=lexical_score,
                    overlap_count=overlap_count,
                    term=chunk.get("term"),
                )
            )

        scored.sort(key=lambda item: item.score, reverse=True)
        return self._dedupe(scored, top_k or self.config.retrieval_top_k)

    def _dedupe(self, scored: List[RetrievedChunk], top_k: int) -> List[RetrievedChunk]:
        results: List[RetrievedChunk] = []
        seen_keys: Set[str] = set()
        for item in scored:
            signature = f"{item.source_path}|{normalize_for_match(item.title)}"
            if signature in seen_keys and item.score < 0.7:
                continue
            seen_keys.add(signature)
            if results and normalize_for_match(item.text[:180]) == normalize_for_match(results[-1].text[:180]):
                continue
            results.append(item)
            if len(results) >= top_k:
                break
        return results

    def confidence_for(self, results: Sequence[RetrievedChunk]) -> str:
        if not results:
            return "low"
        top = results[0].score
        if top >= 0.72:
            return "high"
        if top >= self.config.retrieval_low_confidence_threshold:
            return "medium"
        return "low"

