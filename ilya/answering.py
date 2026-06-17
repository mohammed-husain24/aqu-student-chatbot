from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .admissions import AdmissionsCatalog, evaluate_program, format_streams
from .config import AppConfig
from .i18n import detect_language, display_stream, msg, normalize_for_match, tokenize
from .models import AnswerPayload, ProgramEntry, RetrievedChunk, SourceLink, StudentProfile
from .profile import extract_profile_updates, looks_like_question, profile_summary
from .program_aliases import find_program_alias
from .providers import GroundedLLMClient

if TYPE_CHECKING:
    from .retrieval import Retriever


PROGRAM_INTENT_KEYWORDS = [
    "program",
    "programs",
    "specialization",
    "specializations",
    "faculty",
    "faculties",
    "major",
    "study",
    "join",
    "enter",
    "apply",
    "eligible",
    "qualify",
    "based on my score",
    "with my score",
    "diploma",
    "diplomas",
    "bachelor",
    "bachelors",
    "تخصص",
    "التخصصات",
    "البرامج",
    "الكليات",
    "ادرس",
    "أدرس",
    "التحق",
    "اقدم",
    "أقدم",
    "مؤهل",
    "ينفع",
    "بنفع",
]

DOCUMENT_KEYWORDS = [
    "document",
    "documents",
    "required documents",
    "paperwork",
    "procedure",
    "steps",
    "how to apply",
    "what do i need to apply",
    "need to apply",
    "application requirements",
    "requirements",
    "seat number",
    "application card",
    "وثائق",
    "الوثائق",
    "مستندات",
    "الأوراق المطلوبة",
    "اجراء",
    "إجراء",
    "خطوات",
    "كيف اقدم",
    "كيف بقدم",
    "شو الاوراق",
    "شو بدي للتقديم",
    "شو بحتاج للتقديم",
]

FEE_KEYWORDS = [
    "tuition",
    "fee",
    "fees",
    "cost",
    "price",
    "رسوم",
    "تكلفة",
    "القسط",
]

HOUSING_KEYWORDS = [
    "housing",
    "residence",
    "dorm",
    "dormitory",
    "student housing",
    "السكن",
    "السكن الجامعي",
    "السكن الداخلي",
]

UNIVERSITY_OVERVIEW_KEYWORDS = [
    "about the university",
    "about your university",
    "tell me about the university",
    "what is al quds university",
    "about al quds university",
    "عن الجامعة",
    "عن جامعة القدس",
    "احكيلي عن الجامعة",
    "عرفني على الجامعة",
    "ما هي جامعة القدس",
]

SCHOLARSHIP_KEYWORDS = [
    "scholarship",
    "scholarships",
    "financial aid",
    "aid",
    "grant",
    "grants",
    "المنح",
    "منحة",
    "منح جامعية",
    "المساعدات المالية",
    "مساعدات مالية",
]

REASONING_EXPLANATION_PATTERNS = [
    r"how did you know",
    r"why did you say",
    r"without asking",
    r"before asking",
    r"without my score",
    r"without asking for my score",
    r"without knowing my score",
    r"كيف عرفت",
    r"ليش قلت",
    r"لماذا قلت",
    r"بدون ما تعرف معدلي",
    r"قبل ما تعرف معدلي",
    r"بدون ما تسأل عن معدلي",
]

BROAD_APPLY_PATTERNS = [
    r"what can i apply",
    r"which programs can i apply",
    r"what programs suit me",
    r"what fits me",
    r"what can i study",
    r"what should i study",
    r"what majors can i study",
    r"based on my score",
    r"with my score",
    r"شو بقدر اقدم",
    r"ايش بقدر اقدم",
    r"ما الذي يمكنني التقديم له",
    r"شو التخصصات اللي بناسبني",
    r"شو بقدر ادرس",
    r"شو بقدر أدرس",
    r"شو ممكن ادرس",
    r"شو ممكن أدرس",
    r"ايش بقدر ادرس",
    r"ايش بقدر أدرس",
    r"ماذا يمكنني دراسة",
    r"اعطيني خيارات",
    r"اعطني خيارات",
    r"بناء على معدلي",
]

SPECIFIC_ELIGIBILITY_PATTERNS = [
    r"can i apply to",
    r"can i study",
    r"can i join",
    r"can i enter",
    r"can i get into",
    r"am i eligible",
    r"do i qualify",
    r"is .* suitable for me",
    r"هل أستطيع التقديم",
    r"هل أستطيع دراسة",
    r"هل يمكنني دراسة",
    r"هل انا مؤهل",
    r"بقدر أقدم",
    r"بنفع أقدم",
    r"هل بقدر أدرس",
    r"بنفع أدرس",
]

MORE_PATTERNS = [
    "more",
    "show more",
    "more options",
    "continue",
    "المزيد",
    "زيدني",
    "كمل",
    "كمّل",
    "اعطيني المزيد",
]

RECOMMENDATION_PAGE_SIZE = 4


def _degree_scope_from_text(text: str) -> Optional[str]:
    normalized = normalize_for_match(text)
    if any(token in normalized for token in ["bachelor s", "بكالوريوس", "البكالوريوس"]):
        return "bachelor"
    if any(token in normalized for token in ["diplomas", "دبلوم", "الدبلوم", "الدبلومات"]):
        return "diploma"
    if any(token in normalized for token in ["bachelor", "bachelors", "بكالوريوس"]):
        return "bachelor"
    if any(token in normalized for token in ["diploma", "دبلوم"]):
        return "diploma"
    return None


def _is_broad_applicability_query(text: str) -> bool:
    normalized = normalize_for_match(text)
    return any(re.search(pattern, normalized, re.IGNORECASE) for pattern in BROAD_APPLY_PATTERNS)


def _is_specific_eligibility_query(text: str) -> bool:
    normalized = normalize_for_match(text)
    return any(re.search(pattern, normalized, re.IGNORECASE) for pattern in SPECIFIC_ELIGIBILITY_PATTERNS)


def _is_documents_query(text: str) -> bool:
    normalized = normalize_for_match(text)
    return any(token in normalized for token in DOCUMENT_KEYWORDS)


def _is_fee_query(text: str) -> bool:
    normalized = normalize_for_match(text)
    return any(token in normalized for token in FEE_KEYWORDS)


def _is_housing_query(text: str) -> bool:
    normalized = normalize_for_match(text)
    return any(token in normalized for token in HOUSING_KEYWORDS)


def _is_university_overview_query(text: str) -> bool:
    normalized = normalize_for_match(text)
    return any(token in normalized for token in UNIVERSITY_OVERVIEW_KEYWORDS)


def _is_scholarship_query(text: str) -> bool:
    normalized = normalize_for_match(text)
    return any(token in normalized for token in SCHOLARSHIP_KEYWORDS)


def _is_reasoning_explanation_query(text: str) -> bool:
    normalized = normalize_for_match(text)
    return any(re.search(pattern, normalized, re.IGNORECASE) for pattern in REASONING_EXPLANATION_PATTERNS)


def _is_more_query(text: str) -> bool:
    normalized = normalize_for_match(text)
    return any(normalized == pattern or normalized.startswith(f"{pattern} ") for pattern in MORE_PATTERNS)


def _is_program_listing_query(text: str) -> bool:
    normalized = normalize_for_match(text)
    if (
        _is_broad_applicability_query(text)
        or _is_specific_eligibility_query(text)
        or _is_documents_query(text)
        or _is_fee_query(text)
    ):
        return False
    if find_program_alias(text, include_degrees=True) or _degree_scope_from_text(text):
        return True
    return any(token in normalized for token in PROGRAM_INTENT_KEYWORDS)


def _profile_has_score(profile: StudentProfile) -> bool:
    return bool(profile.tawjihi_score or profile.high_school_average)


def _is_greeting_only(text: str) -> bool:
    normalized = normalize_for_match(text)
    greetings = {
        "hi",
        "hello",
        "hey",
        "good morning",
        "good evening",
        "مرحبا",
        "مرحباً",
        "اهلا",
        "أهلا",
        "السلام عليكم",
    }
    return normalized in {normalize_for_match(item) for item in greetings}


def _is_name_recall_query(text: str) -> bool:
    normalized = normalize_for_match(text)
    return any(
        token in normalized
        for token in [
            "what is my name",
            "what s my name",
            "what was my name",
            "do you remember my name",
            "شو اسمي",
            "ما اسمي",
            "بتتذكر اسمي",
        ]
    )


def _is_score_recall_query(text: str) -> bool:
    normalized = normalize_for_match(text)
    return any(
        token in normalized
        for token in [
            "what is my score",
            "what was my score",
            "what is my average",
            "what was my average",
            "my tawjihi score",
            "كم معدلي",
            "شو معدلي",
            "كم علامتي",
        ]
    )


def _is_stream_recall_query(text: str) -> bool:
    normalized = normalize_for_match(text)
    return any(
        token in normalized
        for token in [
            "what is my stream",
            "what was my stream",
            "what is my branch",
            "what was my branch",
            "شو فرعي",
            "ما فرعي",
            "ايش فرعي",
        ]
    )


def _is_source_request(text: str) -> bool:
    normalized = normalize_for_match(text)
    return any(
        token in normalized
        for token in [
            "source",
            "sources",
            "source please",
            "give me source",
            "give me the source",
            "link",
            "links",
            "اعطيني المصدر",
            "أعطيني المصدر",
            "المصدر",
            "الرابط",
        ]
    )


def _is_short_answer_request(text: str) -> bool:
    normalized = normalize_for_match(text)
    return any(
        token in normalized
        for token in [
            "short answer",
            "answer short",
            "briefly",
            "brief",
            "in two sentences",
            "2 short sentences",
            "two short sentences",
            "جاوبني باختصار",
            "باختصار",
            "مختصر",
        ]
    )


def _is_short_only_query(text: str) -> bool:
    normalized = normalize_for_match(text)
    return normalized in {
        "short",
        "short answer",
        "answer short",
        "brief",
        "briefly",
        "جاوبني باختصار",
        "باختصار",
        "مختصر",
    }


def _is_contextual_eligibility_follow_up(text: str) -> bool:
    normalized = normalize_for_match(text)
    return any(
        token in normalized
        for token in [
            "do i qualify",
            "am i eligible",
            "can i enter",
            "can i apply",
            "can i study it",
            "what minimum",
            "minimum",
            "accepted streams",
            "what campus",
            "campus",
            "هل انا مؤهل",
            "هل بقدر",
            "بنفع",
            "الحد الادنى",
            "الحد الأدنى",
            "اي فرع",
            "وين",
        ]
    )


def _sources_to_context(sources: Sequence[SourceLink]) -> List[Dict[str, str]]:
    return [source.to_dict() for source in sources]


def _sources_from_context(context: Dict[str, object]) -> List[SourceLink]:
    restored: List[SourceLink] = []
    for item in context.get("last_answer_sources") or []:
        if not isinstance(item, dict):
            continue
        restored.append(
            SourceLink(
                label=str(item.get("label") or item.get("title") or item.get("source_path") or "Source"),
                href=str(item.get("href") or "#"),
                source_path=str(item.get("source_path") or ""),
                title=str(item.get("title") or ""),
            )
        )
    return restored


def _remember_answer_context(
    context: Dict[str, object],
    *,
    answer: str = "",
    sources: Optional[Sequence[SourceLink]] = None,
    topic: Optional[str] = None,
    program: Optional[str] = None,
    degree: Optional[str] = None,
    recommendation_context: Optional[Dict[str, object]] = None,
    short_requested: Optional[bool] = None,
) -> Dict[str, object]:
    next_context = dict(context or {})
    if recommendation_context:
        next_context.update(recommendation_context)
        next_context["last_recommendation_context"] = dict(recommendation_context)
        next_context["last_active_topic"] = "recommendations"
    elif topic:
        for key in ["type", "degree_type", "offset", "query_hint"]:
            next_context.pop(key, None)
        next_context["last_active_topic"] = topic
    if program:
        next_context["last_active_program"] = program
    if degree:
        next_context["last_active_degree"] = degree
    if sources is not None:
        next_context["last_answer_sources"] = _sources_to_context(sources)
    if answer:
        next_context["last_answer_summary"] = answer[:1200]
    if short_requested is not None:
        next_context["last_user_requested_short_answer"] = bool(short_requested)
    return next_context


def _shorten_answer(answer: str, language: str, *, max_items: int = 4) -> str:
    lines = [line.strip(" -") for line in (answer or "").splitlines() if line.strip()]
    if not lines:
        return answer
    if len(answer) <= 650 and len(lines) <= max_items:
        return answer
    picked = lines[:max_items]
    return "\n".join(f"- {line}" for line in picked)


def _format_source_reuse(sources: Sequence[SourceLink], language: str) -> str:
    if not sources:
        return (
            "I do not have a saved source for the previous answer."
            if language == "en"
            else "لا يوجد مصدر محفوظ للإجابة السابقة."
        )
    heading = "Here are the sources from my previous answer:" if language == "en" else "هذه مصادر الإجابة السابقة:"
    lines = [heading]
    for source in sources[:4]:
        label = source.label or source.title or source.source_path or source.href
        lines.append(f"- {label}")
    return "\n".join(lines)


def _format_memory_answer(kind: str, profile: StudentProfile, language: str) -> str:
    if kind == "name":
        if profile.name:
            return f"Your name is {profile.name}." if language == "en" else f"اسمك {profile.name}."
        return "I do not know your name yet." if language == "en" else "لا أعرف اسمك بعد."
    if kind == "score":
        score = profile.tawjihi_score or profile.high_school_average
        if score is not None:
            return f"Your saved score is {score:g}%." if language == "en" else f"معدلك المحفوظ هو {score:g}%."
        return "I do not have your score saved yet." if language == "en" else "لا يوجد معدل محفوظ عندي بعد."
    if profile.stream:
        stream = display_stream(profile.stream, language) or profile.stream
        return f"Your saved stream is {stream}." if language == "en" else f"فرعك المحفوظ هو {stream}."
    return "I do not have your stream saved yet." if language == "en" else "لا يوجد فرع محفوظ عندي بعد."


def _format_profile_acknowledgement(changed: Dict[str, object], profile: StudentProfile, language: str) -> str:
    parts: List[str] = []
    if "name" in changed and profile.name:
        parts.append(
            f"Hello {profile.name}, nice to meet you."
            if language == "en"
            else f"مرحبًا {profile.name}، تشرفت بك."
        )
    if "tawjihi_score" in changed or "high_school_average" in changed:
        score = profile.tawjihi_score or profile.high_school_average
        if score is not None:
            parts.append(
                f"I saved your score as {score:g}%."
                if language == "en"
                else f"تم حفظ معدلك {score:g}%."
            )
    if "stream" in changed and profile.stream:
        stream = display_stream(profile.stream, language) or profile.stream
        parts.append(
            f"I saved your stream as {stream}."
            if language == "en"
            else f"تم حفظ فرعك على أنه {stream}."
        )
    if "degree_interest" in changed and profile.degree_interest:
        degree_label = "bachelor's options" if profile.degree_interest == "bachelor" else "diploma options"
        if language == "ar":
            degree_label = "خيارات البكالوريوس" if profile.degree_interest == "bachelor" else "خيارات الدبلوم"
        parts.append(
            f"I saved that you want {degree_label}."
            if language == "en"
            else f"تم حفظ أنك تريد {degree_label}."
        )
    if "intended_program" in changed and profile.intended_program:
        parts.append(
            f"I saved your intended program as {profile.intended_program}."
            if language == "en"
            else f"تم حفظ التخصص الذي تريده: {profile.intended_program}."
        )
    if "student_origin" in changed and profile.student_origin:
        label = "international student" if profile.student_origin == "international" else "local student"
        if language == "ar":
            label = "طالب دولي" if profile.student_origin == "international" else "طالب محلي"
        parts.append(
            f"I saved that you are a {label}."
            if language == "en"
            else f"تم حفظ أنك {label}."
        )
    if "language_preference" in changed:
        parts.append(msg("same_language_note", language))
    if "name" in changed and len(parts) == 1:
        parts.append(
            "I can help with admissions, programs, fees, scholarships, housing, and university procedures."
            if language == "en"
            else "أستطيع مساعدتك في القبول، والتخصصات، والرسوم، والمنح، والسكن، وإجراءات الجامعة."
        )
    return " ".join(parts) if parts else msg("saved_profile", language)


def _sentence_split(text: str) -> List[str]:
    sentences = re.split(r"(?<=[\.\!\?؟])\s+", text or "")
    return [sentence.strip() for sentence in sentences if sentence.strip()]


def _score_sentence(sentence: str, query_tokens: Sequence[str]) -> float:
    normalized = normalize_for_match(sentence)
    hits = sum(1 for token in query_tokens if token in normalized)
    return hits / max(len(query_tokens), 1)


def _extractive_summary(query: str, results: Sequence[RetrievedChunk], language: str) -> str:
    query_tokens = tokenize(query)
    picked: List[str] = []
    seen = set()
    for chunk in results[:4]:
        for sentence in _sentence_split(chunk.text):
            if len(sentence) < 40:
                continue
            score = _score_sentence(sentence, query_tokens)
            if score <= 0 and len(picked) >= 2:
                continue
            normalized = normalize_for_match(sentence)
            if normalized in seen:
                continue
            picked.append(sentence)
            seen.add(normalized)
            if len(picked) >= 4:
                break
        if len(picked) >= 4:
            break
    if not picked:
        return msg("no_info", language)
    return "\n".join(f"- {sentence}" for sentence in picked[:4])


def _overview_results(results: Sequence[RetrievedChunk]) -> List[RetrievedChunk]:
    filtered: List[RetrievedChunk] = []
    banned_tokens = [
        "bank",
        "payment",
        "fees",
        "fee",
        "application",
        "apply",
        "documents",
        "admission card",
        "بنك",
        "رسوم",
        "القسط",
        "الدفع",
        "التقديم",
        "الوثائق",
        "الأوراق",
    ]
    preferred_tokens = [
        "about al-quds",
        "al-quds university",
        "university overview",
        "about the university",
        "جامعة القدس هي",
        "جامعة القدس عن قرب",
        "تأسست جامعة القدس",
    ]
    for item in results:
        haystack = normalize_for_match(f"{item.title} {item.text}")
        if any(token in haystack for token in banned_tokens):
            continue
        filtered.append(item)
    if filtered:
        filtered.sort(
            key=lambda item: (
                any(token in normalize_for_match(f"{item.title} {item.text}") for token in preferred_tokens),
                item.score,
            ),
            reverse=True,
        )
        return filtered
    return list(results)


def _housing_results(results: Sequence[RetrievedChunk]) -> List[RetrievedChunk]:
    filtered: List[RetrievedChunk] = []
    banned_tokens = [
        "complaints",
        "inquiries",
        "payment account",
        "bank of palestine",
        "deposit",
        "الشكاوى",
        "الاستفسارات",
        "حساب الدفع",
        "بنك فلسطين",
        "مبلغ رمزي",
    ]
    preferred_tokens = [
        "housing",
        "residence",
        "quiet educational",
        "comfort and safety",
        "السكن",
        "السكن الجامعي",
        "الإقامة",
        "الراحة",
        "الأمان",
    ]
    for item in results:
        haystack = normalize_for_match(f"{item.title} {item.text}")
        if any(token in haystack for token in banned_tokens):
            continue
        filtered.append(item)
    if filtered:
        filtered.sort(
            key=lambda item: (
                any(token in normalize_for_match(f"{item.title} {item.text}") for token in preferred_tokens),
                item.score,
            ),
            reverse=True,
        )
        return filtered
    return list(results)


def _scholarship_results(results: Sequence[RetrievedChunk]) -> List[RetrievedChunk]:
    filtered: List[RetrievedChunk] = []
    banned_tokens = [
        "bank",
        "swift code",
        "account number",
        "contact information",
        "phone",
        "fax",
        "مجمع شؤون الطلبة",
        "بنك",
        "swift",
        "حساب رقم",
        "معلومات الاتصال",
        "هاتف",
        "فاكس",
    ]
    preferred_tokens = [
        "financial aid",
        "scholarships",
        "student financial aid",
        "55%",
        "منح",
        "المساعدات المالية",
        "وحدة المساعدات المالية",
        "55%",
    ]
    for item in results:
        haystack = normalize_for_match(f"{item.title} {item.text}")
        if any(token in haystack for token in banned_tokens):
            continue
        filtered.append(item)
    if filtered:
        filtered.sort(
            key=lambda item: (
                any(token in normalize_for_match(f"{item.title} {item.text}") for token in preferred_tokens),
                item.score,
            ),
            reverse=True,
        )
        return filtered
    return list(results)


def _source_links_from_chunks(results: Sequence[RetrievedChunk]) -> List[SourceLink]:
    links: List[SourceLink] = []
    seen = set()
    for chunk in results[:4]:
        href = chunk.source_url or f"/source/{chunk.source_path}"
        if href in seen:
            continue
        seen.add(href)
        links.append(
            SourceLink(
                label=chunk.title,
                href=href,
                source_path=chunk.source_path,
                title=chunk.title,
            )
        )
    return links


def _source_links_from_programs(programs: Iterable[ProgramEntry], language: str) -> List[SourceLink]:
    links: List[SourceLink] = []
    seen = set()
    for program in programs:
        href = program.source_url or f"/source/{program.source_path}"
        if href in seen:
            continue
        seen.add(href)
        label = "Offered programs" if language == "en" else "البرامج المطروحة"
        links.append(SourceLink(label=label, href=href, source_path=program.source_path, title=program.display_name()))
    return links


def _format_term_prefix(term: Optional[str], language: str) -> str:
    if not term:
        return ""
    if language == "en":
        return f"Based on the listed term {term}:\n"
    return f"استنادًا إلى القائمة المنشورة للفترة {term}:\n"


def _format_minimum_clause(program: ProgramEntry, language: str) -> str:
    if program.minimum_average is not None:
        return (
            f"minimum {program.minimum_average:g}%"
            if language == "en"
            else f"الحد الأدنى {program.minimum_average:g}%"
        )
    listed = (program.special_conditions or "").strip()
    if listed:
        return (
            f"minimum listed in the source as: {listed}"
            if language == "en"
            else f"الحد الأدنى مذكور في المصدر: {listed}"
        )
    return "minimum not clearly specified" if language == "en" else "الحد الأدنى غير موضح بوضوح"


def _format_eligibility(programs: Sequence[ProgramEntry], profile: StudentProfile, language: str) -> str:
    score = profile.tawjihi_score or profile.high_school_average
    lines: List[str] = []
    if programs and programs[0].academic_term:
        lines.append(_format_term_prefix(programs[0].academic_term, language).strip())
    for program in programs[:3]:
        evaluation = evaluate_program(program, profile)
        base = f"- {program.display_name()}: {_format_minimum_clause(program, language)}."
        stream_text = format_streams(program, language)
        if language == "en":
            base += f" Accepted stream(s): {stream_text}."
        else:
            base += f" الفروع المقبولة: {stream_text}."

        if score is not None and evaluation["score_ok"] is not None:
            if evaluation["score_ok"]:
                base += " Your score meets this minimum." if language == "en" else " معدلك يحقق هذا الحد الأدنى."
            else:
                base += " Your score is below this minimum." if language == "en" else " معدلك أقل من هذا الحد الأدنى."

        if profile.stream:
            if evaluation["stream_ok"] is True:
                base += " Your stream matches the listed stream requirement." if language == "en" else " فرعك يطابق شرط الفرع المذكور."
            elif evaluation["stream_ok"] is False:
                base += " Your stream does not match the listed stream requirement." if language == "en" else " فرعك لا يطابق شرط الفرع المذكور."
            else:
                base += " " + msg("unknown_stream_policy", language)

        if program.special_conditions and program.minimum_average is not None:
            if language == "en":
                base += f" Special note: {program.special_conditions}"
            else:
                base += f" ملاحظة خاصة: {program.special_conditions}"
        lines.append(base)
    return "\n".join(line for line in lines if line)


def _format_recommendations(
    recommendations: Sequence[Tuple[ProgramEntry, Dict[str, Optional[bool]]]],
    profile: StudentProfile,
    degree_type: str,
    language: str,
    *,
    continuation: bool = False,
    has_more: bool = False,
) -> str:
    if not recommendations:
        return msg("no_matching_programs", language)

    label = "bachelor's" if degree_type == "bachelor" else "diploma"
    if language == "ar":
        label = "البكالوريوس" if degree_type == "bachelor" else "الدبلوم"
    if continuation:
        intro = (
            f"Here are more {label} options that look compatible with the information you shared:"
            if language == "en"
            else f"هذه خيارات إضافية من {label} تبدو متوافقة مع المعلومات التي شاركتها:"
        )
    else:
        intro = (
            f"These {label} options look compatible with the information you shared:"
            if language == "en"
            else f"هذه خيارات {label} التي تبدو متوافقة مع المعلومات التي شاركتها:"
        )

    lines = [intro]
    for program, evaluation in recommendations[:RECOMMENDATION_PAGE_SIZE]:
        line = f"- {program.display_name()} ({_format_minimum_clause(program, language)}, {format_streams(program, language)})"
        if program.special_conditions and program.minimum_average is not None:
            line += f" - {program.special_conditions}"
        if evaluation["stream_ok"] is None and profile.stream:
            line += f" - {msg('unknown_stream_policy', language)}"
        lines.append(line)
    if has_more:
        lines.append(msg("ask_more_available", language))
    return "\n".join(lines)


def _format_program_overview(programs: Sequence[ProgramEntry], profile: StudentProfile, language: str) -> str:
    if not programs:
        return msg("no_matching_programs", language)
    intro = msg("eligibility_overview_intro", language)
    lines = [intro]
    for program in programs[:3]:
        line = (
            f"- {program.display_name()}: {_format_minimum_clause(program, language)}, accepted stream(s): {format_streams(program, language)}."
            if language == "en"
            else f"- {program.display_name()}: {_format_minimum_clause(program, language)}، والفروع المقبولة: {format_streams(program, language)}."
        )
        if program.special_conditions and program.minimum_average is not None:
            line += f" {program.special_conditions}"
        lines.append(line)
    if not _profile_has_score(profile):
        lines.append(msg("missing_score", language))
    if not profile.stream:
        lines.append(msg("missing_stream", language))
    return "\n".join(lines)


def _build_profile_pending(original_query: str, profile: StudentProfile, *, require_degree: bool) -> Dict[str, object]:
    missing: List[str] = []
    if not _profile_has_score(profile):
        missing.append("score")
    if not profile.stream:
        missing.append("stream")
    if require_degree and not profile.degree_interest:
        missing.append("degree")
    if not missing:
        return {}
    return {
        "type": "admissions_profile",
        "original_query": original_query,
        "require_degree": require_degree,
        "missing": missing,
    }


def _prompt_for_pending_field(field: str, language: str) -> str:
    if field == "score":
        return msg("missing_score", language)
    if field == "stream":
        return msg("missing_stream", language)
    return msg("clarify_degree_scope", language)


def _slot_update_note(changed: Dict[str, object], language: str) -> str:
    notes: List[str] = []
    if "tawjihi_score" in changed or "high_school_average" in changed:
        notes.append(msg("saved_score_continue", language))
    if "stream" in changed:
        notes.append(msg("saved_stream_continue", language))
    if "degree_interest" in changed:
        notes.append(msg("saved_degree_continue", language))
    return " ".join(notes)


def _format_pending_follow_up(changed: Dict[str, object], field: str, language: str) -> str:
    prefix = _slot_update_note(changed, language)
    prompt = _prompt_for_pending_field(field, language)
    if prefix:
        return f"{prefix} {prompt}"
    return prompt


def _should_consume_pending_reply(query: str, changed: Dict[str, object], pending: Dict[str, object]) -> bool:
    if not pending:
        return False
    missing = set(pending.get("missing") or [])
    if "degree" in missing and ("degree_interest" in changed or _degree_scope_from_text(query)):
        return True
    if "score" in missing and ("tawjihi_score" in changed or "high_school_average" in changed):
        return True
    if "stream" in missing and "stream" in changed:
        return True
    if len(tokenize(query)) <= 4 and not looks_like_question(query):
        return True
    return False


def _format_reasoning_explanation(profile: StudentProfile, language: str) -> str:
    has_score = _profile_has_score(profile)
    has_stream = bool(profile.stream)
    if not has_score and not has_stream:
        return msg("reasoning_explanation_missing_both", language)
    if not has_score:
        return msg("reasoning_explanation_missing_score", language)
    if not has_stream:
        return msg("reasoning_explanation_missing_stream", language)
    if language == "en":
        return "I used the score and stream you already shared earlier in this session."
    return "اعتمدت على المعدل والفرع اللذين شاركتهما سابقًا في هذه الجلسة."


def _recommendation_context(degree_type: str, shown_count: int, *, query_hint: str = "") -> Dict[str, object]:
    context: Dict[str, object] = {"type": "recommendations", "degree_type": degree_type, "offset": shown_count}
    if query_hint:
        context["query_hint"] = query_hint
    return context


def _filter_recommendations_for_profile(
    programs: Sequence[ProgramEntry],
    profile: StudentProfile,
) -> List[Tuple[ProgramEntry, Dict[str, Optional[bool]]]]:
    filtered: List[Tuple[ProgramEntry, Dict[str, Optional[bool]]]] = []
    for program in programs:
        evaluation = evaluate_program(program, profile)
        if (profile.tawjihi_score is not None or profile.high_school_average is not None) and program.minimum_average is None and not program.special_conditions:
            continue
        if profile.stream and not program.accepted_streams:
            continue
        if profile.tawjihi_score is not None or profile.high_school_average is not None:
            if evaluation["score_ok"] is False:
                continue
        if profile.stream and evaluation["stream_ok"] is False:
            continue
        filtered.append((program, evaluation))
    filtered.sort(
        key=lambda item: (
            0 if item[1]["score_ok"] is False else 1,
            item[0].minimum_average or 0,
        ),
        reverse=True,
    )
    return filtered


class IlyaAssistant:
    def __init__(
        self,
        *,
        config: AppConfig,
        retriever: Retriever,
        catalog: AdmissionsCatalog,
        llm_client: GroundedLLMClient,
    ) -> None:
        self.config = config
        self.retriever = retriever
        self.catalog = catalog
        self.llm_client = llm_client

    def welcome_message(self, language: str) -> str:
        return msg("welcome", language)

    def _continue_recommendations(
        self,
        *,
        profile: StudentProfile,
        language: str,
        context: Dict[str, object],
    ) -> Optional[AnswerPayload]:
        if context.get("type") != "recommendations":
            return None
        degree_type = str(context.get("degree_type") or profile.degree_interest or "bachelor")
        query_hint = str(context.get("query_hint") or "").strip()
        if query_hint:
            programs = self.catalog.match_programs(query_hint, language, degree_type, limit=30)
            recommendations = _filter_recommendations_for_profile(programs, profile)
        else:
            recommendations = self.catalog.recommend_programs(profile, language, degree_type, limit=30)
        offset = int(context.get("offset") or 0)
        next_batch = recommendations[offset : offset + RECOMMENDATION_PAGE_SIZE]
        if not next_batch:
            return AnswerPayload(
                answer=msg("no_more_recommendations", language),
                sources=[],
                confidence="medium",
                language=language,
                profile_updates={},
                conversation_context=context,
            )
        next_offset = offset + len(next_batch)
        has_more = next_offset < len(recommendations)
        sources = _source_links_from_programs([program for program, _ in next_batch], language)
        rec_context = _recommendation_context(degree_type, next_offset, query_hint=query_hint)
        answer_text = _format_recommendations(
            next_batch,
            profile,
            degree_type,
            language,
            continuation=True,
            has_more=has_more,
        )
        return AnswerPayload(
            answer=answer_text,
            sources=sources,
            confidence="high",
            language=language,
            profile_updates={},
            conversation_context=_remember_answer_context(
                context,
                answer=answer_text,
                sources=sources,
                degree=degree_type,
                recommendation_context=rec_context if has_more else None,
            ),
        )

    def respond(
        self,
        *,
        query: str,
        profile: StudentProfile,
        ui_language: str,
        pending_clarification: Optional[Dict[str, object]] = None,
        conversation_context: Optional[Dict[str, object]] = None,
    ) -> AnswerPayload:
        detected_language = detect_language(query, fallback=ui_language or "en")
        profile_updates = extract_profile_updates(query, profile)
        working_profile = StudentProfile.from_dict(profile.to_dict())
        changed = working_profile.merge(profile_updates)

        pending = dict(pending_clarification or {})
        context = dict(conversation_context or {})
        language = working_profile.language_preference or detected_language or "en"
        short_requested = _is_short_answer_request(query)
        if short_requested:
            context = _remember_answer_context(context, short_requested=True)

        if _is_source_request(query):
            sources = _sources_from_context(context)
            answer_text = _format_source_reuse(sources, language)
            return AnswerPayload(
                answer=answer_text,
                sources=sources,
                confidence="high" if sources else "medium",
                language=language,
                profile_updates=changed,
                conversation_context=_remember_answer_context(
                    context,
                    answer=answer_text,
                    sources=sources,
                    topic=str(context.get("last_active_topic") or "source_request"),
                ),
            )

        if _is_greeting_only(query):
            answer_text = (
                "Hi! I’m Ilya. I can help with admissions, programs, scholarships, housing, and university services."
                if language == "en"
                else "مرحباً! أنا إيلياء. أستطيع مساعدتك في القبول، والتخصصات، والمنح، والسكن، وخدمات الجامعة."
            )
            return AnswerPayload(
                answer=answer_text,
                sources=[],
                confidence="high",
                language=language,
                profile_updates=changed,
                conversation_context=_remember_answer_context(context, answer=answer_text, topic="chat"),
            )

        if _is_name_recall_query(query):
            answer_text = _format_memory_answer("name", working_profile, language)
            return AnswerPayload(
                answer=answer_text,
                sources=[],
                confidence="high" if working_profile.name else "medium",
                language=language,
                profile_updates=changed,
                conversation_context=_remember_answer_context(context, answer=answer_text, topic="profile_memory"),
            )

        if _is_score_recall_query(query):
            answer_text = _format_memory_answer("score", working_profile, language)
            return AnswerPayload(
                answer=answer_text,
                sources=[],
                confidence="high" if _profile_has_score(working_profile) else "medium",
                language=language,
                profile_updates=changed,
                conversation_context=_remember_answer_context(context, answer=answer_text, topic="profile_memory"),
            )

        if _is_stream_recall_query(query):
            answer_text = _format_memory_answer("stream", working_profile, language)
            return AnswerPayload(
                answer=answer_text,
                sources=[],
                confidence="high" if working_profile.stream else "medium",
                language=language,
                profile_updates=changed,
                conversation_context=_remember_answer_context(context, answer=answer_text, topic="profile_memory"),
            )

        if _is_short_only_query(query):
            previous = str(context.get("last_answer_summary") or "").strip()
            if previous:
                answer_text = _shorten_answer(previous, language)
            else:
                answer_text = (
                    "Which topic should I answer briefly?"
                    if language == "en"
                    else "عن أي موضوع تريد إجابة مختصرة؟"
                )
            return AnswerPayload(
                answer=answer_text,
                sources=_sources_from_context(context),
                confidence="medium",
                language=language,
                profile_updates=changed,
                conversation_context=_remember_answer_context(context, answer=answer_text, topic=str(context.get("last_active_topic") or "short_answer")),
            )

        if pending.get("type") == "degree_scope":
            pending = {
                "type": "admissions_profile",
                "original_query": str(pending.get("original_query") or query),
                "require_degree": True,
                "missing": ["degree"],
            }

        if pending.get("type") == "admissions_profile":
            original_query = str(pending.get("original_query") or query)
            require_degree = bool(pending.get("require_degree"))
            pending = _build_profile_pending(original_query, working_profile, require_degree=require_degree)
            if _should_consume_pending_reply(query, changed, pending or {"missing": ["degree"]}):
                if pending:
                    return AnswerPayload(
                        answer=_format_pending_follow_up(changed, str((pending.get("missing") or ["score"])[0]), language),
                        sources=[],
                        confidence="high",
                        language=language,
                        needs_clarification=True,
                        profile_updates=changed,
                        pending_clarification=pending,
                        conversation_context=context,
                    )
                query = original_query
                pending = {}
            elif looks_like_question(query) and not _is_more_query(query):
                pending = {}
            elif pending:
                return AnswerPayload(
                    answer=_format_pending_follow_up(changed, str((pending.get("missing") or ["score"])[0]), language),
                    sources=[],
                    confidence="high",
                    language=language,
                    needs_clarification=True,
                    profile_updates=changed,
                    pending_clarification=pending,
                    conversation_context=context,
                )

        if _is_more_query(query):
            continued = self._continue_recommendations(profile=working_profile, language=language, context=context)
            if continued is not None:
                continued.profile_updates = changed
                return continued
            context_program = str(context.get("last_active_program") or working_profile.intended_program or "").strip()
            if context_program:
                programs = self.catalog.match_programs(context_program, language, working_profile.degree_interest)
                if programs:
                    answer_text = _format_eligibility(programs, working_profile, language) if (
                        _profile_has_score(working_profile) and working_profile.stream
                    ) else _format_program_overview(programs, working_profile, language)
                    sources = _source_links_from_programs(programs, language)
                    return AnswerPayload(
                        answer=_shorten_answer(answer_text, language),
                        sources=sources,
                        confidence="high",
                        language=language,
                        profile_updates=changed,
                        conversation_context=_remember_answer_context(
                            context,
                            answer=answer_text,
                            sources=sources,
                            topic="program_eligibility",
                            program=context_program,
                            degree=programs[0].degree_type,
                            short_requested=True,
                        ),
                    )
            answer_text = (
                "What topic do you want me to continue?"
                if language == "en"
                else "أي موضوع تريد أن أكمل عنه؟"
            )
            return AnswerPayload(
                answer=answer_text,
                sources=[],
                confidence="medium",
                language=language,
                profile_updates=changed,
                needs_clarification=True,
                conversation_context=_remember_answer_context(context, answer=answer_text, topic="clarification"),
            )

        if changed and not looks_like_question(query):
            topic = "profile"
            program = working_profile.intended_program if "intended_program" in changed else None
            degree = working_profile.degree_interest if "degree_interest" in changed else None
            answer_text = _format_profile_acknowledgement(changed, working_profile, language)
            return AnswerPayload(
                answer=answer_text,
                sources=[],
                confidence="high",
                language=language,
                profile_updates=changed,
                conversation_context=_remember_answer_context(
                    context,
                    answer=answer_text,
                    topic=topic,
                    program=program,
                    degree=degree,
                ),
            )

        if _is_broad_applicability_query(query):
            degree_interest = _degree_scope_from_text(query) or working_profile.degree_interest
            pending = _build_profile_pending(query, working_profile, require_degree=not bool(degree_interest))
            if pending:
                return AnswerPayload(
                    answer=_prompt_for_pending_field(str((pending.get("missing") or ["score"])[0]), language),
                    sources=[],
                    confidence="medium",
                    language=language,
                    needs_clarification=True,
                    profile_updates=changed,
                    pending_clarification=pending,
                    conversation_context=context,
                )

            matched_programs = self.catalog.match_programs(query, language, degree_interest or "bachelor", limit=30)
            if matched_programs:
                recommendations = _filter_recommendations_for_profile(matched_programs, working_profile)
                query_hint = query
            else:
                recommendations = self.catalog.recommend_programs(working_profile, language, degree_interest or "bachelor", limit=30)
                query_hint = ""
            page = recommendations[:RECOMMENDATION_PAGE_SIZE]
            has_more = len(recommendations) > len(page)
            programs = [program for program, _ in page]
            answer_text = _format_recommendations(page, working_profile, degree_interest or "bachelor", language, has_more=has_more)
            sources = _source_links_from_programs(programs, language)
            rec_context = _recommendation_context(degree_interest or "bachelor", len(page), query_hint=query_hint)
            return AnswerPayload(
                answer=_shorten_answer(answer_text, language) if short_requested else answer_text,
                sources=sources,
                confidence="high" if page else "medium",
                language=language,
                profile_updates=changed,
                conversation_context=_remember_answer_context(
                    context,
                    answer=answer_text,
                    sources=sources,
                    degree=degree_interest or "bachelor",
                    recommendation_context=rec_context if page else None,
                    short_requested=short_requested or None,
                ),
            )

        if _is_specific_eligibility_query(query):
            context_program = str(context.get("last_active_program") or working_profile.intended_program or "").strip()
            match_query = query
            if context_program and _is_contextual_eligibility_follow_up(query):
                match_query = f"{query} {context_program}"
            programs = self.catalog.match_programs(match_query, language, working_profile.degree_interest)
            if programs:
                program_name = find_program_alias(match_query) or context_program or programs[0].specialization
                if not (_profile_has_score(working_profile) and working_profile.stream):
                    answer_text = _format_program_overview(programs, working_profile, language)
                    sources = _source_links_from_programs(programs, language)
                    return AnswerPayload(
                        answer=_shorten_answer(answer_text, language) if short_requested else answer_text,
                        sources=sources,
                        confidence="high",
                        language=language,
                        profile_updates=changed,
                        conversation_context=_remember_answer_context(
                            context,
                            answer=answer_text,
                            sources=sources,
                            topic="program_eligibility",
                            program=program_name,
                            degree=programs[0].degree_type,
                            short_requested=short_requested or None,
                        ),
                    )
                answer_text = _format_eligibility(programs, working_profile, language)
                sources = _source_links_from_programs(programs, language)
                return AnswerPayload(
                    answer=_shorten_answer(answer_text, language) if short_requested else answer_text,
                    sources=sources,
                    confidence="high",
                    language=language,
                    profile_updates=changed,
                    conversation_context=_remember_answer_context(
                        context,
                        answer=answer_text,
                        sources=sources,
                        topic="program_eligibility",
                        program=program_name,
                        degree=programs[0].degree_type,
                        short_requested=short_requested or None,
                    ),
                )

        if _is_reasoning_explanation_query(query):
            return AnswerPayload(
                answer=_format_reasoning_explanation(working_profile, language),
                sources=[],
                confidence="high",
                language=language,
                profile_updates=changed,
                conversation_context=context,
            )

        if _is_program_listing_query(query):
            degree_interest = _degree_scope_from_text(query) or working_profile.degree_interest
            programs = self.catalog.match_programs(query, language, degree_interest)
            if programs:
                recommendations = [(program, evaluate_program(program, working_profile)) for program in programs]
                page = recommendations[:RECOMMENDATION_PAGE_SIZE]
                answer_text = _format_recommendations(
                    page,
                    working_profile,
                    degree_interest or programs[0].degree_type,
                    language,
                    has_more=len(recommendations) > RECOMMENDATION_PAGE_SIZE,
                )
                sources = _source_links_from_programs(programs, language)
                rec_context = _recommendation_context(
                    degree_interest or programs[0].degree_type,
                    min(len(recommendations), RECOMMENDATION_PAGE_SIZE),
                    query_hint=query,
                )
                return AnswerPayload(
                    answer=_shorten_answer(answer_text, language) if short_requested else answer_text,
                    sources=sources,
                    confidence="high",
                    language=language,
                    profile_updates=changed,
                    conversation_context=_remember_answer_context(
                        context,
                        answer=answer_text,
                        sources=sources,
                        program=find_program_alias(query) or programs[0].specialization,
                        degree=degree_interest or programs[0].degree_type,
                        recommendation_context=rec_context if recommendations else None,
                        short_requested=short_requested or None,
                    ),
                )

        if _is_housing_query(query):
            retrieval_results = _housing_results(self.retriever.search(query, include_doc_types={"housing"}))
            confidence = self.retriever.confidence_for(retrieval_results)
            if not retrieval_results:
                answer_text = msg("no_info", language)
                return AnswerPayload(
                    answer=answer_text,
                    sources=[],
                    confidence="low",
                    language=language,
                    profile_updates=changed,
                    conversation_context=_remember_answer_context(context, answer=answer_text, topic="housing"),
                )
            grounded_facts = "\n\n".join(f"{result.title}\n{result.text}" for result in retrieval_results[:2])
            answer = self.llm_client.generate(
                query=query,
                language=language,
                profile_text="\n".join(profile_summary(working_profile, language)),
                grounded_facts=grounded_facts,
            ) or _extractive_summary(query, retrieval_results[:2], language)
            sources = _source_links_from_chunks(retrieval_results[:2])
            return AnswerPayload(
                answer=_shorten_answer(answer, language) if short_requested else answer,
                sources=sources,
                confidence=confidence,
                language=language,
                profile_updates=changed,
                conversation_context=_remember_answer_context(
                    context,
                    answer=answer,
                    sources=sources,
                    topic="housing",
                    short_requested=short_requested or None,
                ),
            )

        if _is_university_overview_query(query):
            retrieval_results = _overview_results(self.retriever.search(query, include_doc_types={"general"}))
            confidence = self.retriever.confidence_for(retrieval_results)
            if not retrieval_results:
                answer_text = msg("no_info", language)
                return AnswerPayload(
                    answer=answer_text,
                    sources=[],
                    confidence="low",
                    language=language,
                    profile_updates=changed,
                    conversation_context=_remember_answer_context(context, answer=answer_text, topic="university_overview"),
                )
            grounded_facts = "\n\n".join(f"{result.title}\n{result.text}" for result in retrieval_results[:2])
            answer = self.llm_client.generate(
                query=query,
                language=language,
                profile_text="\n".join(profile_summary(working_profile, language)),
                grounded_facts=grounded_facts,
            ) or _extractive_summary(query, retrieval_results[:2], language)
            sources = _source_links_from_chunks(retrieval_results[:2])
            return AnswerPayload(
                answer=_shorten_answer(answer, language) if short_requested else answer,
                sources=sources,
                confidence=confidence,
                language=language,
                profile_updates=changed,
                conversation_context=_remember_answer_context(
                    context,
                    answer=answer,
                    sources=sources,
                    topic="university_overview",
                    short_requested=short_requested or None,
                ),
            )

        if _is_scholarship_query(query):
            retrieval_results = _scholarship_results(self.retriever.search(query, include_doc_types={"scholarship", "general"}))
            confidence = self.retriever.confidence_for(retrieval_results)
            if not retrieval_results:
                answer_text = msg("no_info", language)
                return AnswerPayload(
                    answer=answer_text,
                    sources=[],
                    confidence="low",
                    language=language,
                    profile_updates=changed,
                    conversation_context=_remember_answer_context(context, answer=answer_text, topic="scholarship"),
                )
            grounded_facts = "\n\n".join(f"{result.title}\n{result.text}" for result in retrieval_results[:2])
            answer = self.llm_client.generate(
                query=query,
                language=language,
                profile_text="\n".join(profile_summary(working_profile, language)),
                grounded_facts=grounded_facts,
            ) or _extractive_summary(query, retrieval_results[:2], language)
            sources = _source_links_from_chunks(retrieval_results[:2])
            return AnswerPayload(
                answer=_shorten_answer(answer, language) if short_requested else answer,
                sources=sources,
                confidence=confidence,
                language=language,
                profile_updates=changed,
                conversation_context=_remember_answer_context(
                    context,
                    answer=answer,
                    sources=sources,
                    topic="scholarship",
                    short_requested=short_requested or None,
                ),
            )

        if _is_fee_query(query):
            fee_results = self.retriever.search(query, include_doc_types={"procedure"})
            fee_results = [
                result
                for result in fee_results
                if any(token in normalize_for_match(f"{result.source_path} {result.title} {result.text}") for token in FEE_KEYWORDS)
            ]
            if not fee_results:
                answer_text = msg("no_info", language)
                return AnswerPayload(
                    answer=answer_text,
                    sources=[],
                    confidence="low",
                    language=language,
                    profile_updates=changed,
                    conversation_context=_remember_answer_context(context, answer=answer_text, topic="fees"),
                )
            confidence = self.retriever.confidence_for(fee_results)
            answer = self.llm_client.generate(
                query=query,
                language=language,
                profile_text="\n".join(profile_summary(working_profile, language)),
                grounded_facts="\n\n".join(f"{result.title}\n{result.text}" for result in fee_results[:3]),
            ) or _extractive_summary(query, fee_results, language)
            sources = _source_links_from_chunks(fee_results)
            return AnswerPayload(
                answer=_shorten_answer(answer, language) if short_requested else answer,
                sources=sources,
                confidence=confidence,
                language=language,
                profile_updates=changed,
                conversation_context=_remember_answer_context(
                    context,
                    answer=answer,
                    sources=sources,
                    topic="fees",
                    short_requested=short_requested or None,
                ),
            )

        doc_filter = {"procedure", "admissions_policy"} if _is_documents_query(query) else None
        retrieval_results = self.retriever.search(query, include_doc_types=doc_filter)
        confidence = self.retriever.confidence_for(retrieval_results)
        if not retrieval_results:
            answer = msg("international_requirements_unclear", language) if working_profile.student_origin == "international" and _is_documents_query(query) else msg("no_info", language)
            return AnswerPayload(
                answer=answer,
                sources=[],
                confidence="low",
                language=language,
                profile_updates=changed,
                conversation_context=_remember_answer_context(
                    context,
                    answer=answer,
                    topic="documents" if _is_documents_query(query) else "general",
                ),
            )

        if working_profile.student_origin == "international" and _is_documents_query(query):
            evidence = normalize_for_match(" ".join(f"{item.title} {item.text}" for item in retrieval_results[:3]))
            if not any(token in evidence for token in ["international", "student from outside", "طالب دولي", "خارج فلسطين", "غير فلسطيني"]):
                answer = msg("international_requirements_unclear", language)
                sources = _source_links_from_chunks(retrieval_results[:2])
                return AnswerPayload(
                    answer=answer,
                    sources=sources,
                    confidence="medium",
                    language=language,
                    profile_updates=changed,
                    conversation_context=_remember_answer_context(context, answer=answer, sources=sources, topic="documents"),
                )

        if confidence == "low":
            answer = f"{msg('low_confidence', language)}\n{msg('no_info', language)}"
            sources = _source_links_from_chunks(retrieval_results)
            return AnswerPayload(
                answer=answer,
                sources=sources,
                confidence=confidence,
                language=language,
                profile_updates=changed,
                conversation_context=_remember_answer_context(
                    context,
                    answer=answer,
                    sources=sources,
                    topic="documents" if _is_documents_query(query) else "general",
                ),
            )

        profile_text = "\n".join(profile_summary(working_profile, language))
        grounded_facts = "\n\n".join(
            f"{result.title}\n{result.text}" for result in retrieval_results[:3]
        )
        llm_answer = self.llm_client.generate(
            query=query,
            language=language,
            profile_text=profile_text,
            grounded_facts=grounded_facts,
        )
        answer = llm_answer or _extractive_summary(query, retrieval_results, language)
        sources = _source_links_from_chunks(retrieval_results)
        return AnswerPayload(
            answer=_shorten_answer(answer, language) if short_requested else answer,
            sources=sources,
            confidence=confidence,
            language=language,
            profile_updates=changed,
            conversation_context=_remember_answer_context(
                context,
                answer=answer,
                sources=sources,
                topic="documents" if _is_documents_query(query) else "general",
                short_requested=short_requested or None,
            ),
        )
