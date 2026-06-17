from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from .i18n import detect_language, display_stream, normalize_stream, tokenize
from .models import StudentProfile
from .program_aliases import find_program_alias, strip_program_alias_phrases


PERCENT_RE = re.compile(r"(?<!\d)(\d{2,3}(?:\.\d)?)\s*%?")
QUESTION_HINTS = [
    "what",
    "which",
    "how",
    "can",
    "do",
    "does",
    "is",
    "are",
    "هل",
    "كيف",
    "ماذا",
    "شو",
    "ايش",
]

CERTIFICATE_PATTERNS = {
    "tawjihi": [r"\btawjihi\b", r"التوجيهي", r"الثانوية العامة"],
    "bagrut": [r"\bbagrut\b", r"البجروت"],
    "ib": [r"\bib\b", r"البكالوريا الدولية"],
    "igcse": [r"\bigcse\b", r"\bgce\b", r"الثانوية العامة البريطانية"],
    "sat_ap": [r"\bsat\b", r"\bap\b", r"\bclep\b"],
}

LANGUAGE_PATTERNS = {
    "ar": [r"answer in arabic", r"speak arabic", r"بالعربي", r"بالعربية", r"جاوبني عربي"],
    "en": [r"answer in english", r"speak english", r"بالانجليزي", r"بالإنجليزية", r"جاوبني انجليزي"],
}

ORIGIN_PATTERNS = {
    "international": [r"\binternational\b", r"من خارج فلسطين", r"طالب دولي", r"غير فلسطيني"],
    "local": [r"\blocal\b", r"من فلسطين", r"داخل فلسطين", r"مقيم"],
}

DEGREE_PATTERNS = {
    "bachelor": [r"\bbachelor", r"بكالوريوس"],
    "diploma": [r"\bdiploma", r"دبلوم"],
}

INTENTED_STUDY_PATTERNS = [
    r"(?:i want to study|i want|i plan to study|i'm interested in)\s+([a-z][a-z&/\-\s]{2,60})",
    r"(?:بدي أدرس|حابب أدرس|حابه أدرس|أريد دراسة|ناوي أدرس|مهتم(?:ة)? في)\s+([^\n\r\.\،]{2,60})",
]


def looks_like_question(text: str) -> bool:
    stripped = (text or "").strip()
    if not stripped:
        return False
    if "?" in stripped or "؟" in stripped:
        return True
    lower = stripped.lower()
    if any(lower.startswith(prefix) for prefix in QUESTION_HINTS):
        return True
    return any(
        marker in lower
        for marker in [
            " what ",
            " which ",
            " how ",
            " can ",
            " do ",
            " does ",
            " is ",
            " are ",
            " ماذا ",
            " كيف ",
            " هل ",
            " شو ",
            " ايش ",
        ]
    )


def _extract_score(text: str) -> Optional[float]:
    if not text:
        return None
    for match in PERCENT_RE.finditer(text):
        value = float(match.group(1))
        if 40 <= value <= 100:
            return value
    return None


def _clean_name(candidate: str) -> Optional[str]:
    value = (candidate or "").strip()
    value = re.split(
        r"\b(?:and|i got|got|my score|my average|my tawjihi|from|stream|branch|track|path|can i|what can)\b",
        value,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip()
    lower = value.lower()
    if not value:
        return None
    if normalize_stream(value):
        return None
    if find_program_alias(value, include_degrees=True):
        return None
    if lower in {
        "from",
        "scientific",
        "literary",
        "commercial",
        "industrial",
        "agricultural",
        "international",
        "international student",
        "student",
        "من",
    }:
        return None
    if any(
        token in lower
        for token in [
            "stream",
            "branch",
            "track",
            "path",
            "score",
            "average",
            "tawjihi",
            "student",
            "certificate",
        ]
    ):
        return None
    if any(lower.startswith(prefix) for prefix in ["from ", "an ", "a ", "the "]):
        return None
    return value


def _extract_name(text: str) -> Optional[str]:
    patterns = [
        r"\bmy name is\s+([A-Za-z][A-Za-z'\-\s]{1,40})",
        r"\bi am\s+(?!from\b|an\b|a\b|the\b)([A-Za-z][A-Za-z'\-]*(?:\s+[A-Za-z][A-Za-z'\-]*){0,2})\b",
        r"\bi'm\s+(?!from\b|an\b|a\b|the\b)([A-Za-z][A-Za-z'\-]*(?:\s+[A-Za-z][A-Za-z'\-]*){0,2})\b",
        r"(?:اسمي|أنا)\s+(?!من\b)([^\s،\.]{2,30})",
    ]
    for pattern in patterns:
        match = re.search(pattern, text or "", re.IGNORECASE)
        if match:
            candidate = _clean_name(match.group(1))
            if candidate:
                return candidate
    return None


def _extract_language_preference(text: str) -> Optional[str]:
    for lang, patterns in LANGUAGE_PATTERNS.items():
        for pattern in patterns:
            if re.search(pattern, text or "", re.IGNORECASE):
                return lang
    return None


def _extract_student_origin(text: str) -> Optional[str]:
    for origin, patterns in ORIGIN_PATTERNS.items():
        for pattern in patterns:
            if re.search(pattern, text or "", re.IGNORECASE):
                return origin
    return None


def _extract_degree_interest(text: str) -> Optional[str]:
    for degree, patterns in DEGREE_PATTERNS.items():
        for pattern in patterns:
            if re.search(pattern, text or "", re.IGNORECASE):
                return degree
    return None


def _extract_certificate_type(text: str) -> Optional[str]:
    for certificate, patterns in CERTIFICATE_PATTERNS.items():
        for pattern in patterns:
            if re.search(pattern, text or "", re.IGNORECASE):
                return certificate
    return None


def _extract_stream(text: str) -> Optional[str]:
    if not text:
        return None
    stream_text = strip_program_alias_phrases(text, canonicals={"Computer Science"})
    patterns = [
        r"(?:from|my)\s+(?:the\s+)?([a-zA-Z\-\s']{3,40}?)\s+(?:stream|branch|track|path)",
        r"(?:in)\s+(?:the\s+)?([a-zA-Z\-\s']{3,40}?)\s+(?:stream|branch|track|path)",
        r"(?:الفرع|المسار|التخصص المدرسي)\s+([^\s،\.]{2,30})",
        r"(?:أنا من|مساري|فرعي)\s+([^\s،\.]{2,30})",
    ]
    for pattern in patterns:
        for match in re.finditer(pattern, stream_text or "", re.IGNORECASE):
            stream = normalize_stream(match.group(1))
            if stream:
                return stream

    if find_program_alias(text) == "Computer Science" and not normalize_stream(stream_text):
        return None

    if re.search(r"stream|branch|track|path|الفرع|المسار|التخصص المدرسي", text or "", re.IGNORECASE):
        stream = normalize_stream(text)
        if stream:
            return stream

    if len(tokenize(stream_text)) <= 6:
        stream = normalize_stream(stream_text)
        if stream:
            return stream
    return None


def _extract_intended_study(text: str) -> Dict[str, str]:
    updates: Dict[str, str] = {}
    for pattern in INTENTED_STUDY_PATTERNS:
        match = re.search(pattern, text or "", re.IGNORECASE)
        if match:
            raw = match.group(1).strip(" .،")
            if raw:
                updates["intended_program"] = raw
                updates["intended_faculty"] = raw
            break
    return updates


def extract_profile_updates(text: str, current_profile: Optional[StudentProfile] = None) -> Dict[str, Any]:
    updates: Dict[str, Any] = {}
    if not text:
        return updates

    detected_lang = detect_language(text)
    explicit_language = _extract_language_preference(text)
    if explicit_language:
        updates["language_preference"] = explicit_language

    name = _extract_name(text)
    if name:
        updates["name"] = name

    score = _extract_score(text)
    if score is not None:
        if re.search(r"tawjihi|التوجيهي|الثانوية العامة", text, re.IGNORECASE):
            updates["tawjihi_score"] = score
            updates["high_school_average"] = score
        elif re.search(r"average|grade|mark|score|معدل|علامتي|درجتي", text, re.IGNORECASE):
            updates["high_school_average"] = score
        elif len(tokenize(text)) <= 3:
            updates["high_school_average"] = score
            if not current_profile or current_profile.certificate_type in (None, "tawjihi"):
                updates["tawjihi_score"] = score

    if score is not None:
        certificate_hint = _extract_certificate_type(text)
        updates["high_school_average"] = score
        if certificate_hint in (None, "tawjihi") and (
            not current_profile or current_profile.certificate_type in (None, "tawjihi")
        ):
            updates["tawjihi_score"] = score

    stream = _extract_stream(text)
    if stream:
        updates["stream"] = stream
        updates["stream_label"] = display_stream(stream, updates.get("language_preference") or detected_lang)

    certificate_type = _extract_certificate_type(text)
    if certificate_type:
        updates["certificate_type"] = certificate_type

    student_origin = _extract_student_origin(text)
    if student_origin:
        updates["student_origin"] = student_origin

    degree_interest = _extract_degree_interest(text)
    if degree_interest:
        updates["degree_interest"] = degree_interest

    updates.update(_extract_intended_study(text))
    program_alias = find_program_alias(text)
    if program_alias:
        updates["intended_program"] = program_alias
        if updates.get("intended_faculty"):
            updates["intended_faculty"] = program_alias
    return {key: value for key, value in updates.items() if value not in (None, "")}


def profile_summary(profile: StudentProfile, lang: str) -> List[str]:
    items: List[str] = []
    if profile.name:
        items.append(f"Name: {profile.name}" if lang == "en" else f"الاسم: {profile.name}")
    score = profile.tawjihi_score or profile.high_school_average
    if score is not None:
        label = "Tawjihi score" if lang == "en" else "معدل التوجيهي"
        items.append(f"{label}: {score:g}%")
    if profile.stream:
        label = "Stream" if lang == "en" else "الفرع"
        items.append(f"{label}: {display_stream(profile.stream, lang)}")
    if profile.degree_interest:
        label = "Degree interest" if lang == "en" else "نوع الدراسة"
        value = "Bachelor" if profile.degree_interest == "bachelor" else "Diploma"
        if lang == "ar":
            value = "بكالوريوس" if profile.degree_interest == "bachelor" else "دبلوم"
        items.append(f"{label}: {value}")
    return items
