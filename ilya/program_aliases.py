from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional, Sequence

from .i18n import normalize_for_match


PROGRAM_ALIASES: Dict[str, Sequence[str]] = {
    "Computer Science": (
        "computer science",
        "computer scince",
        "comp science",
        "cs",
        "علم حاسوب",
        "علوم الحاسوب",
    ),
    "Cybersecurity": (
        "cybersecurity",
        "cyber security",
        "cyber",
        "سايبر",
        "أمن سيبراني",
        "الامن السيبراني",
        "الأمن السيبراني",
    ),
    "Business Administration": (
        "business administration",
        "business",
        "ادارة اعمال",
        "إدارة أعمال",
        "إدارة الأعمال",
    ),
    "Dentistry": (
        "dentistry",
        "dental",
        "طب الأسنان",
        "طب اسنان",
    ),
    "Medicine": (
        "medicine",
        "human medicine",
        "طب بشري",
        "الطب البشري",
        "طب",
    ),
    "Pharmacy": (
        "pharmacy",
        "صيدلة",
        "الصيدلة",
    ),
    "Law": (
        "law",
        "حقوق",
        "القانون",
    ),
    "Emergency Technician": (
        "emergency technician",
        "paramedic",
        "emergency and ambulance",
        "اسعاف وطوارئ",
        "إسعاف وطوارئ",
        "الإسعاف والطوارئ",
    ),
}

DEGREE_ALIASES: Dict[str, Sequence[str]] = {
    "diploma": ("diploma", "diplomas", "دبلوم", "الدبلوم", "الدبلومات"),
    "bachelor": ("bachelor", "bachelors", "bachelor's", "بكالوريوس", "البكالوريوس"),
}


def _all_aliases(include_degrees: bool = False) -> Iterable[tuple[str, str]]:
    for canonical, aliases in PROGRAM_ALIASES.items():
        for alias in aliases:
            yield canonical, alias
    if include_degrees:
        for canonical, aliases in DEGREE_ALIASES.items():
            for alias in aliases:
                yield canonical, alias


def _contains_alias(normalized_text: str, normalized_alias: str) -> bool:
    if not normalized_text or not normalized_alias:
        return False
    return bool(re.search(rf"(^|\s){re.escape(normalized_alias)}($|\s)", normalized_text))


def find_program_alias(text: str, *, include_degrees: bool = False) -> Optional[str]:
    normalized = normalize_for_match(text)
    matches: List[tuple[int, str]] = []
    for canonical, alias in _all_aliases(include_degrees=include_degrees):
        alias_norm = normalize_for_match(alias)
        if _contains_alias(normalized, alias_norm):
            matches.append((len(alias_norm), canonical))
    if not matches:
        return None
    matches.sort(reverse=True)
    return matches[0][1]


def aliases_for(canonical: str) -> Sequence[str]:
    return PROGRAM_ALIASES.get(canonical, DEGREE_ALIASES.get(canonical, ()))


def expand_program_aliases(text: str) -> str:
    canonical = find_program_alias(text, include_degrees=True)
    if not canonical:
        return text
    aliases = " ".join(aliases_for(canonical))
    return f"{text} {canonical} {aliases}".strip()


def strip_program_alias_phrases(text: str, *, canonicals: Optional[set[str]] = None) -> str:
    stripped = text or ""
    for canonical, alias in _all_aliases(include_degrees=False):
        if canonicals and canonical not in canonicals:
            continue
        stripped = re.sub(re.escape(alias), " ", stripped, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", stripped).strip()
