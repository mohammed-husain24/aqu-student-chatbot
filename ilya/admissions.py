from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .config import AppConfig
from .i18n import display_stream, normalize_for_match, normalize_stream_list
from .models import ProgramEntry, StudentProfile
from .program_aliases import expand_program_aliases


ENGLISH_CAMPUSES = {
    "abu dis",
    "beit hanina",
    "al-bireh",
    "hind al-husseini",
    "sheikh jarrah",
    "old city",
    "ramallah",
}

ARABIC_CAMPUS_HINTS = ["حرم", "أبوديس", "بيت حنينا", "البيرة", "هند الحسيني", "الشيخ جراح"]
CONDITION_MARKERS = ["provided", "minimum gpa", "note:", "بشرط", "ملاحظة", "يشترط", "لا يقل", "على أن"]
PERCENT_RE = re.compile(r"(?<!\d)(\d{2,3}(?:\.\d)?)\s*%?")
TERM_RE = re.compile(r"(?:\d{4}/\d{4}).{0,30}", re.IGNORECASE)
PASS_MINIMUM_MARKERS = ["pass", "successful", "ناجح", "Ù†Ø§Ø¬Ø­"]
LATEST_ANNOUNCEMENT_MARKERS = ["latest announcements", "أحدث الإعلانات", "Ø£Ø­Ø¯Ø« Ø§Ù„Ø¥Ø¹Ù„Ø§Ù†Ø§Øª"]
QUERY_STOPWORDS = {
    "can",
    "could",
    "should",
    "would",
    "tell",
    "show",
    "give",
    "list",
    "about",
    "please",
    "me",
    "i",
    "in",
    "to",
    "what",
    "which",
    "how",
    "where",
    "when",
    "study",
    "join",
    "enter",
    "apply",
    "application",
    "admission",
    "major",
    "program",
    "programs",
    "university",
    "score",
    "marks",
    "based",
    "using",
    "with",
    "your",
    "my",
    "the",
    "for",
    "and",
    "هل",
    "أستطيع",
    "اقدر",
    "أقدر",
    "أدرس",
    "ادرس",
    "اعطيني",
    "اعطني",
    "خيارات",
    "عن",
    "في",
    "بدي",
    "أريد",
    "الجامعة",
    "معدل",
    "علامة",
    "التخصص",
    "تخصص",
    "البرامج",
}


def _extract_url_from_text(text: str) -> Optional[str]:
    match = re.search(r"\bURL:\s*(https?://\S+)", text or "")
    return match.group(1) if match else None


def _clean_line(line: str) -> str:
    return re.sub(r"\s+", " ", (line or "").strip())


def _identity_text(text: str) -> str:
    normalized = normalize_for_match(text)
    for prefix in ["diploma ", "دبلوم ", "Ø¯Ø¨Ù„ÙˆÙ… "]:
        if normalized.startswith(prefix):
            normalized = normalized[len(prefix) :].strip()
    replacements = {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ى": "ي",
        "ة": "ه",
    }
    for old, new in replacements.items():
        normalized = normalized.replace(old, new)
    return normalized


def _is_campus(line: str, language: str) -> bool:
    cleaned = normalize_for_match(line)
    if language == "en":
        if cleaned in ENGLISH_CAMPUSES:
            return True
        return len(cleaned.split()) <= 4 and "campus" in cleaned
    return any(normalize_for_match(hint) in cleaned for hint in ARABIC_CAMPUS_HINTS)


def _extract_term(lines: Sequence[str]) -> Optional[str]:
    for line in lines[:8]:
        match = TERM_RE.search(line)
        if match:
            return match.group(0).strip()
    return None


def _extract_percentage(line: str) -> Optional[float]:
    match = PERCENT_RE.search(line or "")
    if not match:
        return None
    value = float(match.group(1))
    if 40 <= value <= 100:
        return value
    return None


def _is_pass_minimum(line: str) -> bool:
    normalized = normalize_for_match(line)
    return any(normalize_for_match(marker) in normalized for marker in PASS_MINIMUM_MARKERS)


def _is_latest_announcement_line(line: str) -> bool:
    normalized = normalize_for_match(line)
    return any(normalize_for_match(marker) in normalized for marker in LATEST_ANNOUNCEMENT_MARKERS)


def _split_program_details(lines: Sequence[str]) -> Tuple[str, str]:
    specialization_lines: List[str] = []
    condition_lines: List[str] = []
    for line in lines:
        if any(marker in line.lower() for marker in CONDITION_MARKERS):
            condition_lines.append(line)
        else:
            specialization_lines.append(line)
    return " ".join(specialization_lines).strip(), " ".join(condition_lines).strip()


def _program_degree_type(rel_path: str) -> Optional[str]:
    lowered = rel_path.lower()
    if "diploma" in lowered:
        return "diploma"
    if "bachelor" in lowered:
        return "bachelor"
    return None


def _program_group_name(rel_path: str, language: str) -> str:
    lowered = rel_path.lower()
    if "diploma" in lowered:
        return "Diploma" if language == "en" else "دبلوم"
    return "Bachelor" if language == "en" else "بكالوريوس"


class AdmissionsCatalog:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.programs: List[ProgramEntry] = []
        self._load()

    def _load(self) -> None:
        seen = set()

        def add_programs(programs: List[ProgramEntry]) -> None:
            for program in programs:
                key = (
                    program.degree_type,
                    program.language,
                    _identity_text(program.faculty),
                    _identity_text(program.specialization),
                )
                if key in seen:
                    continue
                seen.add(key)
                self.programs.append(program)

        for path in sorted(self.config.data_dir.rglob("*offered-programs*.txt")):
            degree_type = _program_degree_type(str(path))
            if degree_type not in {"bachelor", "diploma"}:
                continue
            raw_text = path.read_text(encoding="utf-8", errors="ignore")
            add_programs(self._parse_program_file(path, raw_text, degree_type))

        for path in sorted(self.config.data_dir.rglob("*admission-fees-for-diploma*.txt")):
            raw_text = path.read_text(encoding="utf-8", errors="ignore")
            add_programs(self._parse_diploma_fee_file(path, raw_text))

    def _parse_diploma_fee_file(self, path: Path, raw_text: str) -> List[ProgramEntry]:
        lines = [_clean_line(line) for line in raw_text.splitlines() if _clean_line(line)]
        if not lines:
            return []
        language = "ar" if "ar_" in path.name else "en"
        source_url = _extract_url_from_text(raw_text)
        academic_term = _extract_term(lines)
        records: List[ProgramEntry] = []
        for line in lines:
            normalized = normalize_for_match(line)
            if not (
                normalized.startswith("diploma ")
                or normalized.startswith("دبلوم ")
                or normalized.startswith("Ø¯Ø¨Ù„ÙˆÙ… ")
            ):
                continue
            if any(token in normalized for token in ["fees", "رسوم", "Ø±Ø³ÙˆÙ…", "programs", "Ø¨Ø±Ø§Ù…Ø¬"]):
                continue
            if len(normalized.split()) < 2:
                continue
            faculty = "Al-Quds Professional College" if language == "en" else "كلية القدس المهنية"
            records.append(
                ProgramEntry(
                    degree_type="diploma",
                    campus="",
                    faculty=faculty,
                    specialization=line,
                    minimum_average=None,
                    accepted_streams=[],
                    raw_stream_text="",
                    special_conditions="",
                    source_path=str(path.relative_to(self.config.data_dir)).replace("\\", "/"),
                    source_url=source_url,
                    academic_term=academic_term,
                    language=language,
                    aliases=[faculty, line],
                    catalog_group=_program_group_name(str(path), language),
                )
            )
        return records

    def _parse_program_file(self, path: Path, raw_text: str, degree_type: str) -> List[ProgramEntry]:
        lines = [_clean_line(line) for line in raw_text.splitlines() if _clean_line(line)]
        if not lines:
            return []

        language = "ar" if "ar_" in path.name or any("الحد الأدنى" in line for line in lines[:20]) else "en"
        source_url = _extract_url_from_text(raw_text)
        academic_term = _extract_term(lines)

        header_idx = 0
        for idx, line in enumerate(lines):
            if language == "en" and "Minimum High School Average" in line:
                header_idx = idx + 2
                break
            if language == "ar" and "الحد الأدنى لمعدل الثانوية العامة" in line:
                header_idx = idx + 2
                break

        if degree_type == "diploma" and language == "ar":
            diploma_records = self._parse_arabic_diploma_table(
                path=path,
                lines=lines,
                source_url=source_url,
                academic_term=academic_term,
                header_idx=header_idx,
            )
            if diploma_records:
                return diploma_records

        records: List[ProgramEntry] = []
        buffer: List[str] = []
        idx = header_idx
        while idx < len(lines):
            line = lines[idx]
            if not buffer and not _is_campus(line, language):
                idx += 1
                continue
            buffer.append(line)
            minimum = _extract_percentage(line)
            if minimum is None:
                idx += 1
                continue

            stream_parts: List[str] = []
            lookahead = idx + 1
            while lookahead < len(lines):
                candidate = lines[lookahead]
                if _is_campus(candidate, language):
                    break
                stream_parts.append(candidate)
                if len(stream_parts) >= 3:
                    lookahead += 1
                    break
                lookahead += 1

            if len(buffer) >= 3 and stream_parts:
                campus = buffer[0]
                faculty = buffer[1]
                specialization, special_conditions = _split_program_details(buffer[2:-1])
                raw_stream_text = " ".join(stream_parts).strip()
                accepted_streams = normalize_stream_list(stream_parts)
                if not specialization:
                    specialization = buffer[2]
                records.append(
                    ProgramEntry(
                        degree_type=degree_type,
                        campus=campus,
                        faculty=faculty,
                        specialization=specialization,
                        minimum_average=minimum,
                        accepted_streams=accepted_streams,
                        raw_stream_text=raw_stream_text,
                        special_conditions=special_conditions,
                        source_path=str(path.relative_to(self.config.data_dir)).replace("\\", "/"),
                        source_url=source_url,
                        academic_term=academic_term,
                        language=language,
                        aliases=[
                            faculty,
                            specialization,
                            faculty.replace("Faculty of ", "").replace("College of ", ""),
                        ],
                        catalog_group=_program_group_name(str(path), language),
                    )
                )

            buffer = []
            idx = lookahead
            continue
        return records

    def _parse_arabic_diploma_table(
        self,
        *,
        path: Path,
        lines: Sequence[str],
        source_url: Optional[str],
        academic_term: Optional[str],
        header_idx: int,
    ) -> List[ProgramEntry]:
        records: List[ProgramEntry] = []
        idx = max(header_idx, 0)
        while idx + 4 < len(lines):
            faculty, specialization, minimum_text, stream_text, campus = lines[idx : idx + 5]
            if _is_latest_announcement_line(faculty):
                break
            if not faculty or not specialization:
                idx += 1
                continue

            minimum = _extract_percentage(minimum_text)
            if minimum is None and not _is_pass_minimum(minimum_text):
                idx += 1
                continue

            records.append(
                ProgramEntry(
                    degree_type="diploma",
                    campus=campus,
                    faculty=faculty,
                    specialization=specialization,
                    minimum_average=minimum,
                    accepted_streams=normalize_stream_list([stream_text]),
                    raw_stream_text=stream_text,
                    special_conditions="" if minimum is not None else minimum_text,
                    source_path=str(path.relative_to(self.config.data_dir)).replace("\\", "/"),
                    source_url=source_url,
                    academic_term=academic_term,
                    language="ar",
                    aliases=[faculty, specialization],
                    catalog_group=_program_group_name(str(path), "ar"),
                )
            )
            idx += 5
        return records

    def programs_for_language(self, language: str, degree_type: Optional[str] = None) -> List[ProgramEntry]:
        programs = [program for program in self.programs if program.language == language]
        if degree_type:
            programs = [program for program in programs if program.degree_type == degree_type]
        return programs

    def match_programs(self, query: str, language: str, degree_type: Optional[str] = None, limit: int = 5) -> List[ProgramEntry]:
        normalized_query = normalize_for_match(expand_program_aliases(query))
        tokens = [
            token
            for token in normalized_query.split()
            if len(token) > 1 and token not in QUERY_STOPWORDS
        ]
        scoped = self.programs_for_language(language, degree_type)
        scored = self._score_programs(tokens, normalized_query, scoped)
        if not scored:
            fallback_pool = self.programs
            if degree_type:
                fallback_pool = [program for program in fallback_pool if program.degree_type == degree_type]
            scored = self._score_programs(tokens, normalized_query, fallback_pool)
        scored.sort(key=lambda item: item[0], reverse=True)
        if not scored:
            return []
        top_score = scored[0][0]
        threshold = max(0.5, top_score - 0.2)
        return [program for score, program in scored if score >= threshold][:limit]

    def _score_programs(
        self,
        tokens: List[str],
        normalized_query: str,
        programs: List[ProgramEntry],
    ) -> List[Tuple[float, ProgramEntry]]:
        scored: List[Tuple[float, ProgramEntry]] = []
        if not tokens:
            return scored
        for program in programs:
            searchable = normalize_for_match(program.searchable_text())
            matches = sum(1 for token in tokens if token in searchable)
            if not matches:
                continue
            score = matches / max(len(tokens), 1)
            if normalize_for_match(program.specialization) in normalized_query:
                score += 0.3
            if normalize_for_match(program.faculty) in normalized_query:
                score += 0.15
            faculty_short = normalize_for_match(
                program.faculty.replace("Faculty of ", "")
                .replace("College of ", "")
                .replace("كلية ", "")
                .replace("معهد ", "")
            )
            if faculty_short and re.search(rf"(^|\s){re.escape(faculty_short)}($|\s)", normalized_query):
                score += 0.25
            scored.append((score, program))
        return scored

    def recommend_programs(
        self,
        profile: StudentProfile,
        language: str,
        degree_type: str,
        limit: int = 10,
    ) -> List[Tuple[ProgramEntry, Dict[str, Optional[bool]]]]:
        results: List[Tuple[ProgramEntry, Dict[str, Optional[bool]]]] = []
        score = profile.tawjihi_score or profile.high_school_average
        for program in self.programs_for_language(language, degree_type):
            evaluation = evaluate_program(program, profile)
            if score is not None and program.minimum_average is None and not program.special_conditions:
                continue
            if profile.stream and not program.accepted_streams:
                continue
            if score is not None and evaluation["score_ok"] is False:
                continue
            if profile.stream and evaluation["stream_ok"] is False:
                continue
            results.append((program, evaluation))
        results.sort(
            key=lambda item: (
                0 if item[1]["score_ok"] is False else 1,
                item[0].minimum_average or 0,
            ),
            reverse=True,
        )
        return results[:limit]


def evaluate_program(program: ProgramEntry, profile: StudentProfile) -> Dict[str, Optional[bool]]:
    score = profile.tawjihi_score or profile.high_school_average
    stream = profile.stream
    score_ok: Optional[bool] = None
    stream_ok: Optional[bool] = None

    if score is not None and program.minimum_average is not None:
        score_ok = score >= program.minimum_average

    if stream:
        if not program.accepted_streams:
            stream_ok = None
        elif "all_branches" in program.accepted_streams:
            stream_ok = True
        else:
            stream_ok = stream in program.accepted_streams

    eligible = None
    if score_ok is not None and stream_ok is not None:
        eligible = score_ok and stream_ok

    return {
        "score_ok": score_ok,
        "stream_ok": stream_ok,
        "eligible": eligible,
    }


def format_streams(program: ProgramEntry, language: str) -> str:
    if not program.accepted_streams:
        return program.raw_stream_text or ("Not clearly specified" if language == "en" else "غير موضح بشكل صريح")
    return ", ".join(display_stream(stream, language) or stream for stream in program.accepted_streams)
