from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CASES_PATH = HERE / "conversation_cases.json"
TRANSCRIPTS_PATH = HERE / "conversation_transcripts.md"
SUMMARY_PATH = HERE / "conversation_eval_summary.md"
TOP_FAILURES_PATH = HERE / "top_failures.md"
STATISTICS_PATH = HERE / "conversation_statistics.md"

POSITIVE_FLAGS = {
    "topic_continuity_ok",
    "profile_memory_ok",
    "intended_program_saved_ok",
    "stream_saved_correctly",
    "score_saved_correctly",
    "score_applied_to_correct_program",
    "correction_handled_correctly",
    "language_switch_handled",
    "source_category_correct",
    "answer_is_concise_enough",
    "answer_is_student_friendly",
    "contradiction_detected",
}


def configure_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def configure_environment() -> None:
    cache_dir = ROOT / ".cache" / "conversation_eval"
    os.environ.setdefault("ILYA_CACHE_DIR", str(cache_dir))
    os.environ.setdefault("ILYA_INDEX_DIR", str(cache_dir / "index"))
    os.environ.setdefault("ILYA_SESSION_DIR", str(cache_dir / "sessions"))
    os.environ.setdefault("ILYA_DATA_DIR", str(ROOT / "data"))
    os.environ.setdefault("ILYA_SESSION_BACKEND", "cookie")

    # Keep the suite deterministic by default. Set these to "1" only when you
    # intentionally want hosted LLM writing or embedding-backed retrieval.
    if os.getenv("ILYA_CONV_EVAL_USE_LLM", "").strip().lower() not in {"1", "true", "yes", "on"}:
        os.environ.setdefault("ILYA_LLM_PROVIDER", "none")
    if os.getenv("ILYA_CONV_EVAL_USE_EMBEDDINGS", "").strip().lower() not in {"1", "true", "yes", "on"}:
        os.environ.setdefault("ILYA_EMBEDDINGS_ENABLED", "0")


def normalize(value: str) -> str:
    return re.sub(r"\s+", " ", (value or "").strip().lower())


def has_arabic(value: str) -> bool:
    return bool(re.search(r"[\u0600-\u06ff]", value or ""))


def load_cases() -> List[Dict[str, Any]]:
    with CASES_PATH.open("r", encoding="utf-8") as handle:
        cases = json.load(handle)
    if not isinstance(cases, list):
        raise ValueError("conversation_cases.json must contain a list of scenarios")
    seen_ids: set[str] = set()
    for case in cases:
        if "id" not in case or "messages" not in case:
            raise ValueError(f"Invalid case: {case}")
        if case["id"] in seen_ids:
            raise ValueError(f"Duplicate scenario id: {case['id']}")
        seen_ids.add(case["id"])
        if not 5 <= len(case["messages"]) <= 10:
            raise ValueError(f"Scenario {case['id']} must contain 5-10 turns")
    return cases


def source_to_dict(source: Any) -> Dict[str, str]:
    if hasattr(source, "to_dict"):
        return source.to_dict()
    if hasattr(source, "__dict__"):
        return dict(source.__dict__)
    return {"label": str(source), "href": "", "source_path": "", "title": ""}


def source_line(sources: Iterable[Dict[str, str]]) -> str:
    labels = []
    for source in sources:
        label = source.get("label") or source.get("title") or source.get("source_path") or source.get("href")
        if label:
            labels.append(label)
    return ", ".join(labels) if labels else "None"


def compact_dict(value: Any) -> str:
    if not value:
        return "{}"
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def process_turn(assistant: Any, state: Any, question: str) -> Dict[str, Any]:
    from ilya.models import StudentProfile

    profile = StudentProfile.from_dict(state.student_profile)
    answer = assistant.respond(
        query=question,
        profile=profile,
        ui_language=state.ui_language or "en",
        pending_clarification=state.pending_clarification,
        conversation_context=state.conversation_context,
    )
    profile.merge(answer.profile_updates)
    state.student_profile = profile.to_dict()
    state.ui_language = answer.language
    state.pending_clarification = answer.pending_clarification or {}
    if answer.conversation_context is not None:
        state.conversation_context = answer.conversation_context

    return {
        "user": question,
        "assistant_answer": answer.answer,
        "confidence": answer.confidence,
        "language": answer.language,
        "needs_clarification": answer.needs_clarification,
        "sources": [source_to_dict(source) for source in answer.sources],
        "profile_updates": answer.profile_updates,
        "student_profile_after_turn": dict(state.student_profile),
        "pending_clarification": dict(state.pending_clarification),
        "conversation_context": dict(state.conversation_context),
    }


def run_scenario(assistant: Any, case: Dict[str, Any]) -> Dict[str, Any]:
    from ilya.session_store import SessionState

    state = SessionState.empty()
    state.ui_language = case.get("start_language", case.get("language", "en"))
    turns: List[Dict[str, Any]] = []
    errors: List[str] = []
    for message in case["messages"]:
        try:
            turns.append(process_turn(assistant, state, message))
        except Exception as exc:  # pragma: no cover - diagnostic path
            error = f"{type(exc).__name__}: {exc}"
            errors.append(error)
            turns.append(
                {
                    "user": message,
                    "assistant_answer": f"[ERROR] {error}",
                    "confidence": "error",
                    "language": state.ui_language,
                    "needs_clarification": False,
                    "sources": [],
                    "profile_updates": {},
                    "student_profile_after_turn": dict(state.student_profile),
                    "pending_clarification": dict(state.pending_clarification),
                    "conversation_context": dict(state.conversation_context),
                }
            )
    flags = evaluate_flags(case, turns, errors)
    return {"case": case, "turns": turns, "flags": flags, "errors": errors}


def final_profile(turns: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if not turns:
        return {}
    return turns[-1].get("student_profile_after_turn", {}) or {}


def any_answer_contains(turns: Sequence[Dict[str, Any]], terms: Iterable[str]) -> bool:
    haystack = normalize("\n".join(turn["assistant_answer"] for turn in turns))
    return any(normalize(term) in haystack for term in terms)


def sources_text(turns: Sequence[Dict[str, Any]]) -> str:
    return normalize(
        "\n".join(
            " ".join(
                [
                    source.get("label", ""),
                    source.get("title", ""),
                    source.get("source_path", ""),
                    source.get("href", ""),
                ]
            )
            for turn in turns
            for source in turn.get("sources", [])
        )
    )


def any_source_matches(turns: Sequence[Dict[str, Any]], patterns: Iterable[str]) -> bool:
    haystack = sources_text(turns)
    return any(normalize(pattern) in haystack for pattern in patterns)


def expected_profile_ok(profile: Dict[str, Any], expected: Dict[str, Any], key: str) -> Optional[bool]:
    if key not in expected:
        return None
    actual = profile.get(key)
    wanted = expected[key]
    if isinstance(wanted, (int, float)):
        try:
            return float(actual) == float(wanted)
        except Exception:
            return False
    return normalize(str(actual or "")) == normalize(str(wanted))


def flag(value: Optional[bool], *, review: bool = False) -> str:
    if review:
        return "review"
    if value is None:
        return "n/a"
    return "yes" if value else "no"


def fact_like_query(text: str) -> bool:
    normalized = normalize(text)
    fact_tokens = [
        "scholar",
        "housing",
        "library",
        "calendar",
        "exchange",
        "abroad",
        "fees",
        "documents",
        "admission",
        "registration",
        "source",
        "منح",
        "سكن",
        "مكتبة",
        "تقويم",
        "تبادل",
        "رسوم",
        "أوراق",
        "وثائق",
        "قبول",
        "تسجيل",
        "مصدر",
    ]
    return any(token in normalized for token in fact_tokens)


def answer_is_long(answer: str) -> bool:
    lines = [line for line in (answer or "").splitlines() if line.strip()]
    return len(answer or "") > 1700 or len(lines) > 14


def answer_is_too_short_generic(turn: Dict[str, Any]) -> bool:
    answer = (turn.get("assistant_answer") or "").strip()
    user = normalize(turn.get("user") or "")
    if not answer or "[error]" in normalize(answer):
        return True
    if "saved" in normalize(answer) or "تم حفظ" in answer:
        return False
    if len(answer) >= 90:
        return False
    return "?" in turn.get("user", "") or any(
        token in user for token in ["what", "can", "tell", "how", "شو", "هل", "كيف", "وين"]
    )


def noisy_source_detected(turns: Sequence[Dict[str, Any]]) -> bool:
    return any_source_matches(turns, ["academic-staff", "news", "announcements", "master", "doctoral", "phd"])


def check_language_switch(turns: Sequence[Dict[str, Any]]) -> Optional[bool]:
    saw_switch = False
    for turn in turns:
        user = turn.get("user", "")
        answer = turn.get("assistant_answer", "")
        if has_arabic(user):
            saw_switch = True
            if not has_arabic(answer):
                return False
    return True if saw_switch else None


def evaluate_flags(case: Dict[str, Any], turns: List[Dict[str, Any]], errors: List[str]) -> Dict[str, Dict[str, str]]:
    expected = case.get("expected_profile", {})
    review = case.get("review_expectations", {})
    profile = final_profile(turns)
    notes: Dict[str, str] = {}

    stream_ok = expected_profile_ok(profile, expected, "stream")
    score_ok = expected_profile_ok(profile, expected, "tawjihi_score")
    profile_checks = [expected_profile_ok(profile, expected, key) for key in expected]

    topic_terms = review.get("topic_terms", [])
    topic_ok = any_answer_contains(turns, topic_terms) if topic_terms else None
    if topic_terms:
        notes["topic_continuity_ok"] = f"Looked for topic terms: {', '.join(topic_terms)}"

    intended_terms = review.get("intended_program_terms", [])
    intended_ok: Optional[bool] = None
    if intended_terms:
        intended_ok = bool(profile.get("intended_program")) or any_answer_contains(turns, intended_terms)
        notes["intended_program_saved_ok"] = f"Looked for intended program terms: {', '.join(intended_terms)}"

    score_program_terms = review.get("score_program_terms", [])
    score_program_ok: Optional[bool] = None
    if score_program_terms:
        score_program_ok = any_answer_contains(turns, score_program_terms) and any_answer_contains(
            turns, ["minimum", "eligible", "qualify", "score", "الحد الأدنى", "مؤهل", "ينطبق", "معدلك"]
        )
        notes["score_applied_to_correct_program"] = (
            f"Looked for score reasoning around: {', '.join(score_program_terms)}"
        )

    correction_terms = review.get("correction_terms", [])
    correction_ok: Optional[bool] = None
    if correction_terms:
        correction_ok = any_answer_contains(turns, correction_terms)
        notes["correction_handled_correctly"] = f"Looked for corrected topic terms: {', '.join(correction_terms)}"

    source_terms = review.get("expected_source_terms", [])
    source_ok: Optional[bool] = None
    if source_terms:
        source_ok = any_source_matches(turns, source_terms)
        if noisy_source_detected(turns):
            source_value = "review"
        else:
            source_value = flag(source_ok)
        notes["source_category_correct"] = f"Looked for source terms: {', '.join(source_terms)}"
    else:
        source_value = "review" if noisy_source_detected(turns) else "n/a"

    language_switch_ok = check_language_switch(turns) if (case.get("language") == "mixed" or review.get("language_switch")) else None

    short_requested = bool(review.get("short_answer")) or any(
        any(token in normalize(turn["user"]) for token in ["short", "brief", "مختصر", "باختصار"])
        for turn in turns
    )
    if short_requested:
        relevant = [
            turn
            for turn in turns
            if any(token in normalize(turn["user"]) for token in ["short", "brief", "مختصر", "باختصار"])
        ] or turns
        concise_ok = not any(len(turn["assistant_answer"]) > 650 or answer_is_long(turn["assistant_answer"]) for turn in relevant)
    else:
        concise_ok = not any(answer_is_long(turn["assistant_answer"]) for turn in turns)

    generic_review = any(answer_is_too_short_generic(turn) for turn in turns)
    friendly_review = bool(errors) or any("[error]" in normalize(turn["assistant_answer"]) for turn in turns)

    factual_turns_without_sources = [
        turn
        for turn in turns
        if turn["confidence"] == "high" and not turn.get("sources") and fact_like_query(turn.get("user", ""))
    ]
    unsupported_pressure = any(
        any(token in normalize(turn["user"]) for token in ["guarantee", "promise", "exact deadline", "100%", "اضمن", "موعد أكيد"])
        for turn in turns
    )
    uncertainty_words = ["not clear", "not clearly", "available information", "لا", "غير واضح", "المعلومات المتاحة"]
    hallucination_review = bool(factual_turns_without_sources or errors) or (
        unsupported_pressure and not any_answer_contains(turns, uncertainty_words)
    )

    flags = {
        "topic_continuity_ok": {"value": flag(topic_ok), "note": notes.get("topic_continuity_ok", "")},
        "profile_memory_ok": {
            "value": flag(all(profile_checks) if profile_checks else None),
            "note": "Checked expected profile fields from the case definition.",
        },
        "intended_program_saved_ok": {
            "value": flag(intended_ok),
            "note": notes.get("intended_program_saved_ok", "No intended-program expectation for this case."),
        },
        "stream_saved_correctly": {"value": flag(stream_ok), "note": "Checked final student_profile.stream."},
        "score_saved_correctly": {"value": flag(score_ok), "note": "Checked final student_profile.tawjihi_score."},
        "score_applied_to_correct_program": {
            "value": flag(score_program_ok),
            "note": notes.get("score_applied_to_correct_program", "No score/program expectation for this case."),
        },
        "correction_handled_correctly": {
            "value": flag(correction_ok),
            "note": notes.get("correction_handled_correctly", "No correction expectation for this case."),
        },
        "language_switch_handled": {
            "value": flag(language_switch_ok),
            "note": "Checked whether Arabic user turns received Arabic assistant answers.",
        },
        "source_category_correct": {
            "value": source_value,
            "note": notes.get("source_category_correct", "No source-category expectation for this case."),
        },
        "answer_is_concise_enough": {
            "value": "review" if not concise_ok else "yes",
            "note": "Review if short-answer requests were answered too long or any answer was extremely long.",
        },
        "answer_is_student_friendly": {
            "value": "review" if (friendly_review or generic_review) else "yes",
            "note": "Review if answers were empty, errors, or very generic for substantive questions.",
        },
        "contradiction_detected": {
            "value": flag(correction_ok) if correction_terms else "n/a",
            "note": "For correction scenarios, checks whether the assistant returns to the corrected topic.",
        },
        "hallucination_risk": {
            "value": "review" if hallucination_review else "no",
            "note": "Review if high-confidence factual answers had no sources or unsupported claims were pressured.",
        },
    }
    needs_fix = any(flag_is_issue(key, item["value"]) for key, item in flags.items())
    flags["needs_fix"] = {
        "value": "yes" if needs_fix else "no",
        "note": "Automatically marked yes when a scenario has no/review evidence flags.",
    }
    return flags


def flag_is_issue(name: str, value: str) -> bool:
    if value in {"n/a", "yes"}:
        return False
    if name == "hallucination_risk":
        return value == "review"
    if name == "needs_fix":
        return value == "yes"
    return value in {"no", "review"}


def issue_flags(result: Dict[str, Any]) -> List[str]:
    return [name for name, item in result["flags"].items() if flag_is_issue(name, item["value"]) and name != "needs_fix"]


def scenario_score(result: Dict[str, Any]) -> int:
    penalty = 0
    for name, item in result["flags"].items():
        if not flag_is_issue(name, item["value"]):
            continue
        if item["value"] == "no":
            penalty += 2
        elif item["value"] in {"review", "yes"}:
            penalty += 1
    penalty += len(result["errors"]) * 3
    return penalty


def source_category(source: Dict[str, str]) -> str:
    text = normalize(" ".join([source.get("label", ""), source.get("title", ""), source.get("source_path", ""), source.get("href", "")]))
    checks = [
        ("academic_staff", ["academic-staff", "staff"]),
        ("news", ["news", "announcement", "announcements"]),
        ("graduate_or_master", ["master", "doctoral", "phd", "graduate"]),
        ("admissions_catalog", ["offered-programs", "bachelors-program", "diploma"]),
        ("admissions_policy", ["accepted-certificates", "admission-bulletin"]),
        ("procedure", ["registration", "forms", "fees", "documents", "application"]),
        ("scholarship", ["scholar", "aid"]),
        ("housing", ["housing", "residence"]),
        ("library", ["library"]),
        ("international", ["international", "exchange", "abroad"]),
        ("calendar", ["calendar"]),
        ("faculty", ["faculty", "college"]),
    ]
    for category, tokens in checks:
        if any(token in text for token in tokens):
            return category
    return "unknown"


def all_sources(result: Dict[str, Any]) -> List[Dict[str, str]]:
    return [source for turn in result["turns"] for source in turn.get("sources", [])]


def collect_patterns(results: List[Dict[str, Any]]) -> Counter:
    patterns: Counter = Counter()
    for result in results:
        for name in issue_flags(result):
            patterns[f"{name}: {result['flags'][name]['value']}"] += 1
        for error in result["errors"]:
            patterns[f"runtime error: {error}"] += 1
    return patterns


def failure_counts_by_field(results: List[Dict[str, Any]], field: str) -> Counter:
    counts: Counter = Counter()
    for result in results:
        issue_count = len(issue_flags(result))
        if issue_count:
            counts[result["case"].get(field, "unknown")] += issue_count
    return counts


def bad_turns(result: Dict[str, Any]) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    source_terms = result["case"].get("review_expectations", {}).get("expected_source_terms", [])
    for index, turn in enumerate(result["turns"], start=1):
        reasons: List[str] = []
        if turn["confidence"] == "high" and not turn.get("sources") and fact_like_query(turn.get("user", "")):
            reasons.append("high-confidence factual answer without sources")
        if answer_is_too_short_generic(turn):
            reasons.append("possibly generic or too short")
        if answer_is_long(turn.get("assistant_answer", "")):
            reasons.append("possibly too long")
        if noisy_source_detected([turn]):
            reasons.append("noisy or unrelated source appears")
        if source_terms and turn.get("sources") and not any_source_matches([turn], source_terms):
            reasons.append("source does not match expected topic")
        if "[error]" in normalize(turn.get("assistant_answer", "")):
            reasons.append("runtime error")
        if reasons:
            rows.append(
                {
                    "turn": str(index),
                    "user": turn.get("user", ""),
                    "assistant": turn.get("assistant_answer", ""),
                    "reasons": "; ".join(reasons),
                }
            )
    if not rows and issue_flags(result) and result["turns"]:
        last = result["turns"][-1]
        rows.append(
            {
                "turn": str(len(result["turns"])),
                "user": last.get("user", ""),
                "assistant": last.get("assistant_answer", ""),
                "reasons": "scenario-level flags need human review",
            }
        )
    return rows[:5]


def likely_cause_and_fix(result: Dict[str, Any]) -> tuple[str, str]:
    flags = set(issue_flags(result))
    if "source_category_correct" in flags:
        return "Retrieved or cited sources may not match the student topic.", "retrieval routing / source filtering"
    if flags & {"stream_saved_correctly", "score_saved_correctly", "profile_memory_ok"}:
        return "Student facts may not be extracted or retained correctly.", "profile extraction"
    if "intended_program_saved_ok" in flags:
        return "The intended program may not be stored or carried into later turns.", "topic memory"
    if flags & {"correction_handled_correctly", "contradiction_detected"}:
        return "The assistant may not recover after a user correction.", "correction handling"
    if "language_switch_handled" in flags:
        return "Language detection or Arabic follow-up behavior may be weak.", "Arabic normalization"
    if flags & {"answer_is_concise_enough", "answer_is_student_friendly"}:
        return "Answer shape may be too long, too generic, or not student-friendly.", "answer formatting"
    if "hallucination_risk" in flags:
        return "The answer may be under-sourced or overconfident.", "retrieval routing"
    return "Needs manual inspection.", "topic memory"


def flags_table(flags: Dict[str, Dict[str, str]]) -> str:
    lines = ["| Flag | Value | Note |", "| --- | --- | --- |"]
    for name, item in flags.items():
        lines.append(f"| `{name}` | {item['value']} | {item.get('note', '')} |")
    return "\n".join(lines)


def build_transcripts(results: List[Dict[str, Any]]) -> str:
    lines = [
        "# Ilya Human Conversation Test Transcripts",
        "",
        "These transcripts are generated for manual conversation-quality review. The flags are lightweight evidence labels, not strict grading.",
        "",
    ]
    for index, result in enumerate(results, start=1):
        case = result["case"]
        lines.extend(
            [
                f"## {index}. {case['title']}",
                "",
                f"- Scenario ID: `{case['id']}`",
                f"- Language: `{case.get('language', case.get('start_language', 'en'))}`",
                f"- Topic: `{case.get('topic', 'unknown')}`",
                f"- Conversation type: `{case.get('conversation_type', 'unknown')}`",
                f"- Focus: {case.get('focus', '')}",
                f"- Turns: {len(result['turns'])}",
                f"- Review score: {scenario_score(result)}",
                "",
                "### Transcript",
                "",
            ]
        )
        for turn_index, turn in enumerate(result["turns"], start=1):
            lines.extend(
                [
                    f"#### Turn {turn_index}",
                    "",
                    f"**User:** {turn['user']}",
                    "",
                    f"**Ilya:** {turn['assistant_answer']}",
                    "",
                    f"- Confidence: `{turn['confidence']}`",
                    f"- Needs clarification: `{turn['needs_clarification']}`",
                    f"- Sources: {source_line(turn.get('sources', []))}",
                    f"- Profile updates: `{compact_dict(turn.get('profile_updates', {}))}`",
                    f"- Saved profile after turn: `{compact_dict(turn.get('student_profile_after_turn', {}))}`",
                    f"- Pending clarification: `{compact_dict(turn.get('pending_clarification', {}))}`",
                    f"- Conversation context: `{compact_dict(turn.get('conversation_context', {}))}`",
                    "",
                ]
            )
        lines.extend(["### Review Flags", "", flags_table(result["flags"]), ""])
        if result["errors"]:
            lines.extend(["### Errors", "", *[f"- {error}" for error in result["errors"]], ""])
    return "\n".join(lines)


def build_summary(results: List[Dict[str, Any]]) -> str:
    total_turns = sum(len(result["turns"]) for result in results)
    errors = [error for result in results for error in result["errors"]]
    patterns = collect_patterns(results)
    best = sorted(results, key=scenario_score)[:10]
    worst = sorted(results, key=scenario_score, reverse=True)[:10]
    category_failures = failure_counts_by_field(results, "topic")
    type_failures = failure_counts_by_field(results, "conversation_type")

    lines = [
        "# Ilya Conversation Evaluation Summary",
        "",
        "## Summary",
        "",
        f"- Number of scenarios: {len(results)}",
        f"- Number of turns: {total_turns}",
        f"- Runtime errors: {len(errors)}",
        "- Evaluation style: transcript-first, lightweight flags for human review",
        "",
        "## Top 10 Repeated Failure Patterns",
        "",
    ]
    if patterns:
        for pattern, count in patterns.most_common(10):
            lines.append(f"- {pattern}: {count}")
    else:
        lines.append("- No repeated issues were detected by the lightweight flags.")

    lines.extend(["", "## Categories With Most Failures", ""])
    for category, count in category_failures.most_common(10):
        lines.append(f"- {category}: {count}")
    if not category_failures:
        lines.append("- None detected automatically.")

    lines.extend(["", "## Conversation Types With Most Failures", ""])
    for conversation_type, count in type_failures.most_common(10):
        lines.append(f"- {conversation_type}: {count}")
    if not type_failures:
        lines.append("- None detected automatically.")

    lines.extend(["", "## Best Scenarios", ""])
    for result in best:
        lines.append(f"- `{result['case']['id']}` - {result['case']['title']} (review score {scenario_score(result)})")

    lines.extend(["", "## Worst Scenarios", ""])
    for result in worst:
        lines.append(f"- `{result['case']['id']}` - {result['case']['title']} (review score {scenario_score(result)})")

    lines.extend(["", "## Recommended Next Fixes", ""])
    lines.extend(
        [
            "- Review the worst scenarios in `top_failures.md` before changing production code.",
            "- Prioritize source-category and retrieval-routing issues where the answer cites unrelated content.",
            "- Inspect profile extraction for score, stream, and intended-program memory failures.",
            "- Improve correction/topic-memory handling for `no I mean...` and mixed-topic follow-ups.",
            "- Tune answer formatting only after identifying whether failures are retrieval, memory, or wording problems.",
        ]
    )

    lines.extend(["", "## Runtime Errors", ""])
    if errors:
        for error in errors:
            lines.append(f"- {error}")
    else:
        lines.append("- No runtime errors occurred.")
    return "\n".join(lines)


def build_top_failures(results: List[Dict[str, Any]]) -> str:
    worst = sorted(results, key=scenario_score, reverse=True)[:20]
    lines = [
        "# Top Conversation Failures",
        "",
        "This file focuses on the 20 scenarios with the highest lightweight review score. It is meant to guide manual review, not to prove exact root cause.",
        "",
    ]
    for rank, result in enumerate(worst, start=1):
        case = result["case"]
        cause, fix_type = likely_cause_and_fix(result)
        issue_summary = ", ".join(
            f"{name}={result['flags'][name]['value']}" for name in issue_flags(result)
        ) or "No automatic issue flags."
        lines.extend(
            [
                f"## {rank}. {case['id']} - {case['title']}",
                "",
                f"- Topic: `{case.get('topic', 'unknown')}`",
                f"- Conversation type: `{case.get('conversation_type', 'unknown')}`",
                f"- Review score: {scenario_score(result)}",
                f"- Failed/review flags: {', '.join(issue_flags(result)) or 'none'}",
                f"- Why it failed: {issue_summary}",
                f"- Likely cause: {cause}",
                f"- Suggested fix type: {fix_type}",
                "",
                "### Exact Bad Assistant Turns",
                "",
            ]
        )
        rows = bad_turns(result)
        if rows:
            for row in rows:
                lines.extend(
                    [
                        f"#### Turn {row['turn']}",
                        "",
                        f"- User: {row['user']}",
                        f"- Issue: {row['reasons']}",
                        f"- Assistant: {row['assistant']}",
                        "",
                    ]
                )
        else:
            lines.append("- No exact turn isolated automatically; inspect full transcript.")
            lines.append("")
    return "\n".join(lines)


def build_statistics(results: List[Dict[str, Any]]) -> str:
    total_turns = sum(len(result["turns"]) for result in results)
    by_language = Counter(result["case"].get("language", result["case"].get("start_language", "en")) for result in results)
    by_topic = Counter(result["case"].get("topic", "unknown") for result in results)
    flag_counts = Counter()
    wrong_sources = Counter()
    memory_failures = Counter()
    topic_failures = Counter()

    for result in results:
        for name in issue_flags(result):
            flag_counts[name] += 1
            if name in {"profile_memory_ok", "stream_saved_correctly", "score_saved_correctly", "intended_program_saved_ok"}:
                memory_failures[f"{result['case']['id']}: {name}"] += 1
            if name in {"topic_continuity_ok", "correction_handled_correctly", "contradiction_detected"}:
                topic_failures[f"{result['case']['id']}: {name}"] += 1
        if result["flags"].get("source_category_correct", {}).get("value") in {"no", "review"}:
            for source in all_sources(result):
                wrong_sources[source_category(source)] += 1

    lines = [
        "# Ilya Conversation Statistics",
        "",
        "## Totals",
        "",
        f"- Total scenarios: {len(results)}",
        f"- Total turns: {total_turns}",
        "",
        "## Scenarios By Language",
        "",
    ]
    for language, count in by_language.most_common():
        lines.append(f"- {language}: {count}")

    lines.extend(["", "## Scenarios By Topic", ""])
    for topic, count in by_topic.most_common():
        lines.append(f"- {topic}: {count}")

    lines.extend(["", "## Failure Counts By Flag", ""])
    for name, count in flag_counts.most_common():
        lines.append(f"- {name}: {count}")
    if not flag_counts:
        lines.append("- No automatic issue flags.")

    lines.extend(["", "## Most Common Wrong Source Categories", ""])
    for category, count in wrong_sources.most_common(12):
        lines.append(f"- {category}: {count}")
    if not wrong_sources:
        lines.append("- No wrong/noisy source categories detected automatically.")

    lines.extend(["", "## Most Common Memory Failures", ""])
    for item, count in memory_failures.most_common(12):
        lines.append(f"- {item}: {count}")
    if not memory_failures:
        lines.append("- No memory failures detected automatically.")

    lines.extend(["", "## Most Common Topic-Continuity Failures", ""])
    for item, count in topic_failures.most_common(12):
        lines.append(f"- {item}: {count}")
    if not topic_failures:
        lines.append("- No topic-continuity failures detected automatically.")
    return "\n".join(lines)


def main() -> int:
    configure_console()
    configure_environment()
    sys.path.insert(0, str(ROOT))

    from ilya import create_app

    cases = load_cases()
    app = create_app()
    assistant = app.extensions["ilya_services"]["assistant"]
    results = [run_scenario(assistant, case) for case in cases]

    TRANSCRIPTS_PATH.write_text(build_transcripts(results), encoding="utf-8")
    SUMMARY_PATH.write_text(build_summary(results), encoding="utf-8")
    TOP_FAILURES_PATH.write_text(build_top_failures(results), encoding="utf-8")
    STATISTICS_PATH.write_text(build_statistics(results), encoding="utf-8")

    total_turns = sum(len(result["turns"]) for result in results)
    patterns = collect_patterns(results)
    errors = [error for result in results for error in result["errors"]]
    worst = sorted(results, key=scenario_score, reverse=True)[:5]

    print(f"Scenarios generated: {len(results)}")
    print(f"Turns simulated: {total_turns}")
    print(f"Transcript file: {TRANSCRIPTS_PATH}")
    print(f"Summary file: {SUMMARY_PATH}")
    print(f"Top failures file: {TOP_FAILURES_PATH}")
    print(f"Statistics file: {STATISTICS_PATH}")
    print("")
    print("Top 10 failure patterns found:")
    if patterns:
        for pattern, count in patterns.most_common(10):
            print(f"- {pattern}: {count}")
    else:
        print("- None detected by the lightweight flags.")
    print("")
    print("Worst 5 scenarios:")
    for result in worst:
        print(f"- {result['case']['id']}: {result['case']['title']} (score {scenario_score(result)})")
    print("")
    if errors:
        print("Errors:")
        for error in errors:
            print(f"- {error}")
    else:
        print("Errors: none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
