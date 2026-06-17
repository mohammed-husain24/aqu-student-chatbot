from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence


ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = Path(__file__).resolve().parent / "retrieval_questions.json"
REPORT_PATH = Path(__file__).resolve().parent / "retrieval_eval_report.md"


def configure_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def configure_environment() -> None:
    cache_dir = ROOT / ".cache" / "evaluation"
    os.environ.setdefault("ILYA_CACHE_DIR", str(cache_dir))
    os.environ.setdefault("ILYA_INDEX_DIR", str(cache_dir / "index"))
    os.environ.setdefault("ILYA_SESSION_DIR", str(cache_dir / "sessions"))
    os.environ.setdefault("ILYA_DATA_DIR", str(ROOT / "data"))
    os.environ.setdefault("ILYA_SESSION_BACKEND", "cookie")
    os.environ.setdefault("ILYA_LLM_PROVIDER", "none")

    use_embeddings = os.getenv("ILYA_EVAL_USE_EMBEDDINGS", "").strip().lower()
    if use_embeddings not in {"1", "true", "yes", "on"}:
        os.environ.setdefault("ILYA_EMBEDDINGS_ENABLED", "0")


def normalize_text(value: str) -> str:
    try:
        from ilya.i18n import normalize_for_match

        return normalize_for_match(value or "")
    except Exception:
        return " ".join((value or "").lower().split())


@dataclass
class TopSource:
    rank: int
    doc_type: str
    score: float
    title: str
    source_path: str
    source_url: str


@dataclass
class EvaluationResult:
    case: Dict[str, Any]
    passed: bool
    category_match: bool
    keyword_match: bool
    noisy_match: bool
    reasons: List[str]
    top_sources: List[TopSource]


def load_dataset(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        cases = json.load(handle)
    if not isinstance(cases, list):
        raise ValueError("retrieval_questions.json must contain a JSON list")
    seen_ids: set[str] = set()
    for case in cases:
        required = {
            "id",
            "language",
            "category",
            "question",
            "expected_keywords",
            "expected_source_category",
            "must_not_source_categories",
        }
        missing = required - set(case)
        if missing:
            raise ValueError(f"Case {case.get('id', '<unknown>')} is missing {sorted(missing)}")
        if case["id"] in seen_ids:
            raise ValueError(f"Duplicate test id: {case['id']}")
        seen_ids.add(case["id"])
    return cases


def combined_result_text(results: Sequence[Any], limit: int) -> str:
    parts: List[str] = []
    for result in results[:limit]:
        parts.extend(
            [
                getattr(result, "title", ""),
                getattr(result, "text", ""),
                getattr(result, "source_path", ""),
                getattr(result, "source_url", "") or "",
            ]
        )
    return normalize_text("\n".join(parts))


def source_rows(results: Sequence[Any]) -> List[TopSource]:
    rows: List[TopSource] = []
    for index, result in enumerate(results, start=1):
        rows.append(
            TopSource(
                rank=index,
                doc_type=getattr(result, "doc_type", ""),
                score=float(getattr(result, "score", 0.0)),
                title=getattr(result, "title", ""),
                source_path=getattr(result, "source_path", ""),
                source_url=getattr(result, "source_url", "") or "",
            )
        )
    return rows


def evaluate_case(retriever: Any, case: Dict[str, Any], top_k: int) -> EvaluationResult:
    results = retriever.search(case["question"], top_k=top_k)
    top_doc_types = [getattr(result, "doc_type", "") for result in results[:top_k]]
    expected_category = case["expected_source_category"]
    category_match = expected_category in top_doc_types[:3]

    haystack = combined_result_text(results, limit=3)
    expected_keywords = [normalize_text(keyword) for keyword in case.get("expected_keywords", [])]
    keyword_match = any(keyword and keyword in haystack for keyword in expected_keywords)

    noisy_categories = set(case.get("must_not_source_categories", []))
    noisy_match = any(doc_type in noisy_categories for doc_type in top_doc_types)

    reasons: List[str] = []
    if not category_match:
        reasons.append(f"expected source category '{expected_category}' not found in top 3")
    if not keyword_match:
        reasons.append("none of the expected keywords appeared in the top 3 retrieved chunks")
    if noisy_match:
        reasons.append("noisy source category appeared in top results")

    passed = (category_match or keyword_match) and not noisy_match
    return EvaluationResult(
        case=case,
        passed=passed,
        category_match=category_match,
        keyword_match=keyword_match,
        noisy_match=noisy_match,
        reasons=reasons,
        top_sources=source_rows(results[:top_k]),
    )


def category_stats(results: Iterable[EvaluationResult]) -> Dict[str, Dict[str, float]]:
    totals: Dict[str, int] = defaultdict(int)
    passes: Dict[str, int] = defaultdict(int)
    for result in results:
        category = result.case["category"]
        totals[category] += 1
        if result.passed:
            passes[category] += 1
    return {
        category: {
            "total": total,
            "passed": passes[category],
            "pass_rate": passes[category] / total if total else 0.0,
        }
        for category, total in sorted(totals.items())
    }


def format_percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def build_report(results: Sequence[EvaluationResult], top_k: int) -> str:
    total = len(results)
    passed = sum(1 for result in results if result.passed)
    failed = total - passed
    pass_rate = passed / total if total else 0.0
    stats = category_stats(results)
    failures = [result for result in results if not result.passed]
    noisy_sources = Counter()
    failure_reasons = Counter()

    for result in failures:
        for reason in result.reasons:
            failure_reasons[reason] += 1
        for source in result.top_sources:
            if source.doc_type in result.case.get("must_not_source_categories", []):
                noisy_sources[f"{source.doc_type}: {source.title} ({source.source_path})"] += 1

    lines: List[str] = []
    lines.append("# Ilya Retrieval Evaluation Report")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append(f"- Total tests: {total}")
    lines.append(f"- Passed: {passed}")
    lines.append(f"- Failed: {failed}")
    lines.append(f"- Pass rate: {format_percent(pass_rate)}")
    lines.append(f"- Top results checked per question: {top_k}")
    lines.append("- Evaluation target: retrieval only, before answer generation")
    lines.append("")
    lines.append("## Category Pass Rates")
    lines.append("")
    lines.append("| Category | Passed | Total | Pass rate |")
    lines.append("| --- | ---: | ---: | ---: |")
    for category, data in stats.items():
        lines.append(
            f"| {category} | {int(data['passed'])} | {int(data['total'])} | {format_percent(data['pass_rate'])} |"
        )
    lines.append("")
    lines.append("## Common Failure Patterns")
    lines.append("")
    if failure_reasons:
        for reason, count in failure_reasons.most_common(10):
            lines.append(f"- {reason}: {count}")
    else:
        lines.append("- No failure patterns detected.")
    lines.append("")
    lines.append("## Top Noisy Sources")
    lines.append("")
    if noisy_sources:
        for source, count in noisy_sources.most_common(10):
            lines.append(f"- {source}: {count}")
    else:
        lines.append("- No academic staff or news sources appeared in failing top results.")
    lines.append("")
    lines.append("## Failed Examples")
    lines.append("")
    if failures:
        for result in failures[:12]:
            case = result.case
            lines.append(f"### {case['id']} - {case['category']}")
            lines.append("")
            lines.append(f"- Language: {case['language']}")
            lines.append(f"- Question: {case['question']}")
            lines.append(f"- Expected source category: {case['expected_source_category']}")
            lines.append(f"- Expected keywords: {', '.join(case['expected_keywords'])}")
            lines.append(f"- Reasons: {'; '.join(result.reasons)}")
            lines.append("- Top sources:")
            for source in result.top_sources:
                lines.append(
                    f"  - #{source.rank} [{source.doc_type}] score={source.score:.3f} "
                    f"title={source.title} path={source.source_path}"
                )
            lines.append("")
    else:
        lines.append("- No failed examples.")
        lines.append("")
    lines.append("## Recommended Retrieval Improvements")
    lines.append("")
    if failures:
        worst = sorted(
            stats.items(),
            key=lambda item: (item[1]["pass_rate"], -item[1]["total"], item[0]),
        )[:5]
        for category, data in worst:
            if data["pass_rate"] < 1.0:
                lines.append(
                    f"- Review `{category}` queries: pass rate is {format_percent(data['pass_rate'])}; "
                    "inspect expected category boosts and source classification."
                )
        if noisy_sources:
            lines.append("- Strengthen down-ranking or filtering for the noisy source paths listed above.")
        lines.append("- Add more targeted keywords or source-category boosts only after confirming failures are real.")
    else:
        lines.append("- No immediate retrieval changes are recommended from this run.")
    lines.append("")
    return "\n".join(lines)


def print_summary(results: Sequence[EvaluationResult]) -> None:
    total = len(results)
    passed = sum(1 for result in results if result.passed)
    failed = total - passed
    pass_rate = passed / total if total else 0.0
    stats = category_stats(results)
    worst = sorted(
        stats.items(),
        key=lambda item: (item[1]["pass_rate"], -item[1]["total"], item[0]),
    )[:5]

    print(f"Total tests: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Pass rate: {format_percent(pass_rate)}")
    print("")
    print("Category pass rates:")
    for category, data in stats.items():
        print(f"- {category}: {int(data['passed'])}/{int(data['total'])} ({format_percent(data['pass_rate'])})")
    print("")
    print("Worst failing categories:")
    for category, data in worst:
        print(f"- {category}: {int(data['passed'])}/{int(data['total'])} ({format_percent(data['pass_rate'])})")

    failures = [result for result in results if not result.passed]
    if failures:
        print("")
        print("Failed examples:")
        for result in failures[:5]:
            case = result.case
            print(f"- {case['id']} [{case['category']}]: {case['question']}")
            print(f"  Reasons: {'; '.join(result.reasons)}")
            for source in result.top_sources[:3]:
                print(
                    f"  #{source.rank} {source.doc_type} score={source.score:.3f} "
                    f"title={source.title} path={source.source_path}"
                )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Ilya retrieval quality before answer generation.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of retrieved chunks to inspect per question.")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero when pass rate is below --min-pass-rate.")
    parser.add_argument("--min-pass-rate", type=float, default=0.80, help="Minimum pass rate for --strict mode.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    configure_console()
    configure_environment()
    sys.path.insert(0, str(ROOT))

    from ilya import create_app

    cases = load_dataset(DATASET_PATH)
    app = create_app()
    services = app.extensions["ilya_services"]
    retriever = services["retriever"]

    results = [evaluate_case(retriever, case, top_k=args.top_k) for case in cases]
    print_summary(results)
    REPORT_PATH.write_text(build_report(results, top_k=args.top_k), encoding="utf-8")
    print("")
    print(f"Saved report: {REPORT_PATH}")

    if args.strict:
        pass_rate = sum(1 for result in results if result.passed) / len(results)
        if pass_rate < args.min_pass_rate:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
