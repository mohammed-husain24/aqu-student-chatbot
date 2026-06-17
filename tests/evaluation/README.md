# Ilya Retrieval Evaluation

This folder contains a measurement-only evaluation suite for Ilya's retrieval layer. It checks whether real student questions retrieve useful university sources before answer generation or LLM summarization.

## What It Tests

- Whether `Retriever.search()` returns the expected source category for each question.
- Whether top retrieved chunks contain expected keywords.
- Whether noisy categories such as `academic_staff` and `news` appear when they should not.
- Category-level retrieval quality across admissions, programs, scholarships, housing, student services, international exchange, and other student-focused topics.

This does not test final answer wording, LLM output, session memory, or UI behavior.

## How To Run

From the project root:

```powershell
python tests/evaluation/evaluate_retrieval.py
```

By default, embeddings are disabled for speed and repeatability. To evaluate with embeddings enabled:

```powershell
$env:ILYA_EVAL_USE_EMBEDDINGS = "1"
python tests/evaluation/evaluate_retrieval.py
```

For CI-style strict checking:

```powershell
python tests/evaluation/evaluate_retrieval.py --strict --min-pass-rate 0.80
```

## How To Interpret Results

A test passes when at least one of these is true:

- The expected `doc_type` appears in the top 3 retrieved chunks.
- One or more expected keywords appear in the top 3 retrieved chunks.

The test fails if noisy source categories listed in `must_not_source_categories` appear in the checked top results.

The script prints a console summary and writes:

```text
tests/evaluation/retrieval_eval_report.md
```

Use failures to decide whether to improve source classification, add better student-focused data, or tune retrieval boosts later. A failure does not automatically mean the answer layer is broken.

## Adding New Questions

Add cases to `retrieval_questions.json` using this structure:

```json
{
  "id": "en_category_001",
  "language": "en",
  "category": "category_name",
  "question": "Student-style question",
  "expected_keywords": ["keyword1", "keyword2"],
  "expected_source_category": "retriever_doc_type",
  "must_not_source_categories": ["academic_staff", "news"]
}
```

Use existing retriever source categories such as:

- `admissions_catalog`
- `admissions_policy`
- `procedure`
- `scholarship`
- `housing`
- `student_affairs`
- `academic_calendar`
- `library`
- `campus_life`
- `international`
- `faculty`
- `student_services`
- `general`

Keep questions realistic and student-like. Prefer adding both Arabic and English examples for the same topic.
