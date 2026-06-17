# Ilya Conversation Evaluation Summary

## Summary

- Number of scenarios: 100
- Number of turns: 502
- Runtime errors: 0
- Evaluation style: transcript-first, lightweight flags for human review

## Top 10 Repeated Failure Patterns

- answer_is_concise_enough: review: 58
- source_category_correct: review: 22
- answer_is_student_friendly: review: 17
- profile_memory_ok: no: 6
- topic_continuity_ok: no: 5
- score_applied_to_correct_program: no: 5
- stream_saved_correctly: no: 3
- score_saved_correctly: no: 3
- hallucination_risk: review: 3
- source_category_correct: no: 2

## Categories With Most Failures

- friend_score: 12
- memory: 10
- computer_science: 9
- what_can_i_study: 8
- law: 6
- required_documents: 5
- scholarships: 5
- campus_life: 5
- international_students: 5
- study_abroad: 5

## Conversation Types With Most Failures

- specific_eligibility: 18
- friend_context: 12
- language_switch: 12
- memory_check: 10
- general_services: 7
- exchange: 6
- documents: 5
- international: 5
- score_first_more: 4
- diploma: 4

## Best Scenarios

- `conv_004` - English computer scince typo (review score 0)
- `conv_005` - English comp science slang (review score 0)
- `conv_007` - English correction from engineering to CS (review score 0)
- `conv_010` - English medicine high score (review score 0)
- `conv_011` - English dentistry score borderline (review score 0)
- `conv_012` - English pharmacy and scholarships (review score 0)
- `conv_014` - English business all branches (review score 0)
- `conv_016` - English accepted certificates Bagrut (review score 0)
- `conv_023` - English library services (review score 0)
- `conv_025` - English student affairs (review score 0)

## Worst Scenarios

- `conv_032` - English friend score (review score 7)
- `conv_064` - Arabic friend score (review score 7)
- `conv_080` - Mixed friend score (review score 7)
- `conv_042` - Arabic medicine (review score 5)
- `conv_047` - Arabic diploma literary (review score 5)
- `conv_071` - Mixed English then Arabic scholarships (review score 5)
- `conv_036` - Arabic broad Tawjihi programs (review score 4)
- `conv_039` - Arabic علم حاسوب (review score 4)
- `conv_072` - Mixed Arabic then English CS (review score 4)
- `conv_088` - Mixed law (review score 4)

## Recommended Next Fixes

- Review the worst scenarios in `top_failures.md` before changing production code.
- Prioritize source-category and retrieval-routing issues where the answer cites unrelated content.
- Inspect profile extraction for score, stream, and intended-program memory failures.
- Improve correction/topic-memory handling for `no I mean...` and mixed-topic follow-ups.
- Tune answer formatting only after identifying whether failures are retrieval, memory, or wording problems.

## Runtime Errors

- No runtime errors occurred.