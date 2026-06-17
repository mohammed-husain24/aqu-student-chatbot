# Ilya Conversation Improvement Report

## Summary

This report compares the conversation-quality evaluation before and after the targeted fixes for profile memory, topic continuity, source reuse, alias normalization, and answer routing.

- Scenarios tested after changes: 100
- Turns tested after changes: 502
- Runtime errors after changes: 0
- Retrieval evaluation after changes: 88/108 passed, 81.5%
- Unit tests after changes: 34 passed, 0 failed

## Before vs After

| Metric | Before | After | Target | Result |
|---|---:|---:|---:|---|
| answer_is_concise_enough failures | 79 | 58 | Below 35 | Not reached |
| source_category_correct failures | 56 | 24 | Below 25 | Reached |
| profile_memory_ok failures | 27 | 6 | Below 10 | Reached |
| score_saved_correctly failures | 22 | 3 | Below 5 | Reached |
| intended_program_saved_ok failures | 7 | 0 | Reduce | Reached |

## What Improved

- Pure greetings and profile-memory questions now bypass retrieval and return short direct answers.
- Name, score, stream, and intended-program extraction are more reliable.
- `CS`, `comp science`, `computer scince`, `علم حاسوب`, and `علوم الحاسوب` normalize to `Computer Science`.
- `commercial stream` saves the stream without treating it as a name.
- Scores such as `my score 75` now save both `high_school_average` and `tawjihi_score`.
- Specific follow-ups such as `do I qualify?`, `source please`, `more`, and `answer short` use saved conversation context.
- Admissions eligibility questions prefer `AdmissionsCatalog` instead of raw retrieval.
- Source-category failures dropped from 56 to 24.
- Profile-memory failures dropped from 27 to 6.

## Remaining Issues

The conciseness target was not reached. The main remaining cause is not greetings or profile-memory turns anymore; it is still long fallback answers from raw retrieved chunks in some friend-score, Arabic medicine, diploma, and mixed-language scenarios.

The worst remaining scenarios after changes are:

| Scenario | Topic | Review Score | Main Issue |
|---|---|---:|---|
| conv_032 | English friend score | 7 | Friend context is mixed with the user's own profile; answer can become long |
| conv_064 | Arabic friend score | 7 | Same friend-context issue in Arabic |
| conv_080 | Mixed friend score | 7 | Same friend-context issue in mixed language |
| conv_042 | Arabic medicine | 5 | Topic continuity and long answer risk |
| conv_047 | Arabic diploma literary | 5 | Diploma/follow-up routing still needs refinement |

## Before vs After Worst Scenarios

Before changes, the worst scenarios were:

- `conv_047` Arabic diploma literary, score 11
- `conv_005` English comp science slang, score 8
- `conv_046` Arabic business, score 8
- `conv_064` Arabic friend score, score 8
- `conv_001` English score-first broad study options, score 7

After changes, the worst scenarios are:

- `conv_032` English friend score, score 7
- `conv_064` Arabic friend score, score 7
- `conv_080` Mixed friend score, score 7
- `conv_042` Arabic medicine, score 5
- `conv_047` Arabic diploma literary, score 5

Notable improvements:

- `conv_005` English comp science slang moved from one of the worst failures to a best scenario with review score 0.
- Computer Science typo and correction scenarios now pass cleanly.
- Intended-program failures no longer appear in the top failure counts.

## Regressions

No runtime errors or unit-test regressions were found.

Potential quality regressions to watch manually:

- Some friend-score conversations still write the friend's score/stream into the main student profile, because the current memory model has only one `StudentProfile`.
- Some fallback retrieval answers are still too long when the query is ambiguous or not routed to a structured handler.
- A few source-category issues remain, especially around broad Arabic questions and non-admissions student-service topics.

## Evaluation Results

### Retrieval Evaluation

- Total tests: 108
- Passed: 88
- Failed: 20
- Pass rate: 81.5%

Worst failing retrieval categories:

- Study Abroad: 16.7%
- Library: 50.0%
- Academic Calendar: 66.7%
- Campus Life: 66.7%
- General University Services: 66.7%

### Conversation Evaluation

Top failure patterns after changes:

- answer_is_concise_enough: 58
- source_category_correct: 24
- answer_is_student_friendly: 17
- profile_memory_ok: 6
- topic_continuity_ok: 5
- score_applied_to_correct_program: 5
- stream_saved_correctly: 3
- score_saved_correctly: 3
- hallucination_risk: 3
- language_switch_handled: 2

## Recommended Next Fixes

1. Add separate handling for friend/third-person scenarios so a friend's score does not overwrite the user's own profile.
2. Add a final safety formatter for fallback RAG answers to prevent raw table dumps from exceeding a short maximum unless the user asks for full details.
3. Improve Arabic program-topic routing for medicine, diploma, and business follow-ups.
4. Add a structured handler for academic calendar, library, campus life, and study-abroad questions, similar to housing/scholarships.
5. Keep retrieval evaluation unchanged for now; the next changes should focus on answer formatting and friend-context memory.
