# Conversation Statistics Summary

Source report: `tests/conversation_eval/conversation_statistics.md`

## Totals

- Total scenarios: 100
- Total turns: 502

## Scenarios By Language

- English: 35
- Arabic: 35
- Mixed: 30

## Main Failure Counts

- answer_is_concise_enough: 58
- source_category_correct: 24
- answer_is_student_friendly: 17
- profile_memory_ok: 6
- topic_continuity_ok: 5
- score_applied_to_correct_program: 5
- stream_saved_correctly: 3
- score_saved_correctly: 3

## Most Common Remaining Memory Failures

- Friend-score scenarios where the chatbot needs to distinguish between the user and a friend.
- A few mixed-language cases where score/stream context is incomplete.

## Most Common Remaining Source Issues

- Admissions catalog dominates some non-admissions queries.
- Some graduate/master sources still appear in broad service contexts.
- Some news/study-abroad pages still appear in retrieval for calendar/service questions.
