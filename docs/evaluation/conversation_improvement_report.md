# Conversation Improvement Report Summary

Source report: `tests/conversation_eval/conversation_improvement_report.md`

## Before vs After

| Metric | Before | After | Target | Result |
|---|---:|---:|---:|---|
| answer_is_concise_enough failures | 79 | 58 | Below 35 | Not reached |
| source_category_correct failures | 56 | 24 | Below 25 | Reached |
| profile_memory_ok failures | 27 | 6 | Below 10 | Reached |
| score_saved_correctly failures | 22 | 3 | Below 5 | Reached |
| intended_program_saved_ok failures | 7 | 0 | Reduce | Reached |

## Main Takeaway

Conversation memory, source routing, score extraction, and intended-program recognition improved significantly. The main remaining issue is long fallback answers, especially in friend-score, Arabic medicine, diploma, and mixed-language scenarios.
