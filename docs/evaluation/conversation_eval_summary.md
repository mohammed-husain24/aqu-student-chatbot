# Conversation Evaluation Summary

Source report: `tests/conversation_eval/conversation_eval_summary.md`

## Summary

- Number of scenarios: 100
- Number of turns: 502
- Runtime errors: 0
- Evaluation style: transcript-first, lightweight flags for human review

## Top Failure Patterns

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

## Best Scenario Examples

- English Computer Science typo handling.
- English Computer Science slang handling.
- English correction from Engineering to Computer Science.
- English medicine high-score eligibility.
- English pharmacy and scholarships.

## Worst Remaining Scenario Types

- Friend-score conversations.
- Some Arabic medicine follow-ups.
- Some Arabic diploma follow-ups.
- Some mixed-language topic switching.
