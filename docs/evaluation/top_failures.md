# Top Conversation Failures Summary

Source report: `tests/conversation_eval/top_failures.md`

## Worst Remaining Scenarios

| Scenario | Topic | Review Score | Main Issue |
|---|---|---:|---|
| conv_032 | English friend score | 7 | Friend information can overwrite the active student profile |
| conv_064 | Arabic friend score | 7 | Same friend-context issue in Arabic |
| conv_080 | Mixed friend score | 7 | Same friend-context issue in mixed language |
| conv_042 | Arabic medicine | 5 | Topic continuity and long-answer risk |
| conv_047 | Arabic diploma literary | 5 | Diploma/follow-up routing still needs refinement |

## Likely Causes

- Single-profile session memory cannot yet model a separate friend/student.
- Some fallback RAG answers still use long extracted chunks.
- Some Arabic and mixed-language follow-ups need stronger routing and formatting.

## Suggested Fix Types

- Third-person profile handling.
- Fallback answer formatting limit.
- Arabic normalization improvements.
- More structured service-topic routing.
