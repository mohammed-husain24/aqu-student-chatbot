# Ilya Supervisor Demo Guide

## What This Project Is

Ilya is an Arabic/English AI student assistant chatbot for Al-Quds University. It is designed to help students ask about admissions, programs, eligibility, scholarships, housing, registration, library services, campus life, and international opportunities.

The project currently uses a Flask backend, local university knowledge files, RAG retrieval, sentence-transformer embeddings, session memory, source citations, and structured admissions logic.

Status: Supervisor Demo / Pilot Candidate.

## What To Demo To Eng. Mohannad

Focus the demo on the strongest and most reliable parts:

- Arabic and English chat experience.
- Ilya identity and welcome message.
- Tawjihi score and stream memory.
- Computer Science and program alias handling.
- Admissions eligibility reasoning from the structured catalog.
- Source citation follow-up.
- Scholarships and housing questions.
- Same-language response behavior.

## Recommended Demo Conversation A

```text
User: Hi, my name is Mohammed.
User: I got 85 scientific.
User: Can I study computer science?
User: Give me the source.
User: Tell me in Arabic.
```

Expected strengths:

- Saves the student's name.
- Saves score and stream.
- Recognizes Computer Science.
- Uses admissions/program sources.
- Can provide the previous source instead of searching randomly.

## Recommended Demo Conversation B

```text
User: شو بقدر أدرس إذا معدلي 85 وفرعي علمي؟
User: البكالوريوس
User: زيدني
User: هل بقدر أدرس الهندسة؟
```

Expected strengths:

- Arabic understanding.
- Tawjihi score and stream handling.
- Bachelor/diploma clarification.
- “زيدني” continues the recommendation list.
- Engineering eligibility is based on structured program data.

## Recommended Demo Conversation C

```text
User: What scholarships are available?
User: How do I apply for financial aid?
User: Answer briefly.
```

Expected strengths:

- Scholarship-focused retrieval.
- Source-grounded answer.
- Short-answer follow-up behavior.

## Recommended Demo Conversation D

```text
User: Tell me about housing.
User: What are the fees?
User: Give me the source.
```

Expected strengths:

- Housing retrieval.
- Fee/procedure routing.
- Source reuse for follow-up questions.

## Current Evaluation Results

- Retrieval evaluation: 88/108 passed, 81.5%.
- Conversation evaluation: 100 scenarios, 502 turns, 0 runtime errors.
- Unit tests: 34 passed, 0 failed.
- Source-category failures improved from 56 to 24.
- Profile-memory failures improved from 27 to 6.
- Score-saving failures improved from 22 to 3.
- Intended-program failures improved from 7 to 0.

## Known Limitations To Mention Honestly

- Some fallback answers are still too long.
- Friend-score questions can mix a friend's information with the user's own profile because the current memory model has one active student profile.
- Study abroad, library, academic calendar, campus life, and general university services still need more structured routing.
- The assistant should not be considered an official admissions authority yet.

## Suggested Next Improvements

- Add separate third-person/friend profile handling.
- Add final formatting limits for fallback RAG answers.
- Add structured routing for library, academic calendar, campus life, and study-abroad questions.
- Continue evaluation with real student testers.
- Prepare production hosting and supervisor/university approval steps.
