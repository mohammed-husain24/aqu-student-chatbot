# Release Notes: v0.1.0-supervisor-demo

Release date: 2026-06-17

Status: Supervisor Demo / Pilot Candidate

## Recent Improvements

- Added Ilya identity and bilingual student-assistant positioning.
- Improved student profile memory for name, score, stream, degree interest, and intended program.
- Improved Tawjihi score extraction so score values are saved as both `high_school_average` and `tawjihi_score` when appropriate.
- Added program alias normalization for Computer Science, Cybersecurity, Business Administration, Pharmacy, Medicine, Dentistry, Law, and Emergency Technician.
- Improved conversation context for `more`, `continue`, `source please`, and short-answer follow-ups.
- Improved routing for specific admissions eligibility questions to use `AdmissionsCatalog`.
- Added retrieval and conversation evaluation suites.
- Added knowledge expansion and data audit reporting.

## Evaluation Results

- Retrieval evaluation: 88/108 passed, 81.5%.
- Conversation evaluation: 100 scenarios, 502 turns, 0 runtime errors.
- Unit tests: 34 passed, 0 failed.

## Conversation Testing Improvements

- Source-category failures improved from 56 to 24.
- Profile-memory failures improved from 27 to 6.
- Score-saving failures improved from 22 to 3.
- Intended-program failures improved from 7 to 0.
- Computer Science typo and slang scenarios now behave much better.

## Current Limitations

- Some fallback answers can still be too long.
- Friend-score questions need a separate third-person profile model.
- Study abroad, library, academic calendar, campus life, and general services need more structured routing.
- Some scraped Arabic content contains encoding/noise issues from source extraction.
- The project is not yet officially deployed or approved for production use.

## Roadmap

- Add friend/third-person profile handling.
- Add stricter answer formatting for fallback RAG responses.
- Improve service-topic routing for library, calendar, study abroad, campus life, and general services.
- Create an admin update workflow for university data.
- Prepare production deployment on Render, Railway, VPS, or a university server.
- Run supervised testing with real students before official launch.
