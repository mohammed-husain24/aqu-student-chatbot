# Ilya – Al-Quds University Student Assistant

Ilya is an Arabic/English AI student assistant chatbot for Al-Quds University. It uses Retrieval-Augmented Generation (RAG), a local university knowledge base, and structured admissions logic to answer student questions about admissions, programs, eligibility, scholarships, housing, registration, library services, campus life, and international opportunities.

Status: Supervisor Demo / Pilot Candidate. This is a serious progress/demo version, not a final official university deployment.

## Main Features

- Arabic and English chat support.
- Session-based student profile memory.
- Tawjihi score, high school average, and stream handling.
- Palestinian high school stream normalization.
- Program alias handling for common terms such as `CS`, `comp science`, `computer scince`, `علم حاسوب`, and `علوم الحاسوب`.
- Structured `AdmissionsCatalog` eligibility checks for published program minimums and accepted streams.
- Source-grounded answers with citations.
- Local fallback answer mode when an LLM API key is not configured.
- Optional Groq or OpenAI-compatible grounded answer writing.
- Web UI branded around Ilya / إيلياء.

## Tech Stack

- Python
- Flask
- Sentence Transformers
- NumPy
- scikit-learn
- Requests
- BeautifulSoup
- PyPDF2
- HTML/CSS/JavaScript
- Local filesystem knowledge base
- Optional Groq/OpenAI-compatible LLM provider

## Architecture Overview

- `app.py`: thin Flask entrypoint.
- `ilya/config.py`: environment-driven configuration.
- `ilya/knowledge.py`: loads local/scraped university content and builds the knowledge index.
- `ilya/retrieval.py`: hybrid semantic + keyword retrieval.
- `ilya/admissions.py`: parses structured admissions/program data into `ProgramEntry` records.
- `ilya/profile.py`: extracts student profile details from chat messages.
- `ilya/answering.py`: main answer router and response composer.
- `ilya/session_store.py`: session-backed memory.
- `ilya/providers.py`: optional grounded LLM integration.
- `ilya/web.py`: Flask routes and API endpoints.
- `templates/` and `static/`: chat UI.
- `data/`: local university data and scraped content used by the demo.
- `tests/`: unit, retrieval, and conversation evaluation suites.

## Local Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Copy the environment template:

```bash
copy .env.example .env
```

For local deterministic mode, keep:

```env
ILYA_LLM_PROVIDER=none
```

For optional Groq support, set:

```env
ILYA_LLM_PROVIDER=groq
GROQ_API_KEY=your-key-here
ILYA_LLM_MODEL=llama-3.1-8b-instant
```

Run the app:

```bash
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

Health check:

```text
http://127.0.0.1:5000/healthz
```

## Running Tests

Unit tests:

```bash
python -m unittest discover -s tests
```

Retrieval evaluation:

```bash
python tests/evaluation/evaluate_retrieval.py
```

Conversation evaluation:

```bash
python tests/conversation_eval/run_conversation_tests.py
```

## Current Evaluation Results

- Retrieval evaluation: 88/108 passed, 81.5%.
- Conversation evaluation: 100 scenarios, 502 turns, 0 runtime errors.
- Unit tests: 34 passed, 0 failed.
- Source-category failures improved from 56 to 24.
- Profile-memory failures improved from 27 to 6.
- Score-saving failures improved from 22 to 3.
- Intended-program failures improved from 7 to 0.

## Known Limitations

- Some fallback RAG answers can still be too long.
- Friend-score questions need separate third-person profile handling.
- Study abroad, library, academic calendar, campus life, and general services need more structured routing.
- The chatbot is grounded in available local university data; missing or unclear official data may produce low-confidence answers.
- This version is not yet an official production deployment.

## Deployment Notes

The app exposes a WSGI object as `app:app`.

Example server commands:

```bash
waitress-serve app:app
```

```bash
gunicorn app:app
```

Before production deployment, configure real environment variables on the hosting platform and do not commit `.env`, `code.env`, cache files, session files, or API keys.

## Documentation

- Supervisor demo guide: `docs/SUPERVISOR_DEMO_GUIDE.md`
- Release notes: `docs/RELEASE_NOTES_v0.1.0-supervisor-demo.md`
- GitHub checklist: `docs/GITHUB_READY_CHECKLIST.md`
- Deployment checklist: `docs/DEPLOYMENT_READINESS.md`
- Evaluation summaries: `docs/evaluation/`
