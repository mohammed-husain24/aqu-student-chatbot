# Deployment Readiness

This project is demo-ready but not fully production-deployed yet.

## Completed

- Local Flask app is working.
- Web chat UI is working.
- Retrieval system is working.
- Sentence Transformer embedding/index pipeline is working.
- AdmissionsCatalog eligibility logic is working.
- Source links and citations are supported.
- Arabic and English support are implemented.
- Session memory is implemented.
- Retrieval evaluation suite exists.
- Conversation evaluation suite exists.
- Supervisor demo documentation exists.

## Still Needed Before Official Deployment

- Production hosting setup.
- Server environment variables configured securely.
- HTTPS/domain setup.
- Production logging and monitoring.
- Rate limiting and abuse protection.
- Admin process for updating university data.
- Clear process for rebuilding the index after data updates.
- Supervisor and university approval.
- Final testing with real students.
- Privacy review for session memory and logs.

## Suggested Deployment Targets

- Render
- Railway
- VPS with `waitress` or `gunicorn`
- University-managed server

## Production Notes

- Do not deploy with real keys in files.
- Set secrets through the hosting provider's environment variable dashboard.
- Keep `.cache/`, sessions, and logs out of Git.
- Use `/healthz` for service health checks.
