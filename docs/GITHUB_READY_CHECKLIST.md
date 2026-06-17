# GitHub Ready Checklist

- [x] No real secrets in example environment files.
- [x] `.env.example` exists.
- [x] `code.env.example` uses placeholders only.
- [x] `.gitignore` excludes local secrets, cache files, session files, logs, and build folders.
- [x] README updated for GitHub/demo use.
- [x] Unit tests passing.
- [x] Retrieval evaluation report available.
- [x] Conversation evaluation reports available.
- [x] Cache/session/index files excluded from Git.
- [x] App can run locally with `python app.py`.
- [x] Supervisor demo guide included.
- [x] Known limitations documented.
- [ ] Verify with local Git that ignored secret files were never committed.
- [ ] Push only after confirming `git status` does not include `.env`, `code.env`, `.cache/`, or session files.
