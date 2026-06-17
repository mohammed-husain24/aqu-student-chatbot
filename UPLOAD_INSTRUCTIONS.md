# Upload Instructions

This folder is the clean GitHub-ready version of the Ilya supervisor-demo project.

Upload the contents of this folder to GitHub, not the whole old working project directory.

## Important Safety Notes

- Do not upload `code.env`.
- Do not upload `.env`.
- Do not upload `.cache/`, session files, logs, or local IDE folders.
- Do not upload any file containing real API keys or private credentials.

## After Cloning

1. Create a Python virtual environment.
2. Install dependencies with `pip install -r requirements.txt`.
3. Copy `.env.example` to `.env`.
4. Add your own API key only in `.env` if you want optional LLM support.
5. Keep `ILYA_LLM_PROVIDER=none` for local deterministic mode without an API key.
6. Run the app with `python app.py`.
7. Open `http://127.0.0.1:5000`.

## Project Status

Project: Ilya – Al-Quds University Student Assistant

Version: `0.1.0-supervisor-demo`

Status: Supervisor Demo / Pilot Candidate

This package is intended for manual GitHub upload and supervisor review. It is not yet an official production deployment.
