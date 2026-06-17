from __future__ import annotations

import json
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

from flask import Request, Response, session


@dataclass
class SessionState:
    student_profile: Dict[str, Any]
    recent_turns: list
    ui_language: str
    pending_clarification: Dict[str, Any]
    conversation_context: Dict[str, Any]
    session_id: str = ""

    @classmethod
    def empty(cls) -> "SessionState":
        return cls(student_profile={}, recent_turns=[], ui_language="en", pending_clarification={}, conversation_context={})

    def to_dict(self) -> Dict[str, Any]:
        return {
            "student_profile": self.student_profile,
            "recent_turns": self.recent_turns,
            "ui_language": self.ui_language,
            "pending_clarification": self.pending_clarification,
            "conversation_context": self.conversation_context,
        }


class BaseSessionStore:
    def load(self, request: Request) -> SessionState:
        raise NotImplementedError

    def save(self, response: Response, state: SessionState) -> None:
        raise NotImplementedError

    def clear(self, response: Response, state: SessionState | None = None) -> None:
        raise NotImplementedError


class CookieSessionStore(BaseSessionStore):
    def load(self, request: Request) -> SessionState:
        data = session.get("ilya_state") or {}
        state = SessionState.empty()
        state.student_profile = data.get("student_profile", {})
        state.recent_turns = data.get("recent_turns", [])
        state.ui_language = data.get("ui_language", "en")
        state.pending_clarification = data.get("pending_clarification", {})
        state.conversation_context = data.get("conversation_context", {})
        return state

    def save(self, response: Response, state: SessionState) -> None:
        session["ilya_state"] = state.to_dict()
        session.modified = True

    def clear(self, response: Response, state: SessionState | None = None) -> None:
        session.pop("ilya_state", None)
        session.modified = True


class FileSessionStore(BaseSessionStore):
    def __init__(self, session_dir: Path, cookie_name: str, cookie_secure: bool) -> None:
        self.session_dir = session_dir
        self.cookie_name = cookie_name
        self.cookie_secure = cookie_secure
        self.session_dir.mkdir(parents=True, exist_ok=True)
    def _path_for(self, sid: str) -> Path:
        return self.session_dir / f"{sid}.json"

    def load(self, request: Request) -> SessionState:
        sid = request.cookies.get(self.cookie_name) or secrets.token_urlsafe(24)
        path = self._path_for(sid)
        if not path.exists():
            state = SessionState.empty()
            state.session_id = sid
            return state
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            state = SessionState.empty()
            state.session_id = sid
            return state
        state = SessionState.empty()
        state.student_profile = data.get("student_profile", {})
        state.recent_turns = data.get("recent_turns", [])
        state.ui_language = data.get("ui_language", "en")
        state.pending_clarification = data.get("pending_clarification", {})
        state.conversation_context = data.get("conversation_context", {})
        state.session_id = sid
        return state

    def save(self, response: Response, state: SessionState) -> None:
        sid = state.session_id or secrets.token_urlsafe(24)
        state.session_id = sid
        path = self._path_for(sid)
        path.write_text(json.dumps(state.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        response.set_cookie(
            self.cookie_name,
            sid,
            httponly=True,
            samesite="Lax",
            secure=self.cookie_secure,
        )

    def clear(self, response: Response, state: SessionState | None = None) -> None:
        sid = state.session_id if state else ""
        if sid:
            path = self._path_for(sid)
            if path.exists():
                try:
                    path.unlink()
                except OSError:
                    pass
        response.delete_cookie(self.cookie_name)


def build_session_store(backend: str, session_dir: Path, cookie_name: str, cookie_secure: bool) -> BaseSessionStore:
    if backend == "cookie":
        return CookieSessionStore()
    return FileSessionStore(session_dir=session_dir, cookie_name=cookie_name, cookie_secure=cookie_secure)
