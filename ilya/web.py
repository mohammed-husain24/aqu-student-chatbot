from __future__ import annotations

from typing import Any, Dict, List

from flask import Blueprint, Response, abort, current_app, jsonify, make_response, redirect, render_template, request

from .knowledge import extract_url_from_text
from .models import StudentProfile
from .session_store import SessionState


bp = Blueprint("ilya", __name__)


def _services() -> Dict[str, Any]:
    return current_app.extensions["ilya_services"]


def _preferred_language() -> str:
    header = (request.headers.get("Accept-Language") or "").lower()
    if header.startswith("ar"):
        return "ar"
    return "en"


def _ui_strings(language: str) -> Dict[str, Any]:
    if language == "ar":
        return {
            "lang": "ar",
            "dir": "rtl",
            "page_title": "إيلياء | جامعة القدس",
            "uni_title": "جامعة القدس",
            "assistant_name": "إيلياء",
            "assistant_subtitle": "المساعد الطلابي",
            "intro_badge": "إيلياء | Ilya",
            "intro_text": "إيلياء مساعد طلابي ذكي لجامعة القدس، يساعدك في القبول، والتخصصات، والمنح، والسكن، والإجراءات الجامعية.",
            "placeholder": "اكتب سؤالك هنا...",
            "send": "اسأل",
            "reset": "إعادة تعيين",
            "sources": "المصادر",
            "confidence": "الثقة",
            "footer": "إجابات إيلياء مبنية على معلومات الجامعة المتاحة وتوضح عدم اليقين عند الحاجة.",
            "quick_chips": [
                {"label": "القبول", "question": "كيف أقدّم طلب قبول؟"},
                {"label": "التخصصات", "question": "ما هي التخصصات المطروحة؟"},
                {"label": "المنح", "question": "هل توجد منح أو مساعدات مالية؟"},
                {"label": "السكن", "question": "أخبرني عن السكن الجامعي."},
            ],
        }
    return {
        "lang": "en",
        "dir": "ltr",
        "page_title": "Ilya | Al-Quds University",
        "uni_title": "Al-Quds University",
        "assistant_name": "Ilya",
        "assistant_subtitle": "Student Assistant",
        "intro_badge": "Ilya | إيلياء",
        "intro_text": "Ilya is Al-Quds University’s student assistant for admissions, programs, scholarships, housing, and university procedures.",
        "placeholder": "Type your question...",
        "send": "Ask",
        "reset": "Reset",
        "sources": "Sources",
        "confidence": "Confidence",
        "footer": "Ilya keeps answers grounded in available university information and says clearly when something is uncertain.",
        "quick_chips": [
            {"label": "Admissions", "question": "How can I apply for admission?"},
            {"label": "Programs", "question": "What programs are offered?"},
            {"label": "Scholarships", "question": "Are there scholarships or financial aid options?"},
            {"label": "Housing", "question": "Tell me about university housing."},
        ],
    }


def _load_state() -> SessionState:
    store = _services()["session_store"]
    return store.load(request)


def _ensure_welcome(state: SessionState) -> None:
    assistant = _services()["assistant"]
    if state.recent_turns:
        return
    language = state.ui_language or _preferred_language()
    state.ui_language = language
    state.recent_turns.append(
        {
            "role": "assistant",
            "text": assistant.welcome_message(language),
            "sources": [],
            "confidence": "high",
        }
    )


def _trim_turns(state: SessionState) -> None:
    limit = int(_services()["config"].history_limit)
    state.recent_turns = state.recent_turns[-limit:]


def _append_exchange(state: SessionState, question: str, payload: Dict[str, Any]) -> None:
    state.recent_turns.append({"role": "user", "text": question, "sources": [], "confidence": ""})
    state.recent_turns.append(
        {
            "role": "assistant",
            "text": payload["answer"],
            "sources": payload["sources"],
            "confidence": payload["confidence"],
        }
    )
    _trim_turns(state)


def _process_question(state: SessionState, question: str) -> Dict[str, Any]:
    assistant = _services()["assistant"]
    profile = StudentProfile.from_dict(state.student_profile)
    answer = assistant.respond(
        query=question,
        profile=profile,
        ui_language=state.ui_language or _preferred_language(),
        pending_clarification=state.pending_clarification,
        conversation_context=state.conversation_context,
    )
    profile.merge(answer.profile_updates)
    state.student_profile = profile.to_dict()
    state.ui_language = answer.language
    state.pending_clarification = answer.pending_clarification or {}
    if answer.conversation_context is not None:
        state.conversation_context = answer.conversation_context
    payload = answer.to_dict()
    _append_exchange(state, question, payload)
    return payload


@bp.route("/", methods=["GET", "POST"])
def chat() -> Response:
    state = _load_state()
    _ensure_welcome(state)

    if request.method == "POST":
        question = (request.form.get("question") or "").strip()
        if question:
            _process_question(state, question)

    ui = _ui_strings(state.ui_language or _preferred_language())
    response = make_response(render_template("chat.html", turns=state.recent_turns, ui=ui))
    _services()["session_store"].save(response, state)
    return response


@bp.route("/api/ask", methods=["POST"])
def api_ask() -> Response:
    state = _load_state()
    _ensure_welcome(state)
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()
    if not question:
        payload = {
            "answer": "Please type a question." if (state.ui_language or "en") == "en" else "الرجاء كتابة سؤال.",
            "sources": [],
            "confidence": "low",
            "language": state.ui_language or "en",
            "needs_clarification": False,
            "profile_updates": {},
            "ok": False,
        }
        response = make_response(jsonify(payload), 200)
        _services()["session_store"].save(response, state)
        return response

    payload = _process_question(state, question)
    payload["ok"] = True
    response = make_response(jsonify(payload), 200)
    _services()["session_store"].save(response, state)
    return response


@bp.route("/reset", methods=["POST"])
def reset_chat() -> Response:
    state = _load_state()
    response = make_response(("", 204))
    _services()["session_store"].clear(response, state)
    return response


@bp.route("/healthz", methods=["GET"])
def healthz() -> Response:
    services = _services()
    payload = {
        "status": "ok",
        "knowledge_chunks": len(services["knowledge"].chunks),
        "program_entries": len(services["catalog"].programs),
        "llm_enabled": services["llm_client"].enabled(),
    }
    return jsonify(payload)


@bp.route("/source/<path:rel_path>", methods=["GET"])
def view_source(rel_path: str) -> Response:
    knowledge = _services()["knowledge"]
    try:
        raw = knowledge.read_source(rel_path)
    except Exception:
        abort(404)

    url = extract_url_from_text(raw)
    if url:
        return redirect(url)
    return Response(f"<pre style='white-space:pre-wrap;font-family:system-ui'>{raw}</pre>", mimetype="text/html")
