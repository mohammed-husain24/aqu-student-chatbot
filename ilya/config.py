from __future__ import annotations

import os
import secrets
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv
except Exception:  # pragma: no cover - optional dependency
    load_dotenv = None


def _bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class AppConfig:
    app_dir: Path
    data_dir: Path
    cache_dir: Path
    index_dir: Path
    session_dir: Path
    secret_key: str
    host: str
    port: int
    debug: bool
    log_level: str
    history_limit: int
    embedding_model: str
    embeddings_enabled: bool
    retrieval_top_k: int
    retrieval_semantic_weight: float
    retrieval_keyword_weight: float
    retrieval_low_confidence_threshold: float
    session_backend: str
    session_cookie_name: str
    session_cookie_secure: bool
    llm_provider: str
    llm_model: str
    llm_timeout_seconds: int
    groq_api_key: str
    openai_api_key: str
    openai_base_url: str
    groq_base_url: str

    @classmethod
    def from_env(cls, app_dir: Path) -> "AppConfig":
        if load_dotenv is not None:
            load_dotenv(app_dir / ".env")
            load_dotenv(app_dir / "code.env")

        cache_dir = Path(os.getenv("ILYA_CACHE_DIR", app_dir / ".cache")).resolve()
        index_dir = Path(os.getenv("ILYA_INDEX_DIR", cache_dir / "index")).resolve()
        session_dir = Path(os.getenv("ILYA_SESSION_DIR", cache_dir / "sessions")).resolve()

        secret_key = os.getenv("SECRET_KEY") or os.getenv("ILYA_SECRET_KEY") or secrets.token_urlsafe(32)
        llm_provider = os.getenv("ILYA_LLM_PROVIDER", "").strip().lower()
        if not llm_provider:
            llm_provider = "groq" if os.getenv("GROQ_API_KEY") else "none"

        return cls(
            app_dir=app_dir,
            data_dir=Path(os.getenv("ILYA_DATA_DIR", app_dir / "data")).resolve(),
            cache_dir=cache_dir,
            index_dir=index_dir,
            session_dir=session_dir,
            secret_key=secret_key,
            host=os.getenv("HOST", os.getenv("ILYA_HOST", "0.0.0.0")),
            port=int(os.getenv("PORT", os.getenv("ILYA_PORT", "5000"))),
            debug=_bool_env("FLASK_DEBUG", False),
            log_level=os.getenv("ILYA_LOG_LEVEL", "INFO").upper(),
            history_limit=int(os.getenv("ILYA_HISTORY_LIMIT", "24")),
            embedding_model=os.getenv(
                "ILYA_EMBEDDING_MODEL",
                "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            ),
            embeddings_enabled=_bool_env("ILYA_EMBEDDINGS_ENABLED", True),
            retrieval_top_k=int(os.getenv("ILYA_RETRIEVAL_TOP_K", "6")),
            retrieval_semantic_weight=float(os.getenv("ILYA_RETRIEVAL_SEMANTIC_WEIGHT", "0.68")),
            retrieval_keyword_weight=float(os.getenv("ILYA_RETRIEVAL_KEYWORD_WEIGHT", "0.32")),
            retrieval_low_confidence_threshold=float(
                os.getenv("ILYA_RETRIEVAL_LOW_CONFIDENCE_THRESHOLD", "0.38")
            ),
            session_backend=os.getenv("ILYA_SESSION_BACKEND", "filesystem").strip().lower(),
            session_cookie_name=os.getenv("ILYA_SESSION_COOKIE_NAME", "ilya_session"),
            session_cookie_secure=_bool_env("ILYA_SESSION_COOKIE_SECURE", False),
            llm_provider=llm_provider,
            llm_model=os.getenv("ILYA_LLM_MODEL", os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")),
            llm_timeout_seconds=int(os.getenv("ILYA_LLM_TIMEOUT_SECONDS", "20")),
            groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
            openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
            openai_base_url=os.getenv("ILYA_OPENAI_BASE_URL", "https://api.openai.com/v1"),
            groq_base_url=os.getenv("ILYA_GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
        )
