from __future__ import annotations

from pathlib import Path

def create_app():
    from flask import Flask

    from .admissions import AdmissionsCatalog
    from .answering import IlyaAssistant
    from .config import AppConfig
    from .knowledge import KnowledgeBase
    from .logging_utils import configure_logging
    from .providers import GroundedLLMClient
    from .retrieval import Retriever
    from .session_store import build_session_store
    from .web import bp

    app_dir = Path(__file__).resolve().parent.parent
    config = AppConfig.from_env(app_dir)
    configure_logging(config.log_level)

    app = Flask(
        __name__,
        template_folder=str(config.app_dir / "templates"),
        static_folder=str(config.app_dir / "static"),
    )
    app.secret_key = config.secret_key
    app.config["JSON_AS_ASCII"] = False

    knowledge = KnowledgeBase(config)
    catalog = AdmissionsCatalog(config)
    retriever = Retriever(knowledge, config)
    llm_client = GroundedLLMClient(config)
    assistant = IlyaAssistant(config=config, retriever=retriever, catalog=catalog, llm_client=llm_client)
    session_store = build_session_store(
        backend=config.session_backend,
        session_dir=config.session_dir,
        cookie_name=config.session_cookie_name,
        cookie_secure=config.session_cookie_secure,
    )

    app.extensions["ilya_services"] = {
        "config": config,
        "knowledge": knowledge,
        "catalog": catalog,
        "retriever": retriever,
        "llm_client": llm_client,
        "assistant": assistant,
        "session_store": session_store,
    }
    app.register_blueprint(bp)
    return app
