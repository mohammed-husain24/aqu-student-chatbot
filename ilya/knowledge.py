from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from bs4 import BeautifulSoup

from .config import AppConfig
from .i18n import detect_language, is_arabic

try:
    import PyPDF2
except Exception:  # pragma: no cover - optional dependency
    PyPDF2 = None

try:
    from sentence_transformers import SentenceTransformer
except Exception:  # pragma: no cover - optional dependency
    SentenceTransformer = None


LOGGER = logging.getLogger(__name__)

CACHE_SCHEMA_VERSION = "2026-06-03-knowledge-quality-1"

BOILERPLATE_PATTERNS = [
    r"^url:\s*https?://",
    r"^menu$",
    r"close panel",
    r"skip to content",
    r"latest announcements$",
    r"^×",
]

SECTION_BREAKERS = [
    "latest announcements",
    "menu",
    "close panel",
    "أحدث الإعلانات",
]

SOURCE_PRIORS = {
    "admissions_catalog": 0.28,
    "admissions_policy": 0.2,
    "procedure": 0.16,
    "scholarship": 0.18,
    "housing": 0.18,
    "academic_calendar": 0.12,
    "student_services": 0.12,
    "student_affairs": 0.12,
    "international": 0.1,
    "library": 0.08,
    "career": 0.08,
    "campus_life": 0.08,
    "faculty": 0.02,
    "general": 0.0,
    "news": -0.7,
    "academic_staff": -1.1,
}


def extract_url_from_text(text: str) -> Optional[str]:
    match = re.search(r"\bURL:\s*(https?://\S+)", text or "")
    return match.group(1) if match else None


def safe_join_data_dir(data_dir: Path, rel_path: str) -> Path:
    full = (data_dir / rel_path).resolve()
    if not str(full).startswith(str(data_dir.resolve())):
        raise ValueError("Unsafe path")
    return full


def _read_text_from_file(path: Path) -> str:
    ext = path.suffix.lower()
    try:
        if ext in {".txt", ".md"}:
            return path.read_text(encoding="utf-8", errors="ignore")
        if ext in {".html", ".htm"}:
            soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="ignore"), "html.parser")
            for tag in soup(["script", "style", "noscript"]):
                tag.decompose()
            return soup.get_text(separator="\n", strip=True)
        if ext == ".pdf" and PyPDF2 is not None:
            text_parts: List[str] = []
            with path.open("rb") as handle:
                reader = PyPDF2.PdfReader(handle)
                for page in reader.pages:
                    try:
                        text_parts.append(page.extract_text() or "")
                    except Exception:
                        continue
            return "\n".join(text_parts)
    except Exception:
        LOGGER.exception("Failed reading %s", path)
    return ""


def _classify_doc_type(rel_path: str) -> str:
    path = rel_path.lower().replace("\\", "/")
    if "academic-staff" in path or "staff" in path:
        return "academic_staff"
    if "news" in path or "announcements" in path or "announcnments" in path or "category" in path:
        return "news"
    if "offered-programs" in path:
        return "admissions_catalog"
    if "accepted-certificates" in path:
        return "admissions_policy"
    if "admission-bulletin" in path or "admissiondiploma" in path:
        return "admissions_policy"
    if "academic-calendar" in path or "calendar" in path:
        return "academic_calendar"
    if path.endswith("en_admissions-registration.txt") or path.endswith("ar_admissions-registration-ar.txt") or path.endswith("ar_admissions-registration-ar_admissions-ar.txt"):
        return "general"
    if "document-issuance" in path or "admission-fees" in path or "registration-forms" in path or "card-payment" in path or "free-enrollment-application" in path:
        return "procedure"
    if "registration-ar_registration-ar" in path or "registration-ar_registration-" in path:
        return "procedure"
    if "scholar" in path:
        return "scholarship"
    if "housing" in path or "residence" in path:
        return "housing"
    if "student-affairs" in path or "deanship-of-student" in path:
        return "student_affairs"
    if "student-services" in path or "campus-facilities" in path or "our_services" in path:
        return "student_services"
    if "international" in path or "exchange" in path:
        return "international"
    if "library" in path:
        return "library"
    if "career" in path or "employment" in path:
        return "career"
    if "life-at-aqu" in path or "campus-life" in path:
        return "campus_life"
    if "facult" in path or "medicine" in path or "public-health" in path or "science-technology" in path:
        return "faculty"
    return "general"


def _is_heading(line: str) -> bool:
    stripped = line.strip()
    if not stripped or len(stripped) > 110:
        return False
    if stripped.lower().startswith("url:"):
        return False
    if stripped.endswith(":") and len(stripped.split()) <= 10:
        return True
    if re.fullmatch(r"[A-Z0-9&'’/\-\s]{4,}", stripped) and len(stripped.split()) <= 8:
        return True
    if is_arabic(stripped) and len(stripped.split()) <= 8 and not re.search(r"[\.،:؛]", stripped):
        return True
    return False


def _normalize_line(line: str) -> str:
    return re.sub(r"\s+", " ", (line or "").strip())


def _is_boilerplate(line: str) -> bool:
    lowered = line.lower().strip()
    if not lowered:
        return True
    return any(re.search(pattern, lowered, re.IGNORECASE) for pattern in BOILERPLATE_PATTERNS)


def _clean_lines(text: str) -> List[str]:
    lines: List[str] = []
    previous = ""
    for raw_line in (text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = _normalize_line(raw_line)
        if not line or _is_boilerplate(line):
            continue
        if any(marker in line.lower() for marker in SECTION_BREAKERS):
            break
        if line == previous:
            continue
        lines.append(line)
        previous = line
    return lines


def _extract_title(lines: List[str], rel_path: str) -> str:
    for line in lines[:6]:
        if line and not line.lower().startswith("url:"):
            return line
    return Path(rel_path).stem.replace("_", " ")


def _extract_term(text: str) -> Optional[str]:
    match = re.search(
        r"(?:(?:first|second)\s+semester\s+\d{4}/\d{4}|ب(?:الفصل|رامج).{0,40}\d{4}/\d{4}|العام\s+\d{4}/\d{4})",
        text,
        re.IGNORECASE,
    )
    if match:
        return match.group(0).strip()
    return None


def _chunk_lines(lines: List[str], title: str, max_chars: int = 900, overlap_lines: int = 2) -> List[Tuple[str, str]]:
    chunks: List[Tuple[str, str]] = []
    current_title = title
    current_lines: List[str] = []
    current_len = 0

    def flush() -> None:
        nonlocal current_lines, current_len
        if not current_lines:
            return
        chunk_text = "\n".join(current_lines).strip()
        if chunk_text:
            chunks.append((current_title, chunk_text))
        if overlap_lines and current_lines:
            current_lines = current_lines[-overlap_lines:]
            current_len = sum(len(line) for line in current_lines)
        else:
            current_lines = []
            current_len = 0

    for line in lines:
        if _is_heading(line):
            if current_lines and current_len >= 220:
                flush()
            current_title = line
            if not current_lines:
                current_lines = [line]
                current_len = len(line)
                continue

        current_lines.append(line)
        current_len += len(line)
        if current_len >= max_chars:
            flush()

    if current_lines:
        chunk_text = "\n".join(current_lines).strip()
        if chunk_text:
            chunks.append((current_title, chunk_text))
    return chunks


class KnowledgeBase:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.index_dir = config.index_dir
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self._chunks: List[Dict[str, Any]] = []
        self._embeddings: Optional[np.ndarray] = None
        self._model: Any = None
        self._load_or_build()

    @property
    def chunks(self) -> List[Dict[str, Any]]:
        return self._chunks

    @property
    def embeddings(self) -> Optional[np.ndarray]:
        return self._embeddings

    def _manifest_signature(self) -> str:
        items: List[str] = [CACHE_SCHEMA_VERSION, self.config.embedding_model, str(self.config.embeddings_enabled)]
        for path in sorted(self.config.data_dir.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix.lower() not in {".txt", ".md", ".html", ".htm", ".pdf"}:
                continue
            stat = path.stat()
            items.append(f"{path.relative_to(self.config.data_dir)}:{stat.st_size}:{int(stat.st_mtime)}")
        return hashlib.sha256("\n".join(items).encode("utf-8")).hexdigest()

    def _cache_paths(self) -> Dict[str, Path]:
        return {
            "manifest": self.index_dir / "manifest.json",
            "chunks": self.index_dir / "chunks.json",
            "embeddings": self.index_dir / "embeddings.npy",
        }

    def _load_or_build(self) -> None:
        signature = self._manifest_signature()
        paths = self._cache_paths()
        if self._can_load_cache(signature, paths):
            self._load_cache(paths)
            LOGGER.info("Loaded knowledge index from cache with %s chunks", len(self._chunks))
            return

        self._chunks = self._build_chunks()
        if self.config.embeddings_enabled and SentenceTransformer is not None and self._chunks:
            try:
                self._model = SentenceTransformer(self.config.embedding_model)
                texts = [chunk["text"] for chunk in self._chunks]
                embeddings = self._model.encode(texts, normalize_embeddings=True)
                self._embeddings = np.asarray(embeddings, dtype="float32")
            except Exception:
                LOGGER.exception("Embedding build failed; falling back to keyword-only retrieval")
                self._embeddings = None
        else:
            self._embeddings = None

        paths["chunks"].write_text(json.dumps(self._chunks, ensure_ascii=False, indent=2), encoding="utf-8")
        if self._embeddings is not None:
            np.save(paths["embeddings"], self._embeddings)
        elif paths["embeddings"].exists():
            paths["embeddings"].unlink()
        paths["manifest"].write_text(json.dumps({"signature": signature}, indent=2), encoding="utf-8")
        LOGGER.info("Built knowledge index with %s chunks", len(self._chunks))

    def _can_load_cache(self, signature: str, paths: Dict[str, Path]) -> bool:
        if not paths["manifest"].exists() or not paths["chunks"].exists():
            return False
        try:
            manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
        except Exception:
            return False
        if manifest.get("signature") != signature:
            return False
        if self.config.embeddings_enabled and SentenceTransformer is not None:
            return paths["embeddings"].exists()
        return True

    def _load_cache(self, paths: Dict[str, Path]) -> None:
        self._chunks = json.loads(paths["chunks"].read_text(encoding="utf-8"))
        if self.config.embeddings_enabled and SentenceTransformer is not None and paths["embeddings"].exists():
            self._embeddings = np.load(paths["embeddings"])
        else:
            self._embeddings = None

    def _build_chunks(self) -> List[Dict[str, Any]]:
        docs: List[Dict[str, Any]] = []
        for path in sorted(self.config.data_dir.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix.lower() not in {".txt", ".md", ".html", ".htm", ".pdf"}:
                continue
            raw_text = _read_text_from_file(path)
            if not raw_text:
                continue
            rel_path = str(path.relative_to(self.config.data_dir)).replace("\\", "/")
            source_url = extract_url_from_text(raw_text)
            cleaned_lines = _clean_lines(raw_text)
            if not cleaned_lines:
                continue
            title = _extract_title(cleaned_lines, rel_path)
            term = _extract_term("\n".join(cleaned_lines[:24]))
            doc_type = _classify_doc_type(rel_path)
            language = detect_language("\n".join(cleaned_lines[:10]))
            for chunk_title, chunk_text in _chunk_lines(cleaned_lines, title=title):
                docs.append(
                    {
                        "text": chunk_text,
                        "source_path": rel_path,
                        "source_url": source_url,
                        "title": chunk_title or title,
                        "language": language,
                        "doc_type": doc_type,
                        "term": term,
                        "source_weight": SOURCE_PRIORS.get(doc_type, 0.0),
                    }
                )
        return docs

    def encode_query(self, query: str) -> Optional[np.ndarray]:
        if self._embeddings is None or not query.strip():
            return None
        if self._model is None and SentenceTransformer is not None:
            try:
                self._model = SentenceTransformer(self.config.embedding_model)
            except Exception:
                LOGGER.exception("Embedding model load failed during query encoding")
                return None
        if self._model is None:
            return None
        try:
            embedding = self._model.encode([query], normalize_embeddings=True)
            return np.asarray(embedding, dtype="float32")[0]
        except Exception:
            LOGGER.exception("Query embedding failed")
            return None

    def read_source(self, rel_path: str) -> str:
        full_path = safe_join_data_dir(self.config.data_dir, rel_path)
        return full_path.read_text(encoding="utf-8", errors="ignore")
