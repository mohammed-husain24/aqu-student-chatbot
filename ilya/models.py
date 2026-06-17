from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class SourceLink:
    label: str
    href: str
    source_path: str = ""
    title: str = ""

    def to_dict(self) -> Dict[str, str]:
        return {
            "label": self.label,
            "href": self.href,
            "source_path": self.source_path,
            "title": self.title,
        }


@dataclass
class RetrievedChunk:
    text: str
    source_path: str
    source_url: Optional[str]
    title: str
    language: str
    doc_type: str
    score: float
    semantic_score: float = 0.0
    lexical_score: float = 0.0
    overlap_count: int = 0
    term: Optional[str] = None


@dataclass
class ProgramEntry:
    degree_type: str
    campus: str
    faculty: str
    specialization: str
    minimum_average: Optional[float]
    accepted_streams: List[str]
    raw_stream_text: str
    special_conditions: str
    source_path: str
    source_url: Optional[str]
    academic_term: Optional[str]
    language: str
    aliases: List[str] = field(default_factory=list)
    catalog_group: str = ""

    def searchable_text(self) -> str:
        parts = [
            self.degree_type,
            self.campus,
            self.faculty,
            self.specialization,
            self.raw_stream_text,
            self.special_conditions,
            self.catalog_group,
            " ".join(self.aliases),
        ]
        return " ".join(part for part in parts if part).strip()

    def display_name(self) -> str:
        if self.faculty and self.specialization:
            return f"{self.faculty} - {self.specialization}"
        return self.specialization or self.faculty or self.campus

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class StudentProfile:
    name: Optional[str] = None
    tawjihi_score: Optional[float] = None
    high_school_average: Optional[float] = None
    stream: Optional[str] = None
    stream_label: Optional[str] = None
    certificate_type: Optional[str] = None
    intended_faculty: Optional[str] = None
    intended_program: Optional[str] = None
    language_preference: Optional[str] = None
    student_origin: Optional[str] = None
    degree_interest: Optional[str] = None

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "StudentProfile":
        if not data:
            return cls()
        return cls(**{k: data.get(k) for k in cls.__dataclass_fields__.keys()})

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def merge(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        changed: Dict[str, Any] = {}
        for key, value in updates.items():
            if value in (None, "", []):
                continue
            if getattr(self, key) != value:
                setattr(self, key, value)
                changed[key] = value
        return changed


@dataclass
class AnswerPayload:
    answer: str
    sources: List[SourceLink]
    confidence: str
    language: str
    needs_clarification: bool = False
    profile_updates: Dict[str, Any] = field(default_factory=dict)
    pending_clarification: Optional[Dict[str, Any]] = None
    conversation_context: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "answer": self.answer,
            "sources": [source.to_dict() for source in self.sources],
            "confidence": self.confidence,
            "language": self.language,
            "needs_clarification": self.needs_clarification,
            "profile_updates": self.profile_updates,
        }
