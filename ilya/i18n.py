from __future__ import annotations

import re
import string
from typing import Dict, Iterable, List, Optional


ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
LATIN_RE = re.compile(r"[A-Za-z]")
ARABIC_PUNCTUATION = "،؛؟«»…ـ"
PUNCT_TABLE = str.maketrans({ch: " " for ch in string.punctuation + ARABIC_PUNCTUATION})

STREAM_SYNONYMS: Dict[str, List[str]] = {
    "scientific": [
        "scientific",
        "science",
        "science path",
        "science stream",
        "scientific stream",
        "scientific branch",
        "scince",
        "scinetific",
        "sceintific",
        "علمي",
        "العلمي",
    ],
    "literary": ["literary", "arts", "art", "humanities", "literary stream", "أدبي", "ادبي", "الأدبي"],
    "sharia": ["sharia", "shari'a", "shari", "shariah", "شرعي", "الشرعي", "شريعة"],
    "industrial": ["industrial", "industry", "technical industrial", "صناعي", "الصناعي"],
    "commercial": ["commercial", "commerce", "business branch", "تجاري", "التجاري"],
    "agricultural": ["agricultural", "agriculture", "zra3i", "زراعي", "الزراعي"],
    "hotel_vocational": [
        "hotel",
        "hospitality",
        "vocational",
        "technical vocational",
        "فندقي",
        "الفندقي",
        "مهني",
        "المهني",
    ],
    "information_technology": [
        "information technology",
        "information technology stream",
        "it stream",
        "technology stream",
        "تكنولوجيا المعلومات",
        "تكنولوجيا",
    ],
    "all_branches": ["all branches", "all streams", "all branch", "جميع الفروع", "كافة الفروع"],
}

STREAM_DISPLAY = {
    "en": {
        "scientific": "Scientific",
        "literary": "Literary / Arts",
        "sharia": "Sharia",
        "industrial": "Industrial",
        "commercial": "Commercial",
        "agricultural": "Agricultural",
        "hotel_vocational": "Hotel / Vocational",
        "information_technology": "Information Technology",
        "all_branches": "All branches",
    },
    "ar": {
        "scientific": "العلمي",
        "literary": "الأدبي",
        "sharia": "الشرعي",
        "industrial": "الصناعي",
        "commercial": "التجاري",
        "agricultural": "الزراعي",
        "hotel_vocational": "الفندقي / المهني",
        "information_technology": "تكنولوجيا المعلومات",
        "all_branches": "جميع الفروع",
    },
}

MESSAGES = {
    "welcome": {
        "en": 'Hi, I’m Ilya, your student assistant. “Ilya” means Jerusalem in an old language, and in Arabic it is إيلياء. Ask me about admissions, programs, scholarships, housing, or university procedures.',
        "ar": "مرحبًا، أنا إيلياء، مساعدك الطلابي. كلمة «إيلياء» هي اسم قديم للقدس، وتُكتب بالعربية إيلياء. اسألني عن القبول، والتخصصات، والمنح، والسكن، وإجراءات الجامعة.",
    },
    "clarify_degree_scope": {
        "en": "I can help with that. Do you want bachelor's options or diploma options?",
        "ar": "أستطيع مساعدتك بذلك. هل تريد خيارات البكالوريوس أم خيارات الدبلوم؟",
    },
    "low_confidence": {
        "en": "I’m not fully sure based on the available university information, so I’d rather not guess.",
        "ar": "لست متأكدًا بالكامل بناءً على معلومات الجامعة المتاحة، لذلك أفضل ألّا أخمّن.",
    },
    "no_info": {
        "en": "I could not find a clear answer in the available university sources.",
        "ar": "لم أجد إجابة واضحة في مصادر الجامعة المتاحة.",
    },
    "missing_score": {
        "en": "Tell me your Tawjihi or high school average first, and I’ll use it in the answer.",
        "ar": "أخبرني أولًا بمعدل التوجيهي أو الثانوية، وسأستخدمه في الإجابة.",
    },
    "missing_stream": {
        "en": "Tell me your high school stream first, such as scientific, literary, or industrial.",
        "ar": "أخبرني أولًا بفرع الثانوية، مثل العلمي أو الأدبي أو الصناعي.",
    },
    "missing_score_and_stream": {
        "en": "Tell me your Tawjihi or high school average and your high school stream first, such as scientific, literary, or industrial.",
        "ar": "أخبرني أولًا بمعدل التوجيهي أو الثانوية وبفرعك المدرسي، مثل العلمي أو الأدبي أو الصناعي.",
    },
    "missing_score_stream_and_degree": {
        "en": "To suggest suitable programs, tell me your Tawjihi or high school average, your high school stream, and whether you want bachelor's or diploma options.",
        "ar": "حتى أقترح عليك تخصصات مناسبة، أخبرني بمعدل التوجيهي أو الثانوية، وبفرعك المدرسي، وهل تريد خيارات البكالوريوس أم الدبلوم.",
    },
    "unknown_stream_policy": {
        "en": "The available university information does not clearly specify whether this stream is accepted for that option.",
        "ar": "المعلومات الجامعية المتاحة لا توضّح بشكل صريح ما إذا كان هذا الفرع مقبولًا لهذا الخيار.",
    },
    "no_matching_programs": {
        "en": "I could not find clear matching programs with the information I have so far.",
        "ar": "لم أجد برامج مطابقة بشكل واضح بناءً على المعلومات المتوفرة لدي حتى الآن.",
    },
    "saved_profile": {
        "en": "I saved that student information for this session.",
        "ar": "تم حفظ هذه المعلومات الطلابية لهذه الجلسة.",
    },
    "documents_scope": {
        "en": "I’ll focus on application documents and procedures instead of admission-score rules.",
        "ar": "سأركّز على الوثائق والإجراءات بدلًا من معدلات القبول.",
    },
    "same_language_note": {
        "en": "I’ll keep answering in English unless you switch languages.",
        "ar": "سأستمر بالإجابة بالعربية ما لم تغيّر اللغة.",
    },
    "eligibility_overview_intro": {
        "en": "I can list the published options and minimums, but I cannot tell whether you personally qualify until I know your score and stream.",
        "ar": "أستطيع أن أذكر لك الخيارات المطروحة والحدود الدنيا المنشورة، لكن لا أستطيع تأكيد أهليتك الشخصية قبل معرفة معدلك وفرعك.",
    },
    "reasoning_explanation_missing_both": {
        "en": "I did not confirm that you personally qualify yet. I only listed matching university options and their published minimums. To judge your case, I still need your Tawjihi or high school average and your stream.",
        "ar": "أنا لم أؤكد بعد أنك مؤهل شخصيًا. أنا فقط ذكرت الخيارات الجامعية المطروحة وحدودها الدنيا المنشورة. وحتى أحدد حالتك بدقة، ما زلت أحتاج إلى معدلك وفرعك.",
    },
    "reasoning_explanation_missing_score": {
        "en": "I did not confirm that you personally qualify yet. I only listed matching university options and their published minimums. To judge your case, I still need your Tawjihi or high school average.",
        "ar": "أنا لم أؤكد بعد أنك مؤهل شخصيًا. أنا فقط ذكرت الخيارات الجامعية المطروحة وحدودها الدنيا المنشورة. وحتى أحدد حالتك بدقة، ما زلت أحتاج إلى معدلك.",
    },
    "reasoning_explanation_missing_stream": {
        "en": "I did not confirm that you personally qualify yet. I only listed matching university options and their published minimums. To judge your case, I still need your high school stream.",
        "ar": "أنا لم أؤكد بعد أنك مؤهل شخصيًا. أنا فقط ذكرت الخيارات الجامعية المطروحة وحدودها الدنيا المنشورة. وحتى أحدد حالتك بدقة، ما زلت أحتاج إلى فرعك المدرسي.",
    },
    "saved_score_continue": {
        "en": "I saved your score.",
        "ar": "تم حفظ معدلك.",
    },
    "saved_stream_continue": {
        "en": "I saved your stream.",
        "ar": "تم حفظ فرعك.",
    },
    "saved_degree_continue": {
        "en": "I saved that you want a bachelor's or diploma track.",
        "ar": "تم حفظ نوع الدراسة الذي تريده.",
    },
    "ask_more_available": {
        "en": "If you want, say “more” and I’ll continue the list.",
        "ar": "إذا أردت، قل «زيدني» وسأكمل لك القائمة.",
    },
    "no_more_recommendations": {
        "en": "Those are the clearest matching options I found from the available university information.",
        "ar": "هذه هي أوضح الخيارات المطابقة التي وجدتها في معلومات الجامعة المتاحة.",
    },
    "international_requirements_unclear": {
        "en": "I do not see clear international-student requirements in the available university information, so I would rather not guess.",
        "ar": "لا أرى متطلبات واضحة خاصة بالطلبة الدوليين في معلومات الجامعة المتاحة، لذلك أفضل ألّا أخمّن.",
    },
    "reset_done": {
        "en": "Session cleared.",
        "ar": "تمت إعادة تعيين الجلسة.",
    },
}


def is_arabic(text: str) -> bool:
    return bool(ARABIC_RE.search(text or ""))


def detect_language(text: str, fallback: str = "en") -> str:
    if not text:
        return fallback
    if is_arabic(text):
        return "ar"
    if LATIN_RE.search(text or ""):
        return "en"
    return fallback


def msg(key: str, lang: str) -> str:
    return MESSAGES.get(key, {}).get(lang, MESSAGES.get(key, {}).get("en", ""))


def normalize_for_match(text: str) -> str:
    cleaned = (text or "").replace("\u0640", "").lower().translate(PUNCT_TABLE)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def tokenize(text: str) -> List[str]:
    return [token for token in normalize_for_match(text).split() if len(token) > 1]


def normalize_stream(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    normalized = normalize_for_match(value)
    for canonical, variants in STREAM_SYNONYMS.items():
        if normalized == canonical:
            return canonical
        for variant in variants:
            if normalized == normalize_for_match(variant):
                return canonical
    for canonical, variants in STREAM_SYNONYMS.items():
        for variant in variants:
            variant_norm = normalize_for_match(variant)
            if not variant_norm:
                continue
            if re.search(rf"(^|\s){re.escape(variant_norm)}($|\s)", normalized):
                return canonical
    return None


def normalize_stream_list(values: Iterable[str]) -> List[str]:
    found: List[str] = []
    for value in values:
        parts = re.split(r"[,/،\n]+", value or "")
        for part in parts:
            stream = normalize_stream(part)
            if stream and stream not in found:
                found.append(stream)
    return found


def display_stream(stream: Optional[str], lang: str) -> Optional[str]:
    if not stream:
        return None
    return STREAM_DISPLAY.get(lang, STREAM_DISPLAY["en"]).get(stream, stream)
