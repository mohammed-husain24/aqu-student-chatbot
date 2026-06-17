# scrape_alquds.py
#
# Scrapes selected Al-Quds University pages (admissions, scholarships,
# housing, faculties, etc.), cleans the HTML to plain text, and saves
# them into data/scraped/*.txt so the chatbot can use them.

import hashlib
import json
import os
import time
import re
import urllib.parse
from collections import deque
from datetime import datetime, timezone

import requests
from bs4 import BeautifulSoup

# -----------------------
# PATHS
# -----------------------

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(APP_DIR, "data", "scraped")
MANIFEST_PATH = os.path.join(APP_DIR, "data", "scraped_manifest.json")
os.makedirs(DATA_DIR, exist_ok=True)

# -----------------------
# CONFIG – EDIT THESE
# -----------------------

# You can use /en/ or /ar/ depending on what you want.
# Add or remove URLs as needed.
DEFAULT_START_URLS = [
    "https://www.alquds.edu/en/",
    "https://www.alquds.edu/en/admissions-registration/",
    "https://www.alquds.edu/en/admissions-registration/admissions/accepted-certificates/",
    "https://www.alquds.edu/ar/admissions-registration-ar/",
    "https://www.alquds.edu/en/aid-scholarships/",
    "https://www.alquds.edu/en/academic-calendar/",
    "https://www.alquds.edu/en/faculties-at-al-quds/",
    "https://www.alquds.edu/en/faculties-at-al-quds/programs-and-departments/",
    "https://www.alquds.edu/en/life-at-aqu/",
    "https://www.alquds.edu/en/life-at-aqu/housing/",
    "https://www.alquds.edu/en/library/",
    "https://ulife.alquds.edu/our_services/housing/",
    "https://ulife.alquds.edu/our_services/campus-facilities/",
    "https://www.alquds.edu/en/admissions-registration/admissions/bachelors-program/offered-programs/",
    "https://www.alquds.edu/ar/admissions-registration-ar/admissions-ar/diploma-programs-ar/diplomas-offered-programs-ar/",
    "https://www.alquds.edu/ar/admissions-registration-ar/admissions-ar/diploma-programs-ar/admission-fees-for-diploma-ar/",
]

raw_start_urls = os.getenv("SCRAPE_START_URLS", "").strip()
START_URLS = [url.strip() for url in raw_start_urls.split(",") if url.strip()] or DEFAULT_START_URLS

ALLOWED_DOMAINS = {
    "www.alquds.edu",
    "ulife.alquds.edu",
    "bard.alquds.edu",
}
MAX_PAGES = int(os.getenv("SCRAPE_MAX_PAGES", "80"))
REQUEST_DELAY = float(os.getenv("SCRAPE_REQUEST_DELAY", "1.0"))

# Only follow links whose path contains one of these segments
ALLOWED_PATH_SNIPPETS = [
    "admissions",
    "admission",
    "academic-calendar",
    "calendar",
    "scholar",
    "housing",
    "residence",
    "faculty",
    "faculties",
    "registration",
    "programs-and-departments",
    "life-at-aqu",
    "student-affairs",
    "campus-facilities",
    "student-services",
    "international",
    "exchange",
    "library",
    "career",
    "procedure",
    "forms",
]

EXCLUDED_PATH_SNIPPETS = [
    "academic-staff",
    "employee",
    "staff",
    "news",
    "announc",
    "category_news",
    "category/news",
    "/category/",
    "press",
    "author",
]

# -----------------------
# HELPER FUNCTIONS
# -----------------------

def normalize_url(url: str) -> str:
    """Strip fragments and trailing slash so URLs are comparable."""
    url = url.split("#")[0]
    if url.endswith("/"):
        url = url[:-1]
    return url


def should_follow(href: str) -> bool:
    """Decide whether to follow a link based on domain + path."""
    parsed = urllib.parse.urlparse(href)
    if parsed.scheme and parsed.scheme not in {"http", "https"}:
        return False
    if parsed.netloc and parsed.netloc not in ALLOWED_DOMAINS:
        return False
    path = parsed.path.lower()
    if any(snippet in path for snippet in EXCLUDED_PATH_SNIPPETS):
        return False
    return any(snippet in path for snippet in ALLOWED_PATH_SNIPPETS)


def detect_language(url: str, text: str = "") -> str:
    path = urllib.parse.urlparse(url).path.lower()
    if "/ar/" in path or path.endswith("-ar") or "-ar/" in path:
        return "ar"
    if "/en/" in path:
        return "en"
    return "ar" if re.search(r"[\u0600-\u06ff]", text or "") else "en"


def categorize_url(url: str, text: str = "") -> str:
    haystack = f"{urllib.parse.urlparse(url).path.lower()} {text[:300].lower()}"
    if "academic-staff" in haystack or "employee" in haystack or "staff" in haystack:
        return "academic_staff"
    if "/category/" in haystack or "category_" in haystack:
        return "category_archive"
    if "news" in haystack or "announc" in haystack or "press" in haystack:
        return "news_announcements"
    if "offered-programs" in haystack:
        return "admissions_catalog"
    if "accepted-certificates" in haystack:
        return "admissions_policy"
    if "academic-calendar" in haystack or "calendar" in haystack:
        return "academic_calendar"
    if "scholar" in haystack or "aid" in haystack:
        return "scholarships"
    if "housing" in haystack or "residence" in haystack:
        return "housing"
    if "student-affairs" in haystack or "deanship-of-student" in haystack:
        return "student_affairs"
    if "campus-facilities" in haystack or "student-services" in haystack or "our_services" in haystack:
        return "student_services"
    if "international" in haystack or "exchange" in haystack:
        return "international_exchange"
    if "library" in haystack:
        return "library"
    if "career" in haystack or "employment" in haystack:
        return "career_services"
    if "registration" in haystack or "forms" in haystack or "procedure" in haystack or "fees" in haystack:
        return "registration_procedures"
    if "facult" in haystack or "programs-and-departments" in haystack:
        return "faculties_programs"
    if "life-at-aqu" in haystack:
        return "campus_life"
    return "general"


def extract_title_from_text(text: str, fallback: str) -> str:
    for line in (text or "").splitlines():
        line = line.strip()
        if not line or line.lower().startswith("url:"):
            continue
        return line[:180]
    return fallback


def content_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_manifest() -> dict:
    if not os.path.exists(MANIFEST_PATH):
        return {"generated_at": None, "pages": []}
    try:
        with open(MANIFEST_PATH, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:
        return {"generated_at": None, "pages": []}


def save_manifest(entries: dict) -> None:
    entries["generated_at"] = datetime.now(timezone.utc).isoformat()
    with open(MANIFEST_PATH, "w", encoding="utf-8") as handle:
        json.dump(entries, handle, ensure_ascii=False, indent=2)


def update_manifest_entry(*, source_path: str, title: str, url: str, language: str, category: str, scrape_date: str, hash_value: str) -> None:
    manifest = load_manifest()
    pages = manifest.setdefault("pages", [])
    pages = [page for page in pages if page.get("source_path") != source_path and page.get("url") != url]
    pages.append(
        {
            "title": title,
            "url": url,
            "language": language,
            "category": category,
            "scrape_date": scrape_date,
            "content_hash": hash_value,
            "source_path": source_path,
        }
    )
    manifest["pages"] = sorted(pages, key=lambda page: page.get("source_path", ""))
    save_manifest(manifest)


def refresh_manifest_for_existing_files() -> None:
    manifest = load_manifest()
    existing_by_source = {page.get("source_path"): page for page in manifest.get("pages", [])}
    pages = []
    for filename in sorted(os.listdir(DATA_DIR)):
        full_path = os.path.join(DATA_DIR, filename)
        if not os.path.isfile(full_path):
            continue
        rel_path = f"scraped/{filename}"
        if filename.lower().endswith(".pdf"):
            with open(full_path, "rb") as handle:
                raw = handle.read()
            url = existing_by_source.get(rel_path, {}).get("url", "")
            title = existing_by_source.get(rel_path, {}).get("title", os.path.splitext(filename)[0])
            text_for_category = title
            hash_value = content_hash(raw)
        else:
            with open(full_path, "r", encoding="utf-8", errors="ignore") as handle:
                text = handle.read()
            match = re.search(r"^URL:\s*(\S+)", text, re.MULTILINE)
            url = match.group(1) if match else existing_by_source.get(rel_path, {}).get("url", "")
            title = extract_title_from_text(text, os.path.splitext(filename)[0])
            text_for_category = text
            hash_value = hashlib.sha256(text.encode("utf-8")).hexdigest()
        pages.append(
            {
                "title": title,
                "url": url,
                "language": detect_language(url, text_for_category),
                "category": categorize_url(url, text_for_category),
                "scrape_date": existing_by_source.get(rel_path, {}).get("scrape_date", ""),
                "content_hash": hash_value,
                "source_path": rel_path,
            }
        )
    manifest["pages"] = pages
    save_manifest(manifest)


def clean_html_to_text(html: str) -> str:
    """Turn HTML into reasonably clean plain text."""
    soup = BeautifulSoup(html, "html.parser")

    # remove noisy elements
    for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "form"]):
        tag.decompose()

    # keep headings as markers
    for h in soup.find_all(["h1", "h2", "h3", "h4"]):
        h.insert_before("\n\n" + h.get_text(strip=True).upper() + "\n")

    text = soup.get_text(separator="\n", strip=True)

    # collapse blank lines
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]
    cleaned = []
    for line in lines:
        lowered = line.lower()
        if lowered in {"menu", "close panel", "latest announcements"}:
            break
        cleaned.append(line)
    return "\n".join(cleaned)


def sanitize_filename(name: str) -> str:
    """
    Turn a path-like string into a safe Windows filename:
    - remove `%xx` URL-encoding chunks
    - replace illegal/unwanted chars with `_`
    - limit length to avoid MAX_PATH problems
    """
    # Remove URL encoding like %d8%b9...
    name = re.sub(r"%[0-9a-fA-F]{2}", "_", name)

    # Replace anything not alphanumeric/underscore/hyphen with underscore
    name = re.sub(r"[^\w\-]+", "_", name, flags=re.UNICODE)

    # Trim repeated underscores
    name = re.sub(r"_+", "_", name).strip("_")

    # Limit length
    return name[:150] if len(name) > 150 else name


def filename_for_url(url: str) -> str:
    """Build a safe filename from the URL path."""
    parsed = urllib.parse.urlparse(url)
    path = parsed.path.strip("/") or "index"
    # include query id if exists (e.g. ?id=123)
    if parsed.query:
        path += "_" + parsed.query.replace("=", "_").replace("&", "_")
    path = path.replace("/", "_")
    safe = sanitize_filename(path)
    return safe + ".txt"


# -----------------------
# MAIN SCRAPER
# -----------------------

def scrape():
    visited = set()
    queue = deque()

    for u in START_URLS:
        queue.append(normalize_url(u))

    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": "AlQudsStudentAssistantBot/1.0 (for academic project)",
        }
    )

    while queue and len(visited) < MAX_PAGES:
        url = queue.popleft()
        url = normalize_url(url)
        if url in visited:
            continue
        visited.add(url)

        print(f"[{len(visited):03d}] Fetching {url}")

        try:
            resp = session.get(url, timeout=15)
        except Exception as e:
            print("   ! Request error:", e)
            continue

        content_type = resp.headers.get("Content-Type", "")
        if resp.status_code != 200 or "text/html" not in content_type:
            if resp.status_code == 200 and ("application/pdf" in content_type or url.lower().endswith(".pdf")):
                fn = filename_for_url(url).replace(".txt", ".pdf")
                out_path = os.path.join(DATA_DIR, fn)
                with open(out_path, "wb") as f:
                    f.write(resp.content)
                update_manifest_entry(
                    source_path=f"scraped/{fn}",
                    title=os.path.splitext(fn)[0].replace("_", " "),
                    url=url,
                    language=detect_language(url),
                    category=categorize_url(url),
                    scrape_date=datetime.now(timezone.utc).isoformat(),
                    hash_value=content_hash(resp.content),
                )
                print("   Saved PDF to", out_path)
            else:
                print("   ! Skipping (status/content-type:", resp.status_code, content_type, ")")
            continue

        text = clean_html_to_text(resp.text)
        if not text:
            print("   ! Empty text, skipping")
        else:
            fn = filename_for_url(url)
            out_path = os.path.join(DATA_DIR, fn)
            try:
                with open(out_path, "w", encoding="utf-8") as f:
                    f.write(f"URL: {url}\n\n")
                    f.write(text)
                update_manifest_entry(
                    source_path=f"scraped/{fn}",
                    title=extract_title_from_text(text, filename_for_url(url).replace(".txt", "")),
                    url=url,
                    language=detect_language(url, text),
                    category=categorize_url(url, text),
                    scrape_date=datetime.now(timezone.utc).isoformat(),
                    hash_value=hashlib.sha256((f"URL: {url}\n\n{text}").encode("utf-8")).hexdigest(),
                )
                print("   Saved to", out_path)
            except OSError as e:
                # In case Windows still complains about path length etc.
                print("   ! Could not save file:", e)

        # Discover more links on this page
        soup = BeautifulSoup(resp.text, "html.parser")
        for a in soup.find_all("a", href=True):
            href = urllib.parse.urljoin(url, a["href"])
            href = normalize_url(href)
            if href not in visited and should_follow(href):
                queue.append(href)

        time.sleep(REQUEST_DELAY)

    refresh_manifest_for_existing_files()
    print("\nDone. Visited", len(visited), "pages.")


if __name__ == "__main__":
    scrape()
