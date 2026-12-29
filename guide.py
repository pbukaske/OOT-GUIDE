"""Download the Wikibooks Ocarina of Time guide, split it into passages, search it.

Run `python guide.py` to download (or refresh) the guide by itself.
"""
import json
import os
import re
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import quote

import requests
from bs4 import BeautifulSoup
from rank_bm25 import BM25Okapi

API = "https://en.wikibooks.org/w/api.php"
BOOK = "The Legend of Zelda: Ocarina of Time"
CACHE = Path(__file__).parent / "data" / "guide.json"
MAX_WORDS = 220
HEADINGS = ["h2", "h3", "h4"]
BLOCKS = ["p", "li", "dt", "dd", "tr", "pre"]
JUNK = ".mw-editsection, .toc, #toc, .navbox, .reference, .references, .noprint, style, script"


@dataclass
class Passage:
    page: str
    section: str
    url: str
    text: str


# ---------- download ----------

def _get(session, **params):
    params |= {"format": "json", "formatversion": 2}
    for attempt in range(6):
        response = session.get(API, params=params, timeout=30)
        if response.status_code in (429, 503):
            wait = response.headers.get("Retry-After", "")
            wait = int(wait) if wait.isdigit() else 5 * 2 ** attempt
            if attempt == 5 or wait > 120:
                break
            print(f"Wikibooks said HTTP {response.status_code}; waiting {wait}s")
            time.sleep(wait)
            continue
        response.raise_for_status()
        data = response.json()
        if "error" in data:
            raise RuntimeError(f"Wikibooks API error: {data['error'].get('info')}")
        return data
    raise RuntimeError(f"Wikibooks is limiting requests (HTTP {response.status_code}, asked to wait {wait}s). "
                       "Pages downloaded so far are saved, so trying again later picks up from there.")


def list_pages(session):
    """Every page of the book. Found through the API, so no URLs are hardcoded."""
    titles, extra = [BOOK], {}
    while True:
        data = _get(session, action="query", list="allpages", apprefix=BOOK + "/",
                    apfilterredir="nonredirects", aplimit="max", **extra)
        titles += [page["title"] for page in data["query"]["allpages"]]
        if "continue" not in data:
            return titles
        extra = data["continue"]


def download(on_progress=lambda done, total, title: None):
    session = requests.Session()
    # Wikimedia asks API clients to identify themselves.
    contact = os.getenv("GUIDE_CONTACT", "no contact set")
    session.headers["User-Agent"] = f"OcarinaGuideMVP/0.1 ({contact})"
    pages = CACHE.parent / "pages"  # lets an interrupted download resume
    pages.mkdir(parents=True, exist_ok=True)
    titles, passages = list_pages(session), []
    for number, title in enumerate(titles, 1):
        saved = pages / (quote(title, safe="") + ".html")
        if not saved.exists():
            html = _get(session, action="parse", page=title, prop="text")["parse"]["text"]
            saved.write_text(html, encoding="utf-8")
            time.sleep(1)
        passages += parse_page(title, saved.read_text(encoding="utf-8"))
        on_progress(number, len(titles), title)
    if len(passages) < 20:
        raise RuntimeError(f"Only {len(passages)} passages found; the guide's layout may have changed.")
    CACHE.write_text(json.dumps([asdict(p) for p in passages], ensure_ascii=False, indent=1), encoding="utf-8")
    shutil.rmtree(pages)
    return passages


def load():
    if not CACHE.exists():
        return None
    return [Passage(**row) for row in json.loads(CACHE.read_text(encoding="utf-8"))]


# ---------- parse ----------

def parse_page(title, html):
    """Split one page at its headings, then into passages of about MAX_WORDS."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup.select(JUNK):
        tag.decompose()
    for img in soup.find_all("img"):  # controller buttons are often images
        alt = (img.get("alt") or "").strip()
        img.replace_with("" if re.search(r"\.(png|jpe?g|gif|svg)$", alt, re.I) else f" {alt} ")

    page = title.removeprefix(BOOK).strip("/") or "Overview"
    base = "https://en.wikibooks.org/wiki/" + quote(title.replace(" ", "_"), safe="/:'(),")
    sections, current = [], ("", base, [])
    for tag in soup.find_all(HEADINGS + BLOCKS):
        if tag.name in HEADINGS:
            sections.append(current)
            name = _clean(tag)
            anchored = tag if tag.get("id") else tag.find(id=True)
            anchor = anchored["id"] if anchored else name.replace(" ", "_")
            current = (name, f"{base}#{quote(anchor)}", [])
        elif not _is_wrapper(tag) and not any(
            parent.name in BLOCKS and not _is_wrapper(parent) for parent in tag.parents
        ):
            text = _clean(tag, " | " if tag.name == "tr" else " ")
            if text:
                current[2].append(text)
    sections.append(current)

    return [Passage(page, name, url, chunk)
            for name, url, blocks in sections for chunk in _chunks(blocks)]


def _is_wrapper(tag):
    """Layout tables can hold whole sections; look inside those instead."""
    return tag.find(HEADINGS) is not None


def _clean(tag, separator=" "):
    if separator == " | ":
        parts = [cell.get_text(" ") for cell in tag.find_all(["td", "th"], recursive=False)]
        text = separator.join(part.strip() for part in parts if part.strip())
    else:
        text = tag.get_text("")
    return re.sub(r"\s+", " ", text).strip()


def _chunks(blocks):
    chunk, size = [], 0
    for block in blocks:
        words = block.split()
        for start in range(0, len(words), MAX_WORDS):
            piece = words[start:start + MAX_WORDS]
            if chunk and size + len(piece) > MAX_WORDS:
                yield "\n".join(chunk)
                chunk, size = [], 0
            chunk.append(" ".join(piece))
            size += len(piece)
    if chunk:
        yield "\n".join(chunk)


# ---------- search ----------

STOPWORDS = set("a an and are as at be by can do does for from get how i in is it me my of on or "
                "the this that to what when where which who why will with you your".split())


def _tokens(text):
    words = re.findall(r"[a-z0-9]+", text.lower().replace("'", "").replace("’", ""))
    return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
            for w in words if w not in STOPWORDS]


class GuideIndex:
    """BM25 keyword search. Zelda questions are full of proper nouns, which it suits."""

    def __init__(self, passages):
        self.passages = passages
        # Titles are counted twice so "Forest Temple" favors the Forest Temple page.
        self._docs = [_tokens(f"{p.page} {p.section} " * 2 + p.text) for p in passages]
        self._bm25 = BM25Okapi(self._docs)

    def search(self, queries, k=6):
        """Search each query and merge the rankings (reciprocal rank fusion)."""
        merged = {}
        for query in queries:
            tokens = _tokens(query)
            matches = [i for i, doc in enumerate(self._docs) if set(tokens) & set(doc)]
            scores = self._bm25.get_scores(tokens)
            for rank, i in enumerate(sorted(matches, key=lambda i: -scores[i])[:20]):
                merged[i] = merged.get(i, 0) + 1 / (60 + rank)
        best = sorted(merged, key=lambda i: -merged[i])[:k]
        return [self.passages[i] for i in best]


if __name__ == "__main__":
    found = download(lambda done, total, title: print(f"[{done}/{total}] {title}"))
    print(f"Saved {len(found)} passages to {CACHE}")
