"""Minimal arXiv Atom API client (no API key, stdlib XML parsing)."""
from __future__ import annotations

import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import httpx

ARXIV_API_URL = "https://export.arxiv.org/api/query"
USER_AGENT = "embedding-explorer/0.1 (local research; contact: you@example.org)"

ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV = "{http://arxiv.org/schemas/atom}"


@dataclass(slots=True)
class Paper:
    arxiv_id: str
    title: str
    abstract: str
    authors: list[str] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)
    primary_category: str = ""
    published: str = ""
    updated: str = ""
    pdf_url: str = ""
    abs_url: str = ""
    comment: str | None = None
    journal_ref: str | None = None     
    source: str = "arxiv"

    @property
    def title_abstract(self) -> str:
        return f"{self.title}\n\n{self.abstract}".strip()


def _clean(s: str | None) -> str:
    return " ".join((s or "").split())


_VERSION = re.compile(r"v\d+$")


def _strip_version(id_urli: str) -> str:
    # http://arxiv.org/abs/2106.09685v1 -> 2106.09685
    raw = id_urli.rstrip("/").split("/abs/")[-1]
    return _VERSION.sub("", raw)

def _entry_to_paper(e: ET.Element) -> Paper:
    id_node = e.find(f"{ATOM}id")
    raw_id = _clean(id_node.text) if id_node is not None else ""
    arxiv_id = _strip_version(raw_id)

    title = _clean(e.find(f"{ATOM}title").text) if e.find(f"{ATOM}title") is not None else ""

    summ = e.find(f"{ATOM}summary")
    abstract = _clean(summ.text) if summ is not None else ""

    authors = [
        _clean(a.find(f"{ATOM}name").text)
        for a in e.findall(f"{ATOM}author")
        if a.find(f"{ATOM}name") is not None
    ]

    primary = e.find(f"{ARXIV}primary_category")
    primary_cat = primary.get("term", "") if primary is not None else ""

    cats = [c.get("term", "") for c in e.findall(f"{ATOM}category") if c.get("term")]

    pdf = f"https://arxiv.org/pdf/{arxiv_id}.pdf" if arxiv_id else ""

    comment = e.find(f"{ARXIV}comment")
    journal = e.find(f"{ARXIV}journal_ref")

    return Paper(
        arxiv_id=arxiv_id,
        title=title,
        abstract=abstract,
        authors=authors,
        categories=cats,
        primary_category=primary_cat or (cats[0] if cats else ""),
        published=_clean(e.find(f"{ATOM}published").text) if e.find(f"{ATOM}published") is not None else "",
        updated=_clean(e.find(f"{ATOM}updated").text) if e.find(f"{ATOM}updated") is not None else "",
        pdf_url=pdf,
        abs_url=f"https://arxiv.org/abs/{arxiv_id}".strip(),
        comment=_clean(comment.text) if comment is not None else None,
        journal_ref=_clean(journal.text) if journal is not None else None,
    )


def _fetch(url: str, params: dict[str, str], retries: int = 3) -> bytes:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            r = httpx.get(
                url, params=params, timeout=60.0, follow_redirects=True,
                headers={"User-Agent": USER_AGENT},
            )
            r.raise_for_status()
            return r.content
        except httpx.HTTPError as exc:  # network / 5xx
            last = exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"arXiv request failed: {last}")


def search(
    query: str,
    max_results: int = 30,
    offset: int = 0,
    sort_by: str = "relevance",  # relevance | lastUpdatedDate | submittedDate
    sort_order: str = "descending",
    pause_s: float = 3.0,
) -> list[Paper]:
    """Search arXiv and return parsed papers. Rate-limited to 1 req / pause_s."""
    params = {
        "search_query": query,
        "start": offset,
        "max_results": max(1, min(int(max_results), 2000)),
        "sortBy": sort_by,
        "sortOrder": sort_order,
    }
    xml = _fetch(ARXIV_API_URL, params)
    time.sleep(pause_s)

    root = ET.fromstring(xml)  # namespace-aware, safe
    ns = {"a": "http://www.w3.org/2005/Atom"}
    entries = root.findall("a:entry", ns)
    papers = [_entry_to_paper(e) for e in entries]
    return [p for p in papers if p.arxiv_id]

def search_many(
    queries: list[str],
    total: int = 30,
    pause_s: float = 3.0,
) -> list[Paper]:
    """Run several queries, dedupe by arxiv_id, keep at most `total`."""
    out: dict[str, Paper] = {}
    for q in queries:
        for p in search(q, max_results=100, pause_s=pause_s):
            if p.arxiv_id not in out:
                out[p.arxiv_id] = p
        if len(out) >= total:
            break
    # truncate, don't just break out
    return list(out.values())[:total]


def get_by_id(arxiv_id: str) -> Paper | None:
    """Single-paper fetch by arXiv ID (alternate to search; useful for testing)."""
    q = f"id_list:{arxiv_id}"
    res = search(q, max_results=1, pause_s=0.0)
    return res[0] if res else None


