"""Vector / keyword / hybrid search over docs + vectors."""
from __future__ import annotations

import numpy as np

import math
from dataclasses import dataclass
from typing import Any

from .db import connect
from .embed import get_backend

_DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


@dataclass
class SearchResult:
    arxiv_id: str
    title: str
    match_type: str          # vector | keyword | hybrid
    score: float
    abstract: str
    url: str
    categories: list[str]
    published: str
    rank: int | None = None  # was missing


def _embed_query(query: str, model: str | None = None) -> list[float]:
    be = get_backend(model_name=model)
    return be.embed([query])[0]


def vector_search(
    query: str,
    *,
    k: int = 10,
    model: str | None = None,
) -> list[dict]:
    """Embed the query, rank stored vectors by dot product.

    Vectors are L2-normalized on write, so dot product == cosine.
    Scoring happens in numpy, not SQL, so this is version-proof.
    """
    model = model or _DEFAULT_MODEL
    be = get_backend(model_name=model)
    qv = np.asarray(be.embed([query], batch_size=1)[0], dtype=np.float32)

    con = connect()
    try:
        rows = con.execute(
            """
            SELECT d.arxiv_id, d.title, d.abstract, d.categories, d.published,
                   e.embeddings
            FROM vectors.embeddings e
            JOIN docs.documents d ON d.doc_id = e.doc_id
            WHERE e.model = ?
            """,
            [model],
        ).fetchall()
    finally:
        con.close()

    if not rows:
        return []

    M = np.vstack([np.asarray(r[5], dtype=np.float32) for r in rows])
    scores = M @ qv

    order = np.argsort(-scores)[:k]
    return [
        {
            "arxiv_id": rows[i][0],
            "title": rows[i][1],
            "abstract": rows[i][2],
            "categories": rows[i][3],
            "published": rows[i][4],
            "score": float(scores[i]),
        }
        for i in order
    ]

def keyword_search(query: str, *, k: int = 10) -> list[dict]:
    """Substring/word-match search over titles and abstracts."""
    # over-fetch: we re-rank in Python, so we need a pool bigger than k
    pool = max(k * 4, 40)

    sql = f"""
        SELECT arxiv_id,
               title,
               abstract,
               categories,
               published,
               (length(lower(title)) - length(replace(lower(title), lower(?), ''))) AS title_hits,
               (length(lower(abstract)) - length(replace(lower(abstract), lower(?), ''))) AS abstract_hits
        FROM docs.documents
        WHERE lower(title) LIKE '%' || lower(?) || '%'
           OR lower(abstract) LIKE '%' || lower(?) || '%'
        LIMIT {int(pool)}
    """

    con = connect()
    try:
        rows = con.execute(sql, [query, query, query, query]).fetchall()
    finally:
        con.close()

    results = []
    for r in rows:
        title, abstract = r[1] or "", r[2] or ""
        # length-normalized scoring: a hit in a short title counts more
        # than a hit buried in a 900-word abstract
        norm = 1.0 + len(abstract) ** 0.5
        score = (r[5] * 2.0 + r[6]) / norm
        results.append({
            "arxiv_id": r[0],
            "title": title,
            "abstract": abstract,
            "categories": r[3],
            "published": r[4],
            "score": score,
        })

    # re-sort by the score we actually report, then truncate
    results.sort(key=lambda x: -x["score"])
    return results[:k]


def get_result(r: dict, rank: int | None = None) -> SearchResult:
    """Return a generic structure to hold search results."""
    abstract = r.get("abstract", "") or ""
    return SearchResult(
        arxiv_id=r["arxiv_id"],
        title=r.get("title", ""),
        match_type=r.get("match_type", "unknown"),
        score=r.get("score", 0.0),
        abstract=abstract[:240] + ("..." if len(abstract) > 240 else ""),
        url=f"https://arxiv.org/abs/{r['arxiv_id']}",
        categories=r.get("categories", []),
        published=r.get("published", ""),
        rank=rank,
    )

