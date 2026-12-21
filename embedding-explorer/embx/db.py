"""DuckDB connection + schema + upsert helpers."""
from __future__ import annotations

import hashlib
import os
from contextlib import contextmanager
from pathlib import Path

import duckdb

DEFAULT_DB = Path(__file__).resolve().parent.parent / "data" / "embeddings.duckdb"

SCHEMA_SQL = """
BEGIN;
CREATE SCHEMA IF NOT EXISTS docs;
CREATE SCHEMA IF NOT EXISTS vectors;

CREATE TABLE IF NOT EXISTS docs.documents (
  doc_id       UBIGINT PRIMARY KEY,
  arxiv_id    VARCHAR NOT NULL UNIQUE,
  title       VARCHAR NOT NULL,
  abstract    VARCHAR,
  authors     VARCHAR[],
  categories  VARCHAR[],
  published  TIMESTAMP,
  updated    TIMESTAMP,
  pdf_url    VARCHAR,
  abs_url    VARCHAR,
  source     VARCHAR DEFAULT 'arxiv',
  ingested_at TIMESTAMP DEFAULT current_timestamp
);

CREATE TABLE IF NOT EXISTS vectors.embeddings (
  doc_id     UBIGINT NOT NULL,
  model      VARCHAR NOT NULL,
  dim        INTEGER NOT NULL,
  embeddings FLOAT[] NOT NULL,
  PRIMARY KEY (doc_id, model)
);

CREATE TABLE IF NOT EXISTS docs.chunks (
  chunk_id   UBIGINT PRIMARY KEY,
  doc_id     UBIGINT NOT NULL,
  chunk_no   INTEGER NOT NULL,
  text       VARCHAR NOT NULL
);

COMMIT;
"""

# cosine over L2-normalized vectors == dot product, so we only need list_dotproduct.
# Keep the full macro around for non-normalized models.
MACROS_SQL = """
CREATE OR REPLACE MACRO cosine_similarity(a, b) AS
    list_dotproduct(a, b) / (
        sqrt(list_aggregate(list_transform(a, x -> x * x), 'sum')) *
        sqrt(list_aggregate(list_transform(b, x -> x * x), 'sum'))
    );
"""


def db_path() -> Path:
    return Path(os.environ.get("EMBX_DB", DEFAULT_DB))


def connect(db: str | Path | None = None, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    """Open the DuckDB file. DuckDB is single-writer: close before editing schema."""
    path = Path(db) if db else db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path), read_only=read_only)
    return con


@contextmanager
def connected(db: str | Path | None = None, read_only: bool = False):
    con = connect(db, read_only=read_only)
    try:
        yield con
    finally:
        con.close()


def init_schema(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(SCHEMA_SQL)


def upsert_documents(con: duckdb.DuckDBPyConnection, docs: list[dict]) -> int:
    """DELETE + INSERT into docs.documents by natural key (arxiv_id)."""
    if not docs:
        return 0

    # remove any existing ids up front, so re-running is idempotent
    ids = list({d["arxiv_id"] for d in docs})
    con.execute(
        "DELETE FROM docs.documents WHERE arxiv_id IN (SELECT UNNEST(?::VARCHAR[]))",
        [ids],
    )

    con.executemany(
        """
        INSERT INTO docs.documents (
            doc_id, arxiv_id, title, abstract,
            authors, categories,
            published, updated,
            pdf_url, abs_url, source, ingested_at
        ) VALUES (?, ?, ?, ?, ?::VARCHAR[], ?::VARCHAR[], ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                d["doc_id"],
                d["arxiv_id"],
                d["title"],
                d["abstract"],
                d["authors"] or [],
                d["categories"] or [],
                d["published"],
                d["updated"],
                d["pdf_url"],
                d["abs_url"],
                d.get("source", "arxiv"),
                d.get("ingested_at"),
            )
            for d in docs
        ],
    )

    return len(docs)


def upsert_embeddings(con, embeddings: list[dict]) -> int:
    """DELETE + INSERT into vectors.embeddings by (doc_id, model)."""
    if not embeddings:
        return 0

    # group by model so a re-index of one model doesn't wipe others
    models = sorted({e["model"] for e in embeddings})
    for m in models:
        con.execute("DELETE FROM vectors.embeddings WHERE model = ?", [m])

    con.executemany(
        """
        INSERT INTO vectors.embeddings (doc_id, model, dim, embeddings)
        VALUES (?, ?, ?, ?::FLOAT[])
        """,
        [(r["doc_id"], r["model"], r["dim"], r["embeddings"]) for r in embeddings],
    )
    return len(embeddings)


def rebuild_fts_index(con) -> None:
    """(Optional) build DuckDB FTS index on docs for hybrid search."""
    try:
        con.execute("INSTALL fts; LOAD fts;")
        con.execute("""
          CREATE OR REPLACE TABLE docs_fts AS
          SELECT doc_id, to_string(title) || ' ' || to_string(abstract) AS text
          FROM docs.documents
        """)
        con.execute("PRAGMA create_fts_index('docs_fts','doc_id','text',overwrite=1,stemmer='english')")
    except Exception:
        # tables may not exist yet, or FTS unsupported; skip silently
        pass


def doc_id(arxiv_id: str) -> int:
    """Stable 64-bit identifier for a paper (string → uint64)."""
    h = hashlib.sha256(arxiv_id.encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big", signed=False)


def list_models(con) -> list[dict]:
    """List available models in vectors.embeddings."""
    try:
        return con.execute("""
            SELECT model, dim, count(*) as entries
            FROM vectors.embeddings
            GROUP BY model, dim
            ORDER BY model, dim
        """).fetchall()
    except Exception:
        return []


def model_dims(con) -> dict[str, int]:
    """Map → dim for models in DB so we can detect schema changes when switching."""
    result = {}
    for model, dim in con.execute(
        "SELECT DISTINCT model, dim FROM vectors.embeddings ORDER BY model, dim"
    ).fetchall():
        result[model] = dim
    return result

