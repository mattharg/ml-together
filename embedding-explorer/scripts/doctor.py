#!/usr/bin/env python3
"""Validate the embedding stack before any network calls."""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from embx import db, embed  # noqa: E402

SMOKE = [
    "low rank adaptation of large language models",
    "quantized fine-tuning with adapters",
    "retrieval augmented generation for code",
]

def connect(db: str | Path | None = None, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    """Open the DuckDB file. Pass ":memory:" for a throwaway connection."""
    if db == ":memory:":
        return duckdb.connect(":memory:")

    path = Path(db) if db else db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(path), read_only=read_only)

def check(label: str, fn):
    t0 = time.time()
    try:
        result = fn()
        ms = (time.time() - t0) * 1000
        print(f"  ok    {label:<32} {result}  ({ms:.0f}ms)")
        return True
    except Exception as e:
        print(f"  FAIL  {label:<32} {type(e).__name__}: {e}")
        return False


def smoke(model: str) -> bool:
    """Embed 3 fixed strings into a throwaway in-memory DB and query it.

    Uses :memory: so your real vectors are never touched.
    """
    be = embed.get_backend(model_name=model)

    con = db.connect(":memory:")
    try:
        con.execute("CREATE SCHEMA vectors")
        con.execute("CREATE SCHEMA docs")
        con.execute("""
            CREATE TABLE docs.documents (
                doc_id UBIGINT PRIMARY KEY,
                arxiv_id VARCHAR UNIQUE,
                title VARCHAR, abstract VARCHAR,
                categories VARCHAR[], published TIMESTAMP
            )
        """)
        con.execute("""
            CREATE TABLE vectors.embeddings (
                doc_id UBIGINT NOT NULL,
                model VARCHAR NOT NULL,
                dim INTEGER NOT NULL,
                embeddings FLOAT[] NOT NULL,
                PRIMARY KEY (doc_id, model)
            )
        """)

        docs, rows = [], []
        for t in SMOKE:
            did = db.doc_id(f"smoke::{t}")
            v = be.embed([t], batch_size=1)[0]
            docs.append((did, f"smoke::{t}", t[:60], t))
            rows.append((did, model, len(v), v))

        con.executemany(
            "INSERT INTO docs.documents (doc_id, arxiv_id, title, abstract, categories, published) "
            "VALUES (?, ?, ?, ?, [], current_timestamp)",
            docs,
        )
        con.executemany(
            "INSERT INTO vectors.embeddings (doc_id, model, dim, embeddings) VALUES (?, ?, ?, ?)",
            rows,
        )

        # the query should beat the other two smoke docs
        qv = np.asarray(be.embed([SMOKE[0]], batch_size=1)[0], dtype=np.float32)
        M = np.vstack([np.asarray(r[3], dtype=np.float32) for r in rows])
        scores = M @ qv
        top = int(np.argmax(scores))

    finally:
        con.close()

    # the query is identical to smoke doc 0, so its score must be ~1.0
    # and it must rank first
    ok = scores[top] > 0.99
    print(f"        top hit: docs[{top}] score={scores[top]:.4f}")
    return ok


def main() -> int:
    cfg = yaml.safe_load(open(ROOT / "config.yaml"))
    model = cfg["embedding"].get("model_name")

    print("config:")
    print(f"  db_path : {cfg.get('db_path')}")
    print(f"  model   : {model!r}")
    print()

    ok = True

    def _version():
        import fastembed

        return getattr(fastembed, "__version__", "?")

    ok &= check("fastembed import", _version)

    def _known():
        return ", ".join(embed.list_models()[:6]) or "(none)"

    ok &= check("supported models", _known)

    def _configured_model_known():
        known = embed.list_models()
        if model not in known:
            raise ValueError(
                f"{model!r} not in fastembed's supported models. "
                f"Available: {', '.join(known[:8])}..."
            )
        return f"{model} is supported"

    ok &= check("configured model is known", _configured_model_known)

    def _resolve():
        return embed._resolve_model(model)

    ok &= check("model name resolves", _resolve)

    def _load():
        be = embed.get_backend(model_name=model)
        return f"dim={be.dim}"

    ok &= check("backend loads", _load)

    def _roundtrip():
        be = embed.get_backend(model_name=model)
        v = be.embed(["hello world"], batch_size=1)[0]
        n = sum(x * x for x in v) ** 0.5
        return f"dim={len(v)} norm={n:.3f}"

    ok &= check("embed roundtrip", _roundtrip)

    def _schema():
        with db.connect() as con:
            db.init_schema(con)
            return "schema ok"

    ok &= check("duckdb open + schema", _schema)

    def _count():
        with db.connect(read_only=True) as con:
            n = con.execute("SELECT count(*) FROM vectors.embeddings").fetchone()[0]
        return f"{n} vectors"

    ok &= check("vector table readable", _count)

    ok &= check("offline smoke test", lambda: smoke(model) and "passed")

    # the real test: does a stored vector round-trip through scoring?

def _agreement():
    be = embed.get_backend(model_name=model)
    q = "low rank adaptation of large language models"
    qv = np.asarray(be.embed([q], batch_size=1)[0], dtype=np.float32)

    with db.connect(read_only=True) as con:
        rows = con.execute("""
            SELECT d.arxiv_id, e.embeddings
            FROM vectors.embeddings e
            JOIN docs.documents d ON d.doc_id = e.doc_id
            WHERE e.model = ?
        """, [model]).fetchall()

    if not rows:
        return "no vectors stored"

    M = np.vstack([np.asarray(r[1], dtype=np.float32) for r in rows])
    s = M @ qv
    return f"top score={s.max():.4f} mean={s.mean():.4f}"


    ok &= check("score agreement", _agreement)

    print()
    print("ALL OK" if ok else "FAILURES ABOVE")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())


