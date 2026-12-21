"""Fetch arXiv papers, embed them, and write everything into DuckDB."""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from embx import arxiv, db, embed  # noqa: E402


def load_config(path: Path | None = None) -> dict:
    with open(path or ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


def main() -> None:
    ap = argparse.ArgumentParser(description="Ingest arXiv papers into DuckDB")
    ap.add_argument("--config", default=None)
    ap.add_argument("--limit", type=int, default=30, help="total papers to fetch")
    ap.add_argument("--query", action="append", default=None, help="override seeds with a custom query")
    ap.add_argument("--model", default=None, help="override embedding model")
    ap.add_argument("--fresh", action="store_true", help="drop and rebuild the vectors schema")
    ap.add_argument("--dry-run", action="store_true", help="do not write to the DB")
    args = ap.parse_args()

    cfg = load_config(Path(args.config) if args.config else None)
    seeds = args.query or cfg["seeds"]
    model_name = args.model or cfg["embedding"]["model_name"]
    batch_size = int(cfg["embedding"].get("batch_size", 32))

    # fail fast on a bad model name, before any network calls
    be = embed.get_backend("fastembed", model_name=model_name, batch_size=batch_size,
                          cache_dir=cfg["embedding"].get("cache_dir"))

    print(f"[embed] backend={type(be).__name__}  model={model_name}  dim={be.dim}")

    print(f"[arxiv] queries: {len(seeds)}  ->  target {args.limit} papers")

    t_start = time.time()

    papers = arxiv.search_many(seeds, total=args.limit, pause_s=3.0)
    print(f"[arxiv] fetched {len(papers)} unique papers")
    if not papers:
        print("[arxiv] nothing fetched; check your seeds / network")
        return

    if args.dry_run:
        for p in papers[:3]:
            print(f"  - {p.arxiv_id} | {p.title[:70]}...")
        return

    be = embed.get_backend("fastembed", model_name=model_name, batch_size=batch_size,
                          cache_dir=cfg["embedding"].get("cache_dir"))
    print(f"[embed] backend={type(be).__name__}  model={model_name}  dim={be.dim}")

    # ---- 1) documents + 2) embeddings, one connection ----
    docs = [
        {
            "doc_id": db.doc_id(p.arxiv_id),
            "arxiv_id": p.arxiv_id,
            "title": p.title,
            "abstract": p.abstract,
            "authors": p.authors,
            "categories": p.categories,
            "published": p.published,
            "updated": p.updated,
            "pdf_url": p.pdf_url,
            "abs_url": p.abs_url,
            "source": "arxiv",
            "ingested_at": datetime.now(timezone.utc).isoformat(),
        }
        for p in papers
    ]

    rows_out: list[dict] = []
    with db.connect() as con:
        db.init_schema(con)

        if args.fresh:
            print("[db] --fresh: rebuilding vectors schema")
            con.execute("DROP TABLE IF EXISTS vectors.embeddings")
            db.init_schema(con)

        n_docs = db.upsert_documents(con, docs)

        # embed in batches
        for i in range(0, len(docs), batch_size):
            batch = docs[i:i + batch_size]
            texts = [f"{d['title']}\n\n{d['abstract']}" for d in batch]
            vecs = be.embed(texts, batch_size=batch_size)
            for d, v in zip(batch, vecs):
                rows_out.append({
                    "doc_id": d["doc_id"],
                    "model": model_name,
                    "dim": len(v),
                    "embeddings": v,
                })
            print(f"  embedded {min(i + batch_size, len(docs))}/{len(docs)}")

        n_vec = db.upsert_embeddings(con, rows_out)

        # optional FTS index for keyword search
        try:
            db.rebuild_fts_index(con)
            print("[db] FTS index built (optional)")
        except Exception as e:
            print(f"[warn] FTS index unavailable: {e}", file=sys.stderr)

    dt = time.time() - t_start
    print(f"[done] wrote {n_docs} docs, {n_vec} vectors in {dt:.1f}s")
    print(f"[done] db: {db.db_path()}")


if __name__ == "__main__":
    main()



