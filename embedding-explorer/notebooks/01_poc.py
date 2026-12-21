# %% [markdown]
# # Embedding Explorer — Proof of Concept
#
# **Goal:** take ~30 arXiv papers, embed them into DuckDB, and query them
# semantically. Everything below runs against a single DuckDB file
# (`data/embeddings.duckdb`) — no server, no API key.
#
# ```
# ┌──────────┐   fetch   ┌──────────┐   embed   ┌────────────┐
# │ arXiv    ├──────────►│ embx   ├──────────►│ DuckDB       │
# │ Atom API │           │ (py)    │           │ docs+vector  │
# └──────────┘           └──────────┘           └────────────┘
# ```

# %%
import sys, pathlib, time
import numpy as np
import pandas as pd

ROOT = pathlib.Path().resolve()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from embx import arxiv, db, embed, search   # noqa: E402
import yaml

pd.set_option("display.max_colwidth", 60)
pd.set_option("display.width", 140)

cfg = yaml.safe_load(open(ROOT / "config.yaml"))
print("db   :", db.db_path())
print("model:", cfg["embedding"]["model_name"])
print("seeds:", cfg["seeds"])

# %% [markdown]
# ## 1. Source data — 30 abstracts from the arXiv Atom API
#
# We run each seed query, dedupe by arXiv ID, and stop at 30.

# %%
papers = arxiv.search_many(cfg["seeds"], total=30, pause_s=3.0)
print(f"fetched {len(papers)} unique papers\n")

rows = []
for p in papers:
    rows.append({
        "arxiv_id": p.arxiv_id,
        "title": p.title,
        "authors": ", ".join(p.authors[:3]) + ("…" if len(p.authors) > 3 else ""),
        "category": p.primary_category,
        "published": p.published,
        "words": len(p.abstract.split()),
    })

df_meta = pd.DataFrame(rows)
df_meta = df_meta.sort_values("published", ascending=False).reset_index(drop=True)
df_meta.head(15)

# %% [markdown]
# ## 2. Schema in DuckDB
#
# Two schemas, three tables:
#
# | table | purpose |
# |---|---|
# | `docs.documents` | one row per paper (title, abstract, authors, …) |
# | `docs.chunks`    | later: title + abstract + section chunks |
# | `vectors.embeddings` | `doc_id` → `FLOAT[dim]`, keyed by `(doc_id, model)` |
#
# Vectors are **L2-normalized on write**, which means *dot product == cosine similarity*.
# That lets the search SQL stay a one-liner (`list_dotproduct`).

# %%
with db.connect() as con:
    db.init_schema(con)

con = db.connect()
print(con.sql("SHOW TABLES FROM docs"))
print(con.sql("SHOW TABLES FROM vectors"))
con.close()

# %% [markdown]
# ## 3. Embed + store
#
# One backend (`fastembed`), one model, 30 papers. A single batch is fine here;
# the CLI script does it in batches of 32.

# %%
model_name = cfg["embedding"]["model_name"]
be = embed.get_backend("fastembed", model_name=model_name, batch_size=32)
print("backend :", type(be).__name__)
print("dim     :", be.dim)

t0 = time.time()
vecs = be.embed([f"{p.title}\n\n{p.abstract}" for p in papers], batch_size=32)
print(f"embedded {len(papers)} texts in {time.time() - t0:.1f}s -> dim {len(vecs[0])}")

# sanity: unit length
a = np.asarray(vecs[:3], dtype=np.float32)
print("row norms (should be 1.0):", np.linalg.norm(a, axis=1))

# %%
rows_out = [
    {"doc_id": db.doc_id(p.arxiv_id), "model": model_name, "dim": len(v), "embeddings": v}
    for p, v in zip(papers, vecs)
]

con = db.connect()
try:
    con.execute("BEGIN TRANSACTION")
    n_docs = db.upsert_documents(con, docs)
    n_vec = db.upsert_embeddings(con, rows_out)
    con.execute("COMMIT")
finally:
    con.close()

print(f"upserted {n_docs} docs, {n_vec} vectors")

# %% [markdown]
# ## 4. Verify what landed

# %%
con = db.connect(read_only=True)
print(con.sql("""
    SELECT model, dim, count(*) AS n
    FROM vectors.embeddings
    GROUP BY model, dim
    ORDER BY model, dim
"""))

print("\n-- one row --")
print(con.sql("""
    SELECT arxiv_id, title, array_length(embeddings) AS n
    FROM docs.v_documents
    LIMIT 3
"""))

con.close()

# %% [markdown]
# ## 5. Semantic search
#
# The whole point: embed the *query* with the same model, rank by dot product.

# %%
def run_search(q: str, k: int = 5):
    res = search.vector_search(q, k=k, model=model_name)
    out = []
    for i, r in enumerate(res, 1):
        out.append({
            "rank": i,
            "arxiv_id": r["arxiv_id"],
            "title": (r["title"] or "")[:70],
            "score": round(r["score"], 4),
            "published": r["published"][:10],
            "url": f"https://arxiv.org/abs/{r['arxiv_id']}",
        })
    return pd.DataFrame(out)

# %%
q = "low rank adaptation of large language models"
display(run_search(q, k=8))

# %% [markdown]
# ### A few more queries, to see the neighborhood
#
# Each one is a different angle on "parameter-efficient fine-tuning."

# %%
queries = [
    "quantized fine-tuning of large language models",
    "parameter-efficient fine-tuning",
    "adapter modules for transformers",
    "do model distillation work",
    "did attention help in the vision task",
]

for qx in queries:
    print(f"\n=== {qx!r} ===")
    display(run_search(qx, k=5))

# %% [markdown]
# ## 6. Cross-check the SQL scores against numpy
#
# 30 vectors is nothing — brute force in numpy is the ground truth.
# If these two tables disagree, the SQL is wrong.

# %%
con = db.connect(read_only=True)
sql_df = con.sql("""
    SELECT arxiv_id, title, embeddings
    FROM docs.v_documents
""").df()
con.close()

Q = np.asarray(be.embed([q])[0], dtype=np.float32)
M = np.vstack([np.asarray(v, dtype=np.float32) for v in sql_df["embeddings"]])

# dot product on normalized vectors == cosine
sims = M @ Q
order = np.argsort(-sims)

np_top = pd.DataFrame({
    "arxiv_id": sql_df["arxiv_id"].values[order],
    "title": sql_df["title"].values[order],
    "score": sims[order],
})
np_top["rank"] = np.arange(1, len(np_top) + 1)
np_top["score"] = np_top["score"].round(4)
display(np_top.head(8))

# %% [markdown]
# ## 7. Hybrid: keyword vs. vector, and their union
#
# Vector search will happily return a paper that's *about* the topic but doesn't
# contain the word "LoRA". Keyword search catches that. Union both.

# %%
kw = search.keyword_search("loRA", k=8)
kw_ids = {r["arxiv_id"] for r in kw}

vec = search.vector_search(q, k=40, model=model_name)
vec_ids = {r["arxiv_id"] for r in vec}

both = kw_ids & vec_ids
only_kw = kw_ids - vec_ids
only_vec = vec_ids - kw_ids

print(f"keyword hits : {len(kw_ids)}")
print(f"vector hits  : {len(vec_ids)}")
print(f"overlap     : {len(both)}")
print(f"only keyword : {len(only_kw)} -> {sorted(only_kw)[:6]}")
print(f"only vector  : {len(only_vec)} -> {sorted(only_vec)[:6]}")

# %%
# top 5 that are ONLY keyword (no vector overlap) -> different pages, but...
if only_kw:
    print("-- only keyword --")
    display(pd.DataFrame([{
        "arxiv_id": r["arxiv_id"], "title": r["title"][:70],
        "match_type": "keyword", "score": r["score"],
    } for r in kw if r["arxiv_id"] in only_kw][:5]))

# %% [markdown]
# ## 8. Compare embedding models
#
# Switch the model in `config.yaml` (or pass `--model` to the CLI) and re-run
# the ingest. The `PRIMARY KEY (doc_id, model)` lets you keep both sets of
# vectors side by side — you can then compare rankings.
#
# ```
# ┌────────────────────────────┬────────┬──────────────────────────────┐
# │ model                    │  dim  │  notes                   │
# ├────────────────────────────┼────────┼──────────────────────────────┤
# │ all-MiniLM-L6-v2         │  384 │  fast, general-purpose       │
# │ bge-small-en-v1.5         │  384 │  small, fast                │
# │ multilingual-e5-small     │  384 │  covers non-English         │
# │ nomic-embed-text-v1.5     │  768 │  8191 long-context           │
# └────────────────────────────┴────────┴──────────────────────────────┘
# ```

# %%
con = db.connect(read_only=True)
try:
    print(con.sql("SELECT model, dim, count(*) AS n FROM vectors.embeddings GROUP BY model, dim ORDER BY dim"))
except Exception as e:
    print("only one model embedded:", e)
con.close()

# %% [markdown]
# ## 9. Where to go next
#
# 1. **Chunking** — an abstract is ~1 paragraph. Split papers into sections
#    (`docs.chunks`) before you index them, or the model will average the
#    whole thing into one vector and lose the detail.
# 2. **Hybrid scoring** — `search.fused_hybrid` above does a weighted merge
#    (`vec_weight=0.7`). Tune it, or use Reciprocal Rank Fusion.
# 3. **Recency weighting** — arXiv papers are dated; bias slightly toward newer
#    work (`ORDER BY score - 0.01 * days_since_published`).
# 4. **HNSW / IVFFlat** — at 30 vectors, brute force is instant. At 100k,
#    install the `vss` extension: `INSTALL vss; LOAD vss;` then
#    `CREATE ON ... USING HNSW (metric cosine)`.
# 5. **Evaluation** — hold out a small set of "known good" pairs and
#    measure recall@k. Otherwise you're tuning blind.
# 6. **Persist the model name in the query result** so you can tell whether
#    a bad retrieval is the *query* or the *model*.
#
# ### Pointers
# - 📈 [Tune your retriever for non-technical queries](#tune)
# - ⚙13: [Structure of Durable Indexes](#structure)
# - 🧭 [Autonomy — know your mode of inquiry](#autonomy)
# - 🛠️ [Contract for a safe paper-interaction tool](#contract)
# - 📞 [Inoculate: avoid traps](#inoculate)
#
# ### Method: retrieve, rerank, then read the whole abstract
#
# Recall-then-read: retrieve a wide pool (k≈40), rerank with a cross-encoder,
# and *then* read the abstracts. Reading abstracts is the decisive step in
# the loop.

# %%
# Optional: install jupytext to regenerate this notebook from the .py source
# uv add --dev jupytext && uv run jupytext --to notebook notebooks/01_poc.py

