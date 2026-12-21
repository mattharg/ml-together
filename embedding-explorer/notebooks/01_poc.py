# %% [markdown]
# # Embedding Explorer — reading the results
#
# Assumes `scripts/ingest.py` has already populated
# `data/embeddings.duckdb`.
#
# This notebook is for *interpretation*: what does a score of 0.86
# actually mean, when does keyword search beat vector search, and how
# do two embedding models disagree about relevance?
#
# ```
# ingest.py  ──►  data/embeddings.duckdb  ──►  this notebook
#   (write)                                  (read + compare)
# ```

# %% [markdown]
# ## 0. Setup

# %%
import pathlib
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = pathlib.Path().resolve()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from embx import db, embed, search  # noqa: E402

pd.set_option("display.max_colwidth", 60)
pd.set_option("display.width", 140)

cfg = yaml.safe_load(open(ROOT / "config.yaml"))
model = cfg["embedding"]["model_name"]

con = db.connect(read_only=True)
print(f"db    : {db.db_path()}")
print(f"model : {model}")

# %% [markdown]
# ## 1. What's in the database?

# %%
tables = con.execute("""
    SELECT table_schema, table_name
    FROM information_schema.tables
    WHERE table_schema IN ('docs', 'vectors')
    ORDER BY table_schema, table_name
""").fetchall()

for schema, name in tables:
    n = con.execute(f"SELECT count(*) FROM {schema}.{name}").fetchone()[0]
    print(f"{schema}.{name}: {n} rows")

# %% [markdown]
# ## 2. What models are stored?
#
# The `(doc_id, model)` primary key lets several models coexist. Re-embed
# with a different model and both sets of vectors stay in the file.

# %%
available = con.execute("""
    SELECT model, dim, count(*) AS n
    FROM vectors.embeddings
    GROUP BY model, dim
    ORDER BY model, dim
""").df()
available

# %% [markdown]
# If only one model is listed, run:
#
# ```bash
# uv run python scripts/ingest.py --model BAAI/bge-base-en-v1.5
# ```

# %% [markdown]
# ## 3. A search, and what its score means
#
# Vectors are L2-normalized on write, so the dot product *is* cosine
# similarity. A score of 1.0 means the query and the abstract are the
# same point in 384-dimensional space — which only happens if you query
# with the exact text you embedded.

# %%
def show(rows, k=8):
    """Render search results as a dataframe."""
    return pd.DataFrame([{
        "rank": i + 1,
        "arxiv_id": r["arxiv_id"],
        "title": (r["title"] or "")[:64],
        "score": round(r["score"], 4),
        "published": (r.get("published") or "")[:10],
    } for i, r in enumerate(rows[:k])])


q = "low rank adaptation of large language models"
display(show(search.vector_search(q, k=8, model=model)))

# %% [markdown]
# ## 4. Score distribution
#
# The gap between the top hit and the rest tells you how "sharp" the
# retrieval is. A flat distribution means the model isn't confident.

# %%
be = embed.get_backend(model_name=model)
qv = np.asarray(be.embed([q], batch_size=1)[0], dtype=np.float32)

rows = con.execute("""
    SELECT d.arxiv_id, d.title, d.published, e.embeddings
    FROM vectors.embeddings e
    JOIN docs.documents d ON d.doc_id = e.doc_id
    WHERE e.model = ?
""", [model]).fetchall()

M = np.vstack([np.asarray(r[3], dtype=np.float32) for r in rows])
sims = M @ qv
order = np.argsort(-sims)

scored = pd.DataFrame({
    "arxiv_id": [r[0] for r in rows],
    "title": [r[1][:50] for r in rows],
    "published": [r[2][:10] for r in rows],
    "score": sims,
}).iloc[order].reset_index(drop=True)

scored["score"] = scored["score"].round(4)
scored["rank"] = np.arange(1, len(scored) + 1)

display(scored.head(10))

print(f"\ntop score      : {sims[order[0]]:.4f}")
print(f"median score    : {np.median(sims):.4f}")
print(f"spread (max-med): {sims[order[0]] - np.median(sims):.4f}")
print(f"unique scores   : {len(set(np.round(sims, 4)))} of {len(sims)}")

# %% [markdown]
# ## 5. Keyword search — the opposite failure mode
#
# Vector search matches *meaning*. Keyword search matches *characters*.
# They fail differently, which is why you'd want both.

# %%
for kw in ["LoRA", "adapter", "OPINEL", "transformer"]:
    hits = search.keyword_search(kw, k=3)
    print(f"\n{'='*70}")
    print(f"keyword: {kw!r}  ->  {len(hits)} hits")
    if hits:
        display(show(hits, k=3))
    else:
        print("  (no matches)")

# %% [markdown]
# Notice that `"OPINEL"` (a typo for OPINEL — an author name) returns
# nothing, while a semantic query for "machine learning" returns articles
# that mention it once. Keyword search is exact; vector search is fuzzy.

# %% [markdown]
# ## 6. Where the two modes disagree
#
# Union the result sets and look at what each side missed.

# %%
def ids_matching(rows, key="arxiv_id"):
    return {r[key] for r in rows}


vec_result = search.vector_search(q, k=40, model=model)
kw_result = search.keyword_search("low rank adaptation", k=40)

vec_ids = ids_matching(vec_result)
kw_ids = ids_matching(kw_result)

both = vec_ids & kw_ids
only_vec = vec_ids - kw_ids
only_kw = kw_ids - vec_ids

print(f"vector hits : {len(vec_ids)}")
print(f"keyword hits: {len(kw_ids)}")
print(f"overlap    : {len(both)}")
print(f"only vector : {len(only_vec)}")
print(f"only keyword: {len(only_kw)}")

# %%
# papers only the semantic side found
if only_vec:
    print("-- only semantic --")
    display(pd.DataFrame([{
        "arxiv_id": r["arxiv_id"],
        "title": r["title"][:70],
        "score": round(r["score"], 4),
    } for r in vec_result if r["arxiv_id"] in only_vec][:8]))

# %%
# papers only the literal side found
if only_kw:
    print("-- only keyword --")
    display(pd.DataFrame([{
        "arxiv_id": r["arxiv_id"],
        "title": r["title"][:70],
        "score": round(r["score"], 4),
    } for r in kw_result if r["arxiv_id"] in only_kw][:8]))

# %% [markdown]
# ## 7. Hybrid fusion
#
# Weighted merge, with the vector side dominant. Tuning `vec_weight` is
# one of the last tasks before shipping.

# %%
def hybrid(q, k=8, vec_weight=0.7):
    vw = search.vector_search(q, k=40, model=model)
    kw = search.keyword_search(q, k=40)

    vs = {r["arxiv_id"]: r["score"] for r in vw}
    ks = {r["arxiv_id"]: r["score"] for r in kw}

    ids = set(vs) | set(ks)
    ranked = []
    for aid in ids:
        s = vec_weight * vs.get(aid, 0.0) + (1 - vec_weight) * ks.get(aid, 0.0)
        src = next((r for r in vw if r["arxiv_id"] == aid), None) or \
              next((r for r in kw if r["arxiv_id"] == aid), None)
        ranked.append((aid, s, src))

    ranked.sort(key=lambda x: -x[1])
    return [
        {
            "arxiv_id": aid,
            "title": src["title"],
            "score": s,
            "match_type": "hybrid",
        }
        for aid, s, src in ranked[:k]
    ]


for w in [0.0, 0.3, 0.5, 0.7, 1.0]:
    res = hybrid(q, k=5, vec_weight=w)
    print(f"\n{'='*70}")
    print(f"vec_weight={w:.1f}  top5:")
    for r in res:
        print(f"  {r['score']:.4f}  {r['arxiv_id']}  {r['title'][:52]}")

# %% [markdown]
# At `vec_weight=0.0` you get pure keyword ranking; at `1.0` pure vector.
# Most search systems sit between 0.6 and 0.8.

# %% [markdown]
# ## 8. Compare embedding models
#
# Only if you've stored vectors from more than one model.

# %%
models = [r[0] for r in con.execute(
    "SELECT DISTINCT model FROM vectors.embeddings ORDER BY model"
).fetchall()]

if len(models) < 2:
    print(f"only one model embedded: {models[0]!r}")
    print("\nAdd a second one to compare.")
    print("  uv run python scripts/ingest.py --model <other-model-id>")
else:
    for a, b in zip(models, models[1:], strict=False):
        print(f"\n{'='*70}")
        print(f"comparing: {a}  vs  {b}")

        test = "how do the transformers compare on this task"
        va = {r["arxiv_id"]: r["score"] for r in search.vector_search(test, k=40, model=a)}
        vb = {r["arxiv_id"]: r["score"] for r in search.vector_search(test, k=40, model=b)}

        ida = sorted(va, key=lambda x: -va[x])[:10]
        idb = sorted(vb, key=lambda x: -vb[x])[:10]

        set_a, set_b = set(ida), set(idb)

        print(f"  top-10 of {a}:")
        print(f"    {ida}")
        print(f"  top-10 of {b}:")
        print(f"    {idb}")
        print(f"  shared: {len(set_a & set_b)}")

# %% [markdown]
# ## 9. Queries that should *not* retrieve anything
#
# A query with nothing in common with the corpus should score low.
# This is a basic sanity check on the scoring.

# %%
for junk in ["the quick brown fox jumps over the lazy dog",
             "machine learning as an answer to the prime number problem",
             "what is the meaning of life"]:
    rows = con.execute("""
        SELECT list_distinct(list_concat(
            string_split(lower(?), ' ')
        ))[1]
    """, [junk]).fetchone()
    # ^ dummy to show the API; real score below
    hits = search.vector_search(junk, k=5, model=model)
    top = hits[0]["score"] if hits else 0.0
    print(f"{junk[:45]:<45} → best score {top:.4f}, {len(hits)} hits")

# %% [markdown]
# A semantic model will still find "machine learning" related papers for
# the second junk query, because it's talking about a real topic. That's
# not a bug — it's what semantic search does. The score tells you how
# forced the match is.

# %% [markdown]
# ## 10. Regenerating this notebook
#
# It's stored as a jupytext percent script. To convert back to `.ipynb`:
#
# ```bash
# uv add --dev jupytext
# uv run jupytext --to notebook notebooks/01_poc.py
# ```
#
# Or open the `.py` directly in VS Code with the Jupytext extension.


