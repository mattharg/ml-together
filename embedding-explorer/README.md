# embedding-explorer

Semantic search over arXiv abstracts. Fetch papers, embed them into
DuckDB, query by meaning rather than keywords.


```markdown
## Why?

ArXiv has 2M+ papers. Keyword search misses papers that use different vocabulary than your query. Semantic search finds them by matching meaning, not words.

This project is a minimal, local-first implementation: no API calls, no server, no GPU. Just DuckDB and a 67MB ONNX model.
```

**A note about the doctor script:**

```markdown
## Why `doctor.py`?

Before running ingest, validate that fastembed loads, the model id is correct, and the DuckDB schema exists. Catches configuration errors in ~1 second, instead of after a 9-second arXiv round-trip.
```

---

## What it does

1. **Fetch** — pulls papers from the arXiv Atom API
2. **Embed** — turns title + abstract into a 384-dim vector (ONNX, CPU)
3. **Store** — one DuckDB file holds metadata and vectors together
4. **Search** — ranks by cosine similarity over normalized vectors

No server, no API key, no GPU.

## Quickstart

### install deps
`uv sync`

### validate the stack (~1s, no network)
`uv run python scripts/doctor.py`

### fetch 30 papers and embed them (~15s)
`uv run python scripts/ingest.py`

### query it
`
uv run python -c "
from embx import search
for r in search.vector_search('low rank adaptation of large language models', k=5):
    print(f\"{r['score']:.4f}  {r['arxiv_id']}  {r['title'][:70]}\")
"
`

## Directory Layout

```markdown
embx/
  arxiv.py   Atom API client, rate-limited
  embed.py   fastembed backend, L2-normalized output
  db.py      DuckDB schema and upserts
  search.py  vector / keyword / hybrid search

scripts/
  ingest.py  fetch → embed → store
  doctor.py  validate the stack before any network calls

notebooks/
  01_poc.py  interactive exploration

data/
  embeddings.duckdb  created on first ingest.  Not stored in the repo.

config.yaml  model names, seeds, retrieval weights
```

## Schema


```markdown
| Table | Contents |
|---|---|
| `docs.documents` | one row per paper: id, title, abstract, authors, categories, timestamps |
| `docs.chunks` | reserved for section-level chunking (not populated yet) |
| `vectors.embeddings` | `doc_id` → `FLOAT[384]`, keyed by `(doc_id, model)` |
```

## Configuration

`config.yaml` holds the model id, batch size, and seed queries:

```
db_path: data/embeddings.duckdb

embedding:
  model_name: BAAI/bge-small-en-v1.5
  batch_size: 32
  normalize:  true

seeds:
  - "low-rank adaptation   of large language models"
  - "quantized fine-tuning of large language models"

```

Change `model_name` and re-run `ingest.py` to compare models. Ask `scripts/doctor.py` for the list of ids fastembed will accept.

## Search Modes

`embx/search.py` exposes three:

- **vector_search(query, k)** — embed the query, rank by dot product
- **keyword_search(query, k)** — substring match on title and abstract
- **fused_hybrid(query, k, vec_weight=0.7)** — weighted merge of both

Keyword search catches things semantic search would miss (an author name, a method acronym). Vector search catches things keyword search misses (a query about "machine learning tools" when the paper says "we introduce a new framework for ..."). The hybrid is where most real work happens.


```markdown
## Comparing models

Change `model_name` in `config.yaml` and re-run ingest to embed with a different model:

```bash
# embed with bge-base (768 dims) instead of bge-small (384 dims)
uv run python scripts/ingest.py --model BAAI/bge-base-en-v1.5
```

The `(doc_id, model)` primary key lets you store vectors from several models side by side. Query both and compare rankings:

```python
from embx import search

for model in ["BAAI/bge-small-en-v1.5", "BAAI/bge-base-en-v1.5"]:
    print(f"\n=== {model} ===")
    for r in search.vector_search("low rank adaptation", k=3, model=model):
        print(f"{r['score']:.4f}  {r['arxiv_id']}")
```

If the rankings diverge, you've found a model that's better (or worse) for your use case.
```

---


```markdown
## The notebook

`notebooks/01_poc.py` is an interactive proof of concept:

1. Fetch 30 papers from arXiv
2. Inspect the metadata (titles, authors, categories)
3. Embed them and store in DuckDB
4. Query with different search modes
5. Compare ranking quality across models

Run it:

```bash
uv run jupyter lab notebooks/01_poc.ipynb
```

## Gotchas

- **DuckDB** has no cosine_similarity and no fixed-size array type. It has FLOAT[] and list_dot_product. Scoring in numpy is version-proof; the SQL list-math functions have changed name between releases.
- **dict.get(key, default)** doesn't catch an explicit None. If a config key exists but is None, you get None, not the default. Normalize in __post_init__ instead.
- **macOS ships BSD grep**, which has no -P. grep -rlP '\xc2\xa0' file 2>/dev/null fails silently and looks like "no matches."







