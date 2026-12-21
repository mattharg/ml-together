# embedding-explorer

Semantic search over arXiv abstracts. Fetch papers, embed them into
DuckDB, query by meaning rather than keywords.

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

```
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

```
Table	               Contents

docs.documents	       one row per paper: id, title, abstract, authors, categories, timestamps
docs.chunks            reserved for section-level chunking (not populated yet)
vectors.embeddings	   doc_id → FLOAT[384], keyed by (doc_id, model)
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


## Gotchas

- **DuckDB** has no cosine_similarity and no fixed-size array type. It has FLOAT[] and list_dot_product. Scoring in numpy is version-proof; the SQL list-math functions have changed name between releases.
- **dict.get(key, default)** doesn't catch an explicit None. If a config key exists but is None, you get None, not the default. Normalize in __post_init__ instead.
- **macOS ships BSD grep**, which has no -P. grep -rlP '\xc2\xa0' file 2>/dev/null fails silently and looks like "no matches."







