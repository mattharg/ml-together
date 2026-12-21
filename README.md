# ml-together

A collection of ML experiments and tools.

## Projects

- **embedding-explorer** — semantic search over arXiv abstracts
- more comming

There is also a bit of a demo small project at this repos root.

## Quick start

Each project has its own README with setup instructions.


## Getting started

### If you use uv
```
git clone <repo-url>
cd ml-together
uv sync
uv run python -m ipykernel install --user --name ml-together --display-name "Python (ml-together)"
```

### If you use conda or plain venv
```
git clone <repo-url>
cd ml-together
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m ipykernel install --user --name ml-together --display-name "Python (ml-together)"
```

### Run
```
uv run jupyter lab
```

## Embedding Explorer - Design Background

*DuckDB* is the system of record (metadata + vectors in one file); 

*Python modules* own fetch/embed/store; and the 

*notebook* is only for exploration




