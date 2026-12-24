# ml-together

A collection of Machine Learning (ML) experiments and tools.

## Projects

- **embedding-explorer** — semantic search over arXiv abstracts
- more coming..

There is also a bit of a demo small project at this repos root.

# Getting Started

## Prerequisites

- Python 3.12+
- uv
- Git

## Quick start

Each project has its own README with setup instructions.


## Getting started

### If you use uv
```
git clone <repo-url>
cd ml-together
uv sync --locked --all-packages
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

# or, if headless, something like, 
uv run jupyter lab --ip=192.168.0.83  --port=8888

```

## Repo Maintenance

### First-time setup on Mac, Ubuntu

```bash
git clone <repo-url>
cd ml-together
uv sync --locked --all-packages
```

### When pulling changes

```bash
git pull
uv sync --locked --all-packages
```

### When adding a dependency

```bash
uv add package-name
```


# Projects

## Embedding Explorer - Design Background

*DuckDB* is the system of record (metadata + vectors in one file); 

*Python modules* own fetch/embed/store; and the 

*notebook* is only for exploration




