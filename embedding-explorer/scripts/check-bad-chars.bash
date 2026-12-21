uv run python - <<'PY'
from pathlib import Path

files = list(Path("embx").glob("*.py")) + list(Path("scripts").glob("*.py"))
for p in sorted(files):
    raw = p.read_bytes()
    try:
        raw.decode("ascii")
    except UnicodeDecodeError as e:
        ctx = raw[max(0, e.start - 20):e.start + 20]
        print(f"{p}: non-ascii at byte {e.start}: {ctx!r}")
    else:
        print(f"{p}: ascii ok")
PY

