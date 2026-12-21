# 1. schema exists
uv run python -c "
from embx import db
with db.connect() as c: print(c.sql('SHOW TABLES').fetchall())
"

# 2. counts
uv run python -c "
from embx import db
c = db.connect(read_only=True)
print(c.sql('SELECT model, dim, count(*) FROM vectors.embeddings GROUP BY 1,2').fetchall())
c.close()
"

# 3. a live query
uv run python -c "
from embx import search
import json
for r in search.vector_search('parameter-efficient fine-tuning', k=5):
    print(r['score'], r['arxiv_id'], r['title'][:60])
"

