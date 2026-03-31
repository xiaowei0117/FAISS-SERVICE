from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import faiss
import os
import re

app = FastAPI()

# use 768 dims for nomic-embed-text
DIM = 768
index = faiss.IndexFlatIP(DIM)  # cosine/dot-product similarity
id_map = []  # index position -> chunk_id

DATABASE_URL = os.getenv("DATABASE_URL", "")


def _load_from_db():
    """Load all chunk embeddings from PostgreSQL. Called at startup and via /reload."""
    global index, id_map
    if not DATABASE_URL:
        print("[faiss] DATABASE_URL not set, skipping auto-load")
        return
    try:
        import psycopg2
        conn = psycopg2.connect(DATABASE_URL)
        cur = conn.cursor()
        cur.execute('SELECT id, embedding FROM "Chunk"')
        rows = cur.fetchall()
        cur.close()
        conn.close()
    except Exception as e:
        print(f"[faiss] DB load failed: {e}")
        return

    ids, vectors = [], []
    for chunk_id, emb_raw in rows:
        if isinstance(emb_raw, str):
            vec = [float(x) for x in re.findall(r"[-\d.eE+]+", emb_raw)]
        else:
            vec = list(emb_raw)
        if len(vec) != DIM:
            continue
        ids.append(str(chunk_id))
        vectors.append(vec)

    if vectors:
        new_index = faiss.IndexFlatIP(DIM)
        new_index.add(np.array(vectors, dtype="float32"))
        index = new_index
        id_map = ids
    print(f"[faiss] Loaded {len(id_map)} chunks from DB")


@app.on_event("startup")
def startup():
    _load_from_db()


class AddRequest(BaseModel):
    vectors: list[list[float]]
    ids: list[str]


class SearchRequest(BaseModel):
    vector: list[float]
    top_k: int = 5


@app.post("/add")
def add(req: AddRequest):
    if len(req.vectors) != len(req.ids):
        return {"error": "vectors and ids length mismatch", "count": 0, "total": len(id_map)}
    if len(req.vectors) == 0:
        return {"count": 0, "total": len(id_map)}
    if any(len(v) != DIM for v in req.vectors):
        return {"error": f"all vectors must have dimension {DIM}", "count": 0, "total": len(id_map)}

    vecs = np.array(req.vectors, dtype="float32")
    index.add(vecs)
    id_map.extend(req.ids)
    return {"count": len(req.ids), "total": len(id_map)}


@app.post("/search")
def search(req: SearchRequest):
    if len(req.vector) != DIM:
        return {"error": f"query vector must have dimension {DIM}", "results": []}
    if req.top_k <= 0:
        return {"results": []}

    vec = np.array([req.vector], dtype="float32")
    D, I = index.search(vec, req.top_k)
    results = []
    for score, idx in zip(D[0], I[0]):
        if idx == -1:
            continue
        results.append({"id": id_map[idx], "score": float(score)})
    return {"results": results}


@app.get("/stats")
def stats():
    return {
        "dimension": DIM,
        "total": len(id_map),
        "is_trained": bool(index.is_trained),
    }


@app.post("/reset")
def reset():
    global index, id_map
    index = faiss.IndexFlatIP(DIM)
    id_map = []
    return {"ok": True, "total": 0}


@app.post("/reload")
def reload():
    """Reload all chunk embeddings from PostgreSQL into the in-memory FAISS index."""
    _load_from_db()
    return {"ok": True, "total": len(id_map)}
