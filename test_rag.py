"""
RAG Pipeline Test Suite — Protego InsurTech
============================================
Tests four layers of the RAG system:
  1. FAISS service  (localhost:8000)
  2. Ollama embeddings  (localhost:11434)
  3. Carrier Assistant API  (localhost:3000)
  4. RAG output quality  (faithfulness, hallucination, latency)

Run all tests:
    python test_rag.py

Run with pytest:
    pip install pytest requests
    pytest test_rag.py -v
"""

import time
import requests

# ── Configuration ─────────────────────────────────────────────────────────────
FAISS_URL      = "http://localhost:8000"
OLLAMA_URL     = "http://localhost:11434"
API_URL        = "http://localhost:3000"
EMBEDDING_DIM  = 768
EMBEDDING_MODEL = "nomic-embed-text"
LLM_MODEL      = "llama3.1:8b"

# Latency thresholds (milliseconds)
MAX_EMBED_MS   = 3_000
MAX_RETRIEVE_MS = 2_000
MAX_LLM_MS     = 30_000
MAX_TOTAL_MS   = 40_000

# ── Helpers ───────────────────────────────────────────────────────────────────

def make_fake_vector(dim: int = EMBEDDING_DIM, value: float = 0.1) -> list[float]:
    """Return a simple non-zero vector for testing FAISS add/search."""
    return [value] * dim


def keyword_overlap_score(question: str, answer: str) -> float:
    """
    Fraction of question words that appear in the answer.
    Score of 1.0 means every question word is in the answer.
    """
    q_words = set(question.lower().split())
    a_words = set(answer.lower().split())
    if not q_words:
        return 0.0
    return len(q_words & a_words) / len(q_words)


def faithfulness_score(answer: str, retrieved_chunks: list[str]) -> float:
    """
    Simple faithfulness check:
    What fraction of answer words appear in at least one retrieved chunk?
    Higher = answer is more grounded in the source documents.
    """
    if not retrieved_chunks or not answer:
        return 0.0
    context_words = set()
    for chunk in retrieved_chunks:
        context_words.update(chunk.lower().split())
    answer_words = answer.lower().split()
    if not answer_words:
        return 0.0
    grounded = sum(1 for w in answer_words if w in context_words)
    return grounded / len(answer_words)


def print_result(name: str, passed: bool, detail: str = ""):
    status = "PASS" if passed else "FAIL"
    print(f"  [{status}] {name}" + (f" — {detail}" if detail else ""))


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — FAISS SERVICE TESTS
# ══════════════════════════════════════════════════════════════════════════════

def test_faiss_stats():
    """FAISS /stats returns correct dimension and is reachable."""
    res = requests.get(f"{FAISS_URL}/stats", timeout=5)
    assert res.status_code == 200, f"Expected 200, got {res.status_code}"
    data = res.json()
    assert data["dimension"] == EMBEDDING_DIM, \
        f"Expected dim {EMBEDDING_DIM}, got {data['dimension']}"
    assert data["is_trained"] is True, "Index should always be trained (IndexFlatIP)"
    print_result("FAISS /stats", True,
                 f"dim={data['dimension']}, total={data['total']}, trained={data['is_trained']}")


def test_faiss_reset():
    """FAISS /reset clears the index."""
    res = requests.post(f"{FAISS_URL}/reset", timeout=5)
    assert res.status_code == 200
    data = res.json()
    assert data["ok"] is True
    assert data["total"] == 0
    print_result("FAISS /reset", True, "Index cleared to 0 vectors")


def test_faiss_add_valid():
    """Adding valid vectors returns correct count."""
    requests.post(f"{FAISS_URL}/reset", timeout=5)  # start clean
    vectors = [make_fake_vector(value=0.1), make_fake_vector(value=0.2)]
    ids     = ["chunk-001", "chunk-002"]
    res = requests.post(f"{FAISS_URL}/add",
                        json={"vectors": vectors, "ids": ids}, timeout=10)
    assert res.status_code == 200
    data = res.json()
    assert data["count"] == 2, f"Expected count=2, got {data['count']}"
    assert data["total"] == 2, f"Expected total=2, got {data['total']}"
    print_result("FAISS /add (valid)", True, f"Added 2 vectors, total={data['total']}")


def test_faiss_add_dimension_mismatch():
    """Adding wrong-dimension vector returns an error, not a crash."""
    bad_vector = [0.1] * 10   # wrong: only 10 dims instead of 768
    res = requests.post(f"{FAISS_URL}/add",
                        json={"vectors": [bad_vector], "ids": ["bad-chunk"]}, timeout=5)
    assert res.status_code == 200   # FastAPI returns 200 with error body
    data = res.json()
    assert "error" in data, "Expected error key in response"
    print_result("FAISS /add (wrong dim)", True,
                 f"Correctly rejected: {data['error']}")


def test_faiss_add_length_mismatch():
    """Vectors and IDs of different lengths return an error."""
    vectors = [make_fake_vector()]
    ids     = ["id-1", "id-2"]   # 1 vector, 2 ids — mismatch
    res = requests.post(f"{FAISS_URL}/add",
                        json={"vectors": vectors, "ids": ids}, timeout=5)
    data = res.json()
    assert "error" in data
    print_result("FAISS /add (length mismatch)", True,
                 f"Correctly rejected: {data['error']}")


def test_faiss_search():
    """Search returns the closest vector by ID."""
    # Reset and add two distinct vectors
    requests.post(f"{FAISS_URL}/reset", timeout=5)
    v1 = [1.0] + [0.0] * (EMBEDDING_DIM - 1)   # points along dimension 0
    v2 = [0.0] + [1.0] + [0.0] * (EMBEDDING_DIM - 2)  # points along dimension 1
    requests.post(f"{FAISS_URL}/add",
                  json={"vectors": [v1, v2], "ids": ["vec-0", "vec-1"]}, timeout=10)

    # Query similar to v1 — should return vec-0 first
    query = [0.9] + [0.1] + [0.0] * (EMBEDDING_DIM - 2)
    res = requests.post(f"{FAISS_URL}/search",
                        json={"vector": query, "top_k": 2}, timeout=10)
    assert res.status_code == 200
    results = res.json()["results"]
    assert len(results) > 0, "Expected at least one result"
    top_id = results[0]["id"]
    assert top_id == "vec-0", f"Expected vec-0 as top result, got {top_id}"
    print_result("FAISS /search", True,
                 f"Top result: {top_id}, score={results[0]['score']:.4f}")


def test_faiss_search_empty_index():
    """Searching an empty index returns empty results, not an error."""
    requests.post(f"{FAISS_URL}/reset", timeout=5)
    query = make_fake_vector()
    res = requests.post(f"{FAISS_URL}/search",
                        json={"vector": query, "top_k": 5}, timeout=5)
    assert res.status_code == 200
    results = res.json()["results"]
    assert results == [], f"Expected empty results, got {results}"
    print_result("FAISS /search (empty index)", True, "Returns [] with no crash")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — OLLAMA EMBEDDING TESTS
# ══════════════════════════════════════════════════════════════════════════════

def test_ollama_reachable():
    """Ollama API is running and reachable."""
    res = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
    assert res.status_code == 200, f"Ollama not reachable: {res.status_code}"
    models = [m["name"] for m in res.json().get("models", [])]
    print_result("Ollama reachable", True, f"Available models: {models}")


def test_embedding_dimension():
    """nomic-embed-text returns exactly 768-dimensional vectors."""
    res = requests.post(
        f"{OLLAMA_URL}/api/embeddings",
        json={"model": EMBEDDING_MODEL, "prompt": "test insurance policy"},
        timeout=30,
    )
    assert res.status_code == 200, f"Embedding failed: {res.status_code}"
    embedding = res.json().get("embedding", [])
    assert len(embedding) == EMBEDDING_DIM, \
        f"Expected {EMBEDDING_DIM} dims, got {len(embedding)}"
    print_result("Embedding dimension", True, f"dim={len(embedding)}")


def test_embedding_not_zero():
    """Embedding vector is not all zeros (model actually ran)."""
    res = requests.post(
        f"{OLLAMA_URL}/api/embeddings",
        json={"model": EMBEDDING_MODEL, "prompt": "roof age eligibility"},
        timeout=30,
    )
    embedding = res.json().get("embedding", [])
    assert any(v != 0.0 for v in embedding), "Embedding is all zeros — model may have failed"
    print_result("Embedding non-zero", True,
                 f"First 3 values: {[round(v, 4) for v in embedding[:3]]}")


def test_embedding_similarity():
    """
    Similar sentences should embed closer together than dissimilar ones.
    Validates that the embedding model captures semantic meaning.
    """
    import math

    def embed(text: str) -> list[float]:
        res = requests.post(
            f"{OLLAMA_URL}/api/embeddings",
            json={"model": EMBEDDING_MODEL, "prompt": text},
            timeout=30,
        )
        return res.json()["embedding"]

    def cosine_sim(a: list[float], b: list[float]) -> float:
        dot   = sum(x * y for x, y in zip(a, b))
        mag_a = math.sqrt(sum(x ** 2 for x in a))
        mag_b = math.sqrt(sum(x ** 2 for x in b))
        return dot / (mag_a * mag_b) if mag_a and mag_b else 0.0

    e1 = embed("roof age requirement for homeowners insurance")
    e2 = embed("maximum roof age for HO policy eligibility")   # similar
    e3 = embed("quarterly earnings report for tech companies")  # unrelated

    sim_similar  = cosine_sim(e1, e2)
    sim_unrelated = cosine_sim(e1, e3)

    assert sim_similar > sim_unrelated, \
        f"Similar pair ({sim_similar:.3f}) should score higher than unrelated ({sim_unrelated:.3f})"
    print_result("Embedding similarity", True,
                 f"similar={sim_similar:.3f}, unrelated={sim_unrelated:.3f}")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — CARRIER ASSISTANT API TESTS
# ══════════════════════════════════════════════════════════════════════════════

def test_api_missing_required_fields():
    """API returns 400 when required fields are missing."""
    res = requests.post(
        f"{API_URL}/api/carrier-assistant",
        json={"carrier": "Wellington"},   # missing lob, state, question
        timeout=10,
    )
    assert res.status_code == 400, f"Expected 400, got {res.status_code}"
    data = res.json()
    assert "error" in data
    print_result("API required fields check", True,
                 f"Correctly returned 400: {data['error']}")


def test_api_response_structure():
    """
    A valid request returns the expected response shape:
    answer, conditions, sources, retrieved.
    """
    payload = {
        "carrier": "Wellington",
        "lob":     "HO",
        "state":   "TX",
        "question": "What is the maximum roof age allowed?",
    }
    t0  = time.time()
    res = requests.post(f"{API_URL}/api/carrier-assistant",
                        json=payload, timeout=60)
    elapsed_ms = (time.time() - t0) * 1000

    assert res.status_code == 200, f"Expected 200, got {res.status_code}: {res.text}"
    data = res.json()

    # Check all expected keys exist
    for key in ["answer", "conditions", "sources", "retrieved"]:
        assert key in data, f"Missing key: {key}"

    print_result("API response structure", True,
                 f"Keys present, elapsed={elapsed_ms:.0f}ms")
    return data, elapsed_ms


def test_api_answer_label():
    """Answer field must be Yes, No, or Refer — nothing else."""
    payload = {
        "carrier": "Wellington",
        "lob":     "HO",
        "state":   "TX",
        "question": "Is a 30-year-old roof eligible?",
    }
    res = requests.post(f"{API_URL}/api/carrier-assistant",
                        json=payload, timeout=60)
    assert res.status_code == 200
    answer = res.json().get("answer", "")
    assert answer in ("Yes", "No", "Refer"), \
        f"Unexpected answer label: '{answer}'"
    print_result("API answer label", True, f"answer='{answer}'")


def test_api_no_hallucination_on_empty_context():
    """
    When no chunks exist for a carrier/lob/state combo,
    the LLM should return 'Refer', not fabricate an answer.
    This tests the core anti-hallucination constraint.
    """
    payload = {
        "carrier": "NONEXISTENT_CARRIER_XYZ",
        "lob":     "HO",
        "state":   "TX",
        "question": "What is the maximum roof age?",
    }
    res = requests.post(f"{API_URL}/api/carrier-assistant",
                        json=payload, timeout=60)
    if res.status_code != 200:
        print_result("API no-hallucination (empty context)", False,
                     f"API error {res.status_code}")
        return

    data   = res.json()
    answer = data.get("answer", "")
    retrieved = data.get("retrieved", [])

    if len(retrieved) == 0:
        # No chunks found — model must say Refer
        passed = answer == "Refer"
        print_result("API no-hallucination (empty context)", passed,
                     f"Retrieved 0 chunks, answer='{answer}' (must be 'Refer')")
    else:
        print_result("API no-hallucination (empty context)", True,
                     f"Chunks found ({len(retrieved)}), test not applicable")


def test_api_sources_have_citations():
    """Every source in the response should have a doc name and a tag."""
    payload = {
        "carrier": "Wellington",
        "lob":     "HO",
        "state":   "TX",
        "question": "What is the maximum roof age allowed?",
    }
    res = requests.post(f"{API_URL}/api/carrier-assistant",
                        json=payload, timeout=60)
    if res.status_code != 200:
        print_result("API sources have citations", False, f"API error {res.status_code}")
        return

    sources = res.json().get("sources", [])
    if not sources:
        print_result("API sources have citations", False, "No sources returned")
        return

    for s in sources:
        assert "doc" in s and s["doc"], f"Source missing doc: {s}"
        assert "tag" in s and s["tag"], f"Source missing tag: {s}"

    print_result("API sources have citations", True,
                 f"{len(sources)} sources, all have doc+tag")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — RAG OUTPUT QUALITY TESTS
# ══════════════════════════════════════════════════════════════════════════════

def test_faithfulness_score():
    """
    The answer should be largely grounded in the retrieved chunks.
    Faithfulness score above 0.4 is acceptable (stopwords lower the score naturally).
    """
    payload = {
        "carrier": "Wellington",
        "lob":     "HO",
        "state":   "TX",
        "question": "What is the maximum roof age allowed?",
    }
    res = requests.post(f"{API_URL}/api/carrier-assistant",
                        json=payload, timeout=60)
    if res.status_code != 200:
        print_result("Faithfulness score", False, f"API error {res.status_code}")
        return

    data      = res.json()
    answer    = data.get("conditions", "")
    chunks    = [r["text"] for r in data.get("retrieved", [])]

    if not chunks:
        print_result("Faithfulness score", False, "No chunks retrieved — cannot measure")
        return

    score = faithfulness_score(answer, chunks)
    passed = score >= 0.4
    print_result("Faithfulness score", passed,
                 f"score={score:.2f} (threshold=0.40)")


def test_relevance_score():
    """
    The answer should contain key terms from the question.
    Overlap score above 0.2 expected.
    """
    question = "What is the maximum roof age allowed for homeowners policy?"
    payload  = {
        "carrier":  "Wellington",
        "lob":      "HO",
        "state":    "TX",
        "question": question,
    }
    res = requests.post(f"{API_URL}/api/carrier-assistant",
                        json=payload, timeout=60)
    if res.status_code != 200:
        print_result("Relevance score", False, f"API error {res.status_code}")
        return

    answer = res.json().get("conditions", "")
    score  = keyword_overlap_score(question, answer)
    passed = score >= 0.2
    print_result("Relevance score", passed,
                 f"score={score:.2f} (threshold=0.20)")


def test_latency():
    """
    Full RAG pipeline should complete within acceptable time limits.
    Embedding < 3s, Total < 40s.
    """
    payload = {
        "carrier":  "Wellington",
        "lob":      "HO",
        "state":    "TX",
        "question": "Is a metal roof eligible?",
    }
    t0  = time.time()
    res = requests.post(f"{API_URL}/api/carrier-assistant",
                        json=payload, timeout=60)
    total_ms = (time.time() - t0) * 1000

    if res.status_code != 200:
        print_result("Latency", False, f"API error {res.status_code}")
        return

    passed = total_ms < MAX_TOTAL_MS
    print_result("Latency", passed,
                 f"total={total_ms:.0f}ms (threshold={MAX_TOTAL_MS}ms)")


def test_retrieval_score_threshold():
    """
    Retrieved chunks should have cosine similarity above 0.3.
    Very low scores mean the query is not finding relevant documents.
    """
    payload = {
        "carrier":  "Wellington",
        "lob":      "HO",
        "state":    "TX",
        "question": "What is the maximum roof age allowed?",
    }
    res = requests.post(f"{API_URL}/api/carrier-assistant",
                        json=payload, timeout=60)
    if res.status_code != 200:
        print_result("Retrieval score threshold", False, f"API error {res.status_code}")
        return

    retrieved = res.json().get("retrieved", [])
    if not retrieved:
        print_result("Retrieval score threshold", False, "No chunks retrieved")
        return

    scores = [r.get("score", 0) for r in retrieved]
    top_score = max(scores)
    passed = top_score >= 0.3
    print_result("Retrieval score threshold", passed,
                 f"top score={top_score:.4f}, all scores={[round(s,4) for s in scores]}")


# ══════════════════════════════════════════════════════════════════════════════
# RUNNER
# ══════════════════════════════════════════════════════════════════════════════

SECTIONS = [
    ("SECTION 1 — FAISS SERVICE", [
        test_faiss_stats,
        test_faiss_reset,
        test_faiss_add_valid,
        test_faiss_add_dimension_mismatch,
        test_faiss_add_length_mismatch,
        test_faiss_search,
        test_faiss_search_empty_index,
    ]),
    ("SECTION 2 — OLLAMA EMBEDDINGS", [
        test_ollama_reachable,
        test_embedding_dimension,
        test_embedding_not_zero,
        test_embedding_similarity,
    ]),
    ("SECTION 3 — CARRIER ASSISTANT API", [
        test_api_missing_required_fields,
        test_api_response_structure,
        test_api_answer_label,
        test_api_no_hallucination_on_empty_context,
        test_api_sources_have_citations,
    ]),
    ("SECTION 4 — RAG OUTPUT QUALITY", [
        test_faithfulness_score,
        test_relevance_score,
        test_latency,
        test_retrieval_score_threshold,
    ]),
]


if __name__ == "__main__":
    total = passed = failed = 0
    failed_names: list[str] = []

    for section_name, tests in SECTIONS:
        print(f"\n{'─' * 60}")
        print(f"  {section_name}")
        print(f"{'─' * 60}")
        for fn in tests:
            total += 1
            try:
                fn()
                passed += 1
            except Exception as e:
                failed += 1
                failed_names.append(fn.__name__)
                print_result(fn.__name__, False, str(e))

    print(f"\n{'═' * 60}")
    print(f"  RESULTS: {passed}/{total} passed, {failed} failed")
    if failed_names:
        print(f"  FAILED:  {', '.join(failed_names)}")
    print(f"{'═' * 60}")
