"""Policy knowledge base: chunk -> embed (cached to JSON) -> cosine-similarity search.

Embedder: a small, deterministic, local "hashed bag-of-words" embedding (no model download, no
extra API key). It matches on shared vocabulary, not meaning, so it is a stand-in for a neural
embedding model. To upgrade, replace `_embed_one` and re-tune MIN_SCORE.
"""
import hashlib
import json
import logging
import math
import re
import sys
from collections import Counter
from pathlib import Path

log = logging.getLogger("rag")

BASE = Path(__file__).resolve().parent
POLICY_DIR = BASE / "policies"
CACHE_PATH = BASE / "policy_cache.json"

EMBEDDER = "hashed-bow-512-v1"   # part of the cache key, so changing it never reuses old vectors
DIM = 512
CHUNK_WORDS = 110                # max words per chunk
MIN_SCORE = 0.15                 # below this a chunk is treated as "not relevant" (tuned, see README)

STOPWORDS = set("""a an the and or of to in on for with is are was were be been it its this that these those
i you we our your my me us at by from as if so do does did can could would should will has have had about
any than then them they their there what which who how when where policy policies""".split())
SYNONYMS = {"delivery": "deliver", "late": "delay", "broken": "damaged", "defective": "damaged",
            "cracked": "damaged", "broke": "damaged", "cancelled": "cancel", "canceled": "cancel",
            "cancelling": "cancel", "cancellation": "cancel", "returns": "return", "returned": "return",
            "money": "refund", "reimbursement": "refund", "locked": "lock", "lockout": "lock",
            "lockouts": "lock", "login": "log", "signin": "log",
            "eligibility": "eligible", "refunds": "refund", "refunded": "refund",
            "shipment": "ship", "shipments": "ship", "shipping": "ship",
            "missing": "receiv", "received": "receiv", "receiving": "receiv"}


# ---------------------------------------------------------------- chunking
def _words(s: str) -> int:
    return len(s.split())


def chunk_text(text: str, source: str, max_words: int = CHUNK_WORDS) -> list:
    """Split a policy file into chunks. The first paragraph is the document title; every other
    paragraph is one section. Long sections are split by sentence; short neighbours are merged."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if not paras:
        return []
    title, sections = paras[0], paras[1:]

    pieces = []
    for sec in sections:
        if _words(sec) <= max_words:
            pieces.append(sec)
            continue
        cur = ""
        for sent in re.split(r"(?<=[.!?])\s+", sec):
            if cur and _words(cur) + _words(sent) > max_words:
                pieces.append(cur)
                cur = sent
            else:
                cur = f"{cur} {sent}".strip()
        if cur:
            pieces.append(cur)

    merged, cur = [], ""
    for piece in pieces:
        if cur and _words(cur) + _words(piece) <= max_words:
            cur = f"{cur}\n{piece}"
        else:
            if cur:
                merged.append(cur)
            cur = piece
    if cur:
        merged.append(cur)

    return [{"id": f"{source}#{i}", "source": source, "text": f"{title}: {body}"}
            for i, body in enumerate(merged, start=1)]


# ---------------------------------------------------------------- embedding
def _stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            if suf == "s" and w.endswith("ss"):
                break
            w = w[:-len(suf)]
            break
    if len(w) > 3 and w[-1] == w[-2] and w[-1] not in "sl":
        w = w[:-1]                       # shipp -> ship
    if len(w) > 3 and w.endswith("e"):
        w = w[:-1]                       # damage -> damag
    return w


def _tokens(text: str) -> list:
    out = []
    for w in re.findall(r"[a-z0-9']+", text.lower()):
        w = w.replace("'", "")
        if w in STOPWORDS:
            continue
        out.append(_stem(SYNONYMS.get(w, w)))
    return out


def _features(text: str) -> dict:
    """Weighted unigram + bigram features of a text."""
    toks = _tokens(text)
    weights = {f: 1 + math.log(c) for f, c in Counter(toks).items()}
    for a, b in zip(toks, toks[1:]):
        weights[f"{a} {b}"] = weights.get(f"{a} {b}", 0) + 0.6
    return weights


def _vectorize(weights: dict) -> list:
    vec = [0.0] * DIM
    for feat, wt in weights.items():
        h = int(hashlib.md5(feat.encode()).hexdigest(), 16)
        vec[h % DIM] += wt if (h >> 64) & 1 else -wt
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [round(v / norm, 4) for v in vec]


def _embed_one(text: str) -> list:
    """Chunk embedding (cached). Plain term weights, so one chunk's vector never depends on the others."""
    return _vectorize(_features(text))


def _embed_query(query: str, doc_freq: Counter, n_chunks: int) -> list:
    """Query embedding: words that appear in few chunks count more (IDF); words that appear in no
    chunk add nothing to the match but still lower the score, which helps flag off-topic questions."""
    weights = _features(query)
    for f in weights:
        weights[f] *= math.log((n_chunks + 1) / (doc_freq.get(f, 0) + 1)) + 1
    return _vectorize(weights)


def _key(chunk_text_: str) -> str:
    return hashlib.sha256(f"{EMBEDDER}\n{chunk_text_}".encode()).hexdigest()[:20]


# ---------------------------------------------------------------- index + cache
def build_index(policy_dir=POLICY_DIR, cache_path=CACHE_PATH):
    """Chunk every .txt policy and attach a vector to each chunk. Vectors are cached in a JSON file
    keyed by a hash of the chunk, so only new or edited chunks are ever embedded again."""
    chunks = []
    for path in sorted(Path(policy_dir).glob("*.txt")):
        chunks += chunk_text(path.read_text(encoding="utf-8"), path.name)

    cache_path = Path(cache_path)
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    fresh, embedded = {}, 0
    for ch in chunks:
        k = _key(ch["text"])
        if k in cache:
            fresh[k] = cache[k]
        else:
            fresh[k] = _embed_one(ch["text"])
            embedded += 1
        ch["vector"] = fresh[k]
    if embedded or len(fresh) != len(cache):
        cache_path.write_text(json.dumps(fresh), encoding="utf-8")
    return chunks, {"chunks": len(chunks), "embedded": embedded, "cached": len(chunks) - embedded}


_INDEX = None
_DOC_FREQ = Counter()


def _set_index(chunks: list) -> None:
    global _INDEX, _DOC_FREQ
    _INDEX = chunks
    _DOC_FREQ = Counter(f for c in chunks for f in _features(c["text"]))


def get_index() -> list:
    if _INDEX is None:
        chunks, stats = build_index()
        _set_index(chunks)
        log.info("policy index ready: %d chunks (%d embedded now, %d loaded from cache)",
                 stats["chunks"], stats["embedded"], stats["cached"])
    return _INDEX


# ---------------------------------------------------------------- search
def _ranked(query: str) -> list:
    index = get_index()
    qv = _embed_query(query, _DOC_FREQ, len(index))
    scored = [(sum(a * b for a, b in zip(qv, c["vector"])), c) for c in index]
    return sorted(scored, key=lambda s: s[0], reverse=True)


def search_policy_docs(query: str, top_k: int = 3) -> dict:
    """Tool: return the top_k policy chunks whose cosine similarity to the query clears MIN_SCORE."""
    try:
        top_k = max(1, min(5, int(top_k)))
    except (TypeError, ValueError):
        top_k = 3
    hits = [{"id": c["id"], "score": round(s, 3), "text": c["text"]}
            for s, c in _ranked(query)[:top_k] if s >= MIN_SCORE]
    if not hits:
        return {"query": query, "results": [],
                "note": "No policy document matches this query. Do not state any policy rule. Tell the "
                        "customer you cannot confirm it and that a team member will follow up."}
    return {"query": query, "results": hits}


if __name__ == "__main__":
    # Debug helper: python rag.py "refund window"   (shows raw scores, even below the threshold)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s", stream=sys.stdout)
    sys.stdout.reconfigure(encoding="utf-8")
    q = " ".join(sys.argv[1:]) or "refund window"
    for s, c in _ranked(q)[:3]:
        print(f"{s:.3f} {'OK ' if s >= MIN_SCORE else 'low'} {c['id']}: {c['text'][:90]}...")
