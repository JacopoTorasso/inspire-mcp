"""Two-stage semantic search on top of the live INSPIRE API.

INSPIRE's search engine joins plain words with AND, so a natural-language question
often returns nothing. This module:

1. candidate generation: turns the question into a relaxed INSPIRE query (content words
   joined with OR, plus the strict AND query when it has hits) and takes the top `pool` records;
2. reranking: scores candidates against the question with the best reranker available: a
   cross-encoder that reads the question with each title and abstract, then dense embeddings
   (both need the optional `fastembed` dependency), then BM25;
3. fusion: only the weaker rerankers (embeddings, BM25) are combined with INSPIRE's own order by
   reciprocal rank fusion; the cross-encoder order is used as is, which is the configuration
   measured in eval/ (see docs/evaluation.md).

No index has to be hosted: the database stays at INSPIRE, only the candidates are embedded,
and their vectors are cached on disk by record id.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import math
import os
import re
import sqlite3
import threading
import weakref
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeVar

from .client import InspireClient, InspireError, Paper

if TYPE_CHECKING:
    from .dense import DenseIndex

log = logging.getLogger("inspire_mcp")
T = TypeVar("T")

STOPWORDS = frozenset(
    """a about after all also an and any are as at be been by can could did do does for from
    had has have how i if in into is it its me my of on or our paper papers please show shows
    so some than that the their them then there these they this those to under up was we were
    what when where which who whom why will with would you your find found give tell look looking
    article articles work works study studies original first new approach result results using
    based between one two""".split()
)
INSPIRE_RESERVED = frozenset({"and", "or", "not", "to", "a", "t", "j", "cn", "date", "topcite"})
TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9\-]*[A-Za-z0-9]|[A-Za-z]{2,}|\d+(?:\.\d+)*")
MAX_TERMS = 12
RRF_K = 60


def content_terms(question: str, max_terms: int = MAX_TERMS) -> list[str]:
    """Distinctive words of a question, in order, without stopwords or duplicates."""
    seen: dict[str, None] = {}
    for tok in TOKEN.findall(question):
        low = tok.lower().strip("-")
        if len(low) < 2 or low in STOPWORDS or low in INSPIRE_RESERVED or low in seen:
            continue
        seen[low] = None
    return list(seen)[:max_terms]


def phrase_terms(question: str) -> list[str]:
    """Pairs of content words adjacent in the question (no stopword in between), e.g. 'extra dimension'."""
    out: dict[str, None] = {}
    prev = None
    for tok in TOKEN.findall(question):
        low = tok.lower().strip("-")
        if len(low) < 2 or low in STOPWORDS or low in INSPIRE_RESERVED:
            prev = None
            continue
        if prev:
            out[f"{prev} {low}"] = None
        prev = low
    return list(out)


def _quote(term: str, always: bool = False) -> str:
    # Hyphens and dots confuse the INSPIRE parser ("d-brane" reads as the date operator "d"), so quote them.
    return f'"{term}"' if always or not term.isalnum() else term


def relaxed_query(question: str, quote_all: bool = False) -> str:
    return " or ".join(_quote(t, quote_all) for t in content_terms(question))


def doc_text(p: Paper, max_chars: int = 1200) -> str:
    return f"{p.title}. {p.abstract or ''}"[:max_chars]


class Reranker(Protocol):
    name: str
    # Whether to fuse the reranker's order with INSPIRE's by RRF. Measured per reranker in eval/:
    # fusion helps the weaker rerankers and hurts the cross-encoder.
    fuse_with_inspire: bool

    def scores(self, query: str, docs: Sequence[Paper]) -> list[float]: ...


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS and len(t) > 1]


class BM25Reranker:
    """Okapi BM25 over the candidate set. Cheap and dependency free, but IDF on a small pool is noisy."""

    name = "bm25"
    fuse_with_inspire = True

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b

    def scores(self, query: str, docs: Sequence[Paper]) -> list[float]:
        tfs = [Counter(_tokens(doc_text(d))) for d in docs]
        if not tfs:
            return []
        lens = [sum(tf.values()) for tf in tfs]
        avg = sum(lens) / len(lens) or 1.0
        n = len(docs)
        df = Counter(t for tf in tfs for t in tf)
        out = []
        for tf, length in zip(tfs, lens, strict=True):
            s = 0.0
            for t in set(_tokens(query)):
                if t in tf:
                    idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                    s += idf * tf[t] * (self.k1 + 1) / (tf[t] + self.k1 * (1 - self.b + self.b * length / avg))
            out.append(s)
        return out


class DenseReranker:
    """Cosine similarity of bge embeddings (fastembed, ONNX on CPU) with an on-disk vector cache."""

    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
    fuse_with_inspire = True

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5", cache_path: Path | None = None) -> None:
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:  # pragma: no cover - exercised only without the extra
            raise RuntimeError("dense reranking needs the 'semantic' extra: pip install inspire-mcp[semantic]") from exc
        import numpy as np

        self._np = np
        self.model_name = model
        self.name = f"dense:{model.split('/')[-1]}"
        self._model = TextEmbedding(model)
        cache_path = cache_path or Path(os.environ.get("INSPIRE_MCP_CACHE", Path.home() / ".cache" / "inspire-mcp"))
        cache_path.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()  # one inference at a time, and sqlite writes from one thread at a time
        self._db = sqlite3.connect(cache_path / "embeddings.sqlite", check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS emb (key TEXT PRIMARY KEY, vec BLOB)")

    def _key(self, p: Paper) -> str:
        digest = hashlib.sha1(doc_text(p).encode()).hexdigest()[:16]
        return f"{self.model_name}|{p.recid}|{digest}"

    def _embed_docs(self, docs: Sequence[Paper]):
        np = self._np
        keys = [self._key(d) for d in docs]
        cached: dict[str, bytes] = {}
        for i in range(0, len(keys), 500):
            chunk = keys[i : i + 500]
            marks = ",".join("?" * len(chunk))
            cached.update(self._db.execute(f"SELECT key, vec FROM emb WHERE key IN ({marks})", chunk).fetchall())
        missing = [i for i, k in enumerate(keys) if k not in cached]
        if missing:
            vecs = list(self._model.embed([doc_text(docs[i]) for i in missing], batch_size=32))
            rows = [(keys[i], np.asarray(v, dtype=np.float32).tobytes()) for i, v in zip(missing, vecs, strict=True)]
            self._db.executemany("INSERT OR REPLACE INTO emb VALUES (?, ?)", rows)
            self._db.commit()
            cached.update(rows)
        return np.stack([np.frombuffer(cached[k], dtype=np.float32) for k in keys])

    def scores(self, query: str, docs: Sequence[Paper]) -> list[float]:
        if not docs:
            return []
        np = self._np
        with self._lock:
            mat = self._embed_docs(docs)
            q = np.asarray(next(iter(self._model.embed([self.QUERY_PREFIX + query]))), dtype=np.float32)
        mat = mat / np.linalg.norm(mat, axis=1, keepdims=True)
        q /= np.linalg.norm(q)
        return (mat @ q).tolist()


DEFAULT_CROSS_ENCODER = "Xenova/ms-marco-MiniLM-L-6-v2"


def load_cross_encoder(text_cross_encoder: Any, model: str) -> Any:
    """A fastembed cross-encoder: a model fastembed ships, a directory with an ONNX export
    (config and tokenizer files, onnx/model.onnx), or a Hugging Face repository laid out the same way."""
    supported = {m["model"] for m in text_cross_encoder.list_supported_models()}
    if model in supported:
        return text_cross_encoder(model)
    from fastembed.common.model_description import ModelSource

    path = Path(model).expanduser()
    name = f"local/{path.resolve().name}" if path.is_dir() else model
    if name not in supported:  # registering a name twice raises
        text_cross_encoder.add_custom_model(name, sources=ModelSource(hf=name), model_file="onnx/model.onnx")
    if path.is_dir():
        return text_cross_encoder(name, specific_model_path=str(path))
    return text_cross_encoder(name)


class CrossEncoderReranker:
    """Scores (question, abstract) pairs jointly with a cross-encoder: slower per pair than comparing
    cached embeddings, but much better at telling apart abstracts on the same topic."""

    fuse_with_inspire = False
    # Only the 25 candidates BM25 ranks highest are scored: half the latency, no loss on any development set
    # and none on the two test sets (eval/rerank_lab.py, "BM25 top 25 first"; docs/evaluation.md).
    prefilter = 25

    def __init__(self, model: str = DEFAULT_CROSS_ENCODER) -> None:
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
        except ImportError as exc:  # pragma: no cover - exercised only without the extra
            raise RuntimeError("cross-encoder reranking needs the 'semantic' extra") from exc
        self.model_name = model
        self.name = f"cross-encoder:{model.rstrip('/').split('/')[-1]}"
        self._model = load_cross_encoder(TextCrossEncoder, model)
        self._lock = threading.Lock()

    def scores(self, query: str, docs: Sequence[Paper]) -> list[float]:
        if not docs:
            return []
        with self._lock:
            return [float(s) for s in self._model.rerank(query, [doc_text(d) for d in docs], batch_size=16)]


def default_reranker() -> Reranker:
    """Best reranker available: cross-encoder, then dense embeddings, then BM25 (see docs/evaluation.md)."""
    for factory in (CrossEncoderReranker, DenseReranker):
        try:
            return factory()
        except RuntimeError:
            continue
    return BM25Reranker()


def rrf(*rankings: Sequence[int], k: int = RRF_K) -> list[int]:
    fused: dict[int, float] = {}
    for ranking in rankings:
        for pos, recid in enumerate(ranking):
            fused[recid] = fused.get(recid, 0.0) + 1.0 / (k + pos + 1)
    return sorted(fused, key=lambda recid: -fused[recid])


@dataclass
class SemanticResult:
    papers: list[Paper]
    scores: dict[int, float]
    inspire_query: str
    pool_size: int
    strict_hits: int
    reranker: str
    fusion: str


Strategy = Literal["or", "multi"]


def interleave(*lists: Sequence[Paper]) -> list[Paper]:
    """Round-robin merge without duplicates, so each source keeps its best results in the pool."""
    merged: dict[int, Paper] = {}
    for i in range(max((len(x) for x in lists), default=0)):
        for x in lists:
            if i < len(x):
                merged.setdefault(x[i].recid, x[i])
    return list(merged.values())


async def _search(client: InspireClient, query: str, size: int) -> list[Paper]:
    """Hits for a query this module built. Nothing is requested when the query or the size is empty.

    HTTP 400 means INSPIRE rejected the syntax and counts as no hits, so the caller can retry with a
    quoted query. Any other failure propagates: the client has already retried timeouts and 429s, and an
    empty list must mean INSPIRE returned nothing.
    """
    if not query or size <= 0:
        return []
    try:
        _, papers = await client.search_literature(query, size=size)
    except InspireError as exc:
        if exc.status != 400:
            raise
        return []
    return papers


async def candidates(
    client: InspireClient,
    question: str,
    pool: int = 50,
    influential: int = 0,
    min_citations: int = 250,
    strategy: Strategy = "or",
    dense: DenseIndex | None = None,
) -> tuple[list[Paper], str, int]:
    """Candidate pool from the live INSPIRE index.

    Strict AND results first (high precision when they exist), then the relaxed OR query by INSPIRE
    relevance. Strategy "multi" interleaves the OR results with quoted adjacent-word phrases and a
    title-only OR query, three reformulations that miss different papers. With `influential`, that many
    candidates come from the relaxed query restricted to well cited papers, a prior for questions about
    foundational work that relevance ranking alone tends to bury. With a `dense` index (a service option,
    see dense.py), half of the pool comes from the records nearest to the question by meaning, interleaved
    with INSPIRE's; their metadata is fetched live in one more request.

    A query INSPIRE rejects (HTTP 400) counts as no hits: the raw question is often not valid syntax, and
    one rejected relaxed query is retried with every word quoted. Any other failure is raised.
    """

    async def strict_search() -> tuple[int, list[Paper]]:
        try:
            return await client.search_literature(question, size=min(pool, 25))
        except InspireError as exc:
            if exc.status == 400:  # the raw question is not valid INSPIRE syntax, e.g. unbalanced quotes
                return 0, []
            raise

    relaxed = relaxed_query(question)
    nearest = asyncio.create_task(_one_at_a_time(dense, dense.search, question, pool)) if dense else None
    try:
        # Independent queries: run them together, the client keeps to INSPIRE's rate limit.
        (strict_total, strict), loose = await asyncio.gather(strict_search(), _search(client, relaxed, pool))
        if relaxed and not loose:
            relaxed = relaxed_query(question, quote_all=True)
            loose = await _search(client, relaxed, pool)
        if strategy == "multi":
            phrases = " or ".join(f'"{p}"' for p in phrase_terms(question))
            titles = " or ".join(f"t {_quote(t)}" for t in content_terms(question))
            loose = interleave(
                loose, await _search(client, phrases, pool // 2), await _search(client, titles, pool // 2)
            )
        cited = await _search(client, f"({relaxed}) and topcite {min_citations}+", influential) if relaxed else []
        head = pool - len(cited)
        merged: dict[int, Paper] = {}
        for p in [*strict, *loose[:head], *cited, *loose[head:]]:
            merged.setdefault(p.recid, p)
        found = list(merged.values())
        if nearest is not None:
            found = interleave(found[: pool // 2], await _records(client, await nearest, merged))
        return found[:pool], relaxed, strict_total
    finally:
        # An outage raises before the dense search is awaited; consume the task so it is not left pending.
        if nearest is not None and not nearest.done():
            nearest.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await nearest
        elif nearest is not None:
            nearest.exception()


async def _records(client: InspireClient, recids: list[int], known: dict[int, Paper]) -> list[Paper]:
    """Papers for record ids, in that order: the ones not already known fetched from INSPIRE in one request."""
    missing = [r for r in recids if r not in known]
    fetched: dict[int, Paper] = {}
    if missing:
        query = " or ".join(f"recid:{r}" for r in missing)
        fetched = {p.recid: p for p in await _search(client, query, len(missing))}
    return [p for r in recids if (p := known.get(r) or fetched.get(r))]


_GATES: weakref.WeakKeyDictionary[Any, tuple[asyncio.AbstractEventLoop, asyncio.Lock]] = weakref.WeakKeyDictionary()


async def _one_at_a_time(model: Any, call: Callable[..., T], *args: Any) -> T:
    """`call(*args)` in a worker thread, one at a time per model (a reranker or the dense index).

    Models are CPU-bound and synchronous, so they run off the event loop, and two inferences at once would
    only compete for the same cores. The rerankers' own locks serialise calls too, but inside the threads:
    each waiting search would hold a thread of the loop's small default pool (CPUs + 4), and other work
    sent to threads would queue behind them. Waiting here costs a coroutine, not a thread.
    """
    loop = asyncio.get_running_loop()
    entry = _GATES.get(model)
    if entry is None or entry[0] is not loop:  # an asyncio.Lock belongs to one event loop
        entry = _GATES[model] = (loop, asyncio.Lock())
    async with entry[1]:
        return await asyncio.to_thread(call, *args)


async def _scores(reranker: Reranker, query: str, docs: Sequence[Paper]) -> list[float]:
    return await _one_at_a_time(reranker, reranker.scores, query, docs) if docs else []


@dataclass
class _Ranking:
    order: list[int]
    scores: dict[int, float]
    reranker: str
    fused: bool


async def _rank(reranker: Reranker, query: str, docs: list[Paper], fuse: bool, keep: int) -> _Ranking:
    """Order the candidates by the reranker, fused with INSPIRE's order when `fuse`.

    With `keep`, the reranker scores only the `keep` candidates BM25 ranks highest; the rest follow in BM25
    order. If the model fails at inference time, BM25 ranks every candidate, fused with INSPIRE's order,
    so the call degrades instead of failing and the candidates already fetched are kept. Any exception
    counts: onnxruntime's errors derive from Exception, not RuntimeError, and only the model runs here.
    """
    scored, rest = docs, []
    if keep and len(docs) > keep:
        bm25 = BM25Reranker().scores(query, docs)
        ranked = [d for d, _ in sorted(zip(docs, bm25, strict=True), key=lambda x: -x[1])]
        scored, rest = ranked[:keep], ranked[keep:]
    name = reranker.name
    try:
        scores = await _scores(reranker, query, scored)
    except Exception:
        log.warning("reranker %s failed, falling back to BM25", name, exc_info=True)
        fallback = BM25Reranker()
        scored, rest, name, fuse = docs, [], fallback.name, True
        scores = await asyncio.to_thread(fallback.scores, query, scored)
    by_score = [d.recid for d, _ in sorted(zip(scored, scores, strict=True), key=lambda x: -x[1])]
    by_score += [d.recid for d in rest]  # after the reranked ones, in BM25 order
    order = rrf(by_score, [d.recid for d in docs]) if fuse else by_score
    return _Ranking(order, {d.recid: round(s, 4) for d, s in zip(scored, scores, strict=True)}, name, fuse)


def _result(docs: list[Paper], ranking: _Ranking, k: int, relaxed: str, strict_total: int) -> SemanticResult:
    lookup = {d.recid: d for d in docs}
    return SemanticResult(
        papers=[lookup[r] for r in ranking.order[:k]],
        scores=ranking.scores,
        inspire_query=relaxed,
        pool_size=len(docs),
        strict_hits=strict_total,
        reranker=ranking.reranker,
        fusion="rrf(reranker, inspire)" if ranking.fused else "reranker only",
    )


async def semantic_search(
    client: InspireClient,
    question: str,
    k: int = 10,
    pool: int = 50,
    reranker: Reranker | None = None,
    fuse_with_inspire: bool | None = None,
    influential: int = 0,
    strategy: Strategy = "or",
    dense: DenseIndex | None = None,
) -> SemanticResult:
    reranker = reranker or BM25Reranker()
    if fuse_with_inspire is None:
        fuse_with_inspire = getattr(reranker, "fuse_with_inspire", True)
    docs, relaxed, strict_total = await candidates(
        client, question, pool, influential=influential, strategy=strategy, dense=dense
    )
    # A slow reranker reads only the candidates BM25 ranks highest: half the time, no measured loss.
    # Not with `influential`: those candidates are there because lexical relevance buries them.
    keep = 0 if influential else getattr(reranker, "prefilter", 0)
    ranking = await _rank(reranker, question, docs, fuse_with_inspire, keep)
    return _result(docs, ranking, k, relaxed, strict_total)


async def similar_papers(
    client: InspireClient, paper: Paper, k: int = 10, pool: int = 50, reranker: Reranker | None = None
) -> SemanticResult:
    """Papers on the same subject: candidates from the title and keywords, ranked against the abstract."""
    seed = " ".join([paper.title, *paper.keywords[:4]])
    query_text = f"{paper.title}. {paper.abstract or ''}"[:600]
    reranker = reranker or BM25Reranker()
    docs, relaxed, strict_total = await candidates(client, seed, pool + 1)
    docs = [d for d in docs if d.recid != paper.recid][:pool]
    fuse = getattr(reranker, "fuse_with_inspire", True)
    ranking = await _rank(reranker, query_text, docs, fuse, keep=0)
    return _result(docs, ranking, k, relaxed, strict_total)
