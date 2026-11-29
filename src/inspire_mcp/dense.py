"""Experimental local semantic index of INSPIRE, for services: candidates that keyword search misses.

INSPIRE's search matches words. A question describing a paper in other words often leaves the paper out of
the candidates, and no reranker can then find it. A dense index of the records' titles and abstracts
returns the nearest records by meaning; semantic_search takes half of its candidates from it and half from
INSPIRE (`candidates(..., dense=...)`).
Experimental: on agent-written development questions it raised the share of targets among the 50
candidates (0.39 -> 0.50 for citation-like descriptions, 0.61 -> 0.82 for famous papers), but the answers
did not improve on a fresh test set (docs/evaluation.md), so it is off by default.

The index holds vectors and record ids only, no text: the records found are fetched from INSPIRE live, and
papers newer than the index still come from the live keyword search. Only records whose abstract comes from
arXiv are indexed (arXiv metadata is CC0). Layout of an index directory:

    index.json    model, query prefix, record count, newest earliest-date covered
    index.npz     `vectors` float16, one normalized row per record (loaded as float32: ~1.3 GB for
                  836k x 384), and `recids` int64 INSPIRE record ids in the same order; one file, replaced
                  atomically, so a server starting during an update never reads half of it

    inspire-mcp index download DIR         # a prebuilt index from Hugging Face, checked against its sha256
    inspire-mcp index build DIR            # every record: ~15 h on an 8-core CPU (17 min on a GPU, train/)
    inspire-mcp index update DIR           # records since the newest date in the index
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import shutil
from collections.abc import AsyncIterator
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from .client import InspireClient

log = logging.getLogger(__name__)

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
# Hugging Face dataset with a prebuilt index (train/export_index_hf.py); vectors of CC0 arXiv metadata
DEFAULT_REPO = "JacopoTorasso/inspire-hep-dense-index"
# bge retrieval models expect this before a query (not before a passage); fastembed does not add it
QUERY_PREFIXES = {"BAAI/bge": "Represent this sentence for searching relevant passages: "}
HARVEST_QUERY = "abstracts.source:arXiv"
HARVEST_FIELDS = "control_number,titles.title,abstracts,earliest_date"
PAGE, RESULT_LIMIT = 1000, 10_000
FIRST_DATE = date(1960, 1, 1)
MAX_CHARS = 1200  # semantic.doc_text


def query_prefix(model: str) -> str:
    return next((p for k, p in QUERY_PREFIXES.items() if model.startswith(k)), "")


def _record(m: dict[str, Any]) -> tuple[int, str, str] | None:
    """(recid, text to embed, earliest date) of a record with an arXiv abstract."""
    abstract = next((a["value"] for a in m.get("abstracts", []) if a.get("source") == "arXiv"), None)
    if not abstract or not m.get("titles"):
        return None
    return m["control_number"], f"{m['titles'][0]['title']}. {abstract}"[:MAX_CHARS], str(m.get("earliest_date", ""))


async def _range(client: InspireClient, lo: date, hi: date) -> list[tuple[int, str, str]] | None:
    """Records whose earliest date is in [lo, hi]; None when more than the search API returns (split it)."""
    query = f"{HARVEST_QUERY} and de {lo.isoformat()}->{hi.isoformat()}"
    rows: list[tuple[int, str, str]] = []
    page = 1
    while True:
        data = await client._get("/literature", {"q": query, "size": PAGE, "page": page, "fields": HARVEST_FIELDS})
        total = data["hits"]["total"]
        if total > RESULT_LIMIT:
            return None
        rows += [r for h in data["hits"]["hits"] if (r := _record(h["metadata"]))]
        if page * PAGE >= total:
            return rows
        page += 1


def _months(first: date, last: date) -> list[tuple[date, date]]:
    out, start = [], first
    while start <= last:
        nxt = date(start.year + start.month // 12, start.month % 12 + 1, 1)
        out.append((start, min(nxt - timedelta(days=1), last)))
        start = nxt
    return out


async def harvest(client: InspireClient, since: date = FIRST_DATE) -> AsyncIterator[list[tuple[int, str, str]]]:
    """Batches of (recid, text, earliest date), month by month, within INSPIRE's rate limit (the client's)."""

    async def fetch(lo: date, hi: date) -> list[tuple[int, str, str]]:
        rows = await _range(client, lo, hi)
        if rows is not None:
            return rows
        if lo == hi:
            raise RuntimeError(f"more than {RESULT_LIMIT} records on {lo}")
        mid = lo + (hi - lo) // 2
        return await fetch(lo, mid) + await fetch(mid + timedelta(days=1), hi)

    for lo, hi in _months(since, date.today()):
        yield await fetch(lo, hi)


def _embedder(model: str) -> Any:
    try:
        from fastembed import TextEmbedding
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise RuntimeError("the dense index needs the 'semantic' extra") from exc
    return TextEmbedding(model)


def sha256(file: Path) -> str:
    digest = hashlib.sha256()
    with open(file, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(path: Path, repo: str = DEFAULT_REPO, revision: str | None = None) -> dict[str, Any]:
    """Install the prebuilt index of a Hugging Face dataset into `path`, after checking the file against the
    sha256 in its index.json. Returns that metadata. `inspire-mcp index update` then adds newer records."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise RuntimeError("downloading the index needs the 'semantic' extra") from exc
    meta_file = hf_hub_download(repo, "index.json", repo_type="dataset", revision=revision)
    meta = json.loads(Path(meta_file).read_text())
    npz = Path(hf_hub_download(repo, "index.npz", repo_type="dataset", revision=revision))
    if meta.get("sha256") and sha256(npz) != meta["sha256"]:
        raise RuntimeError(f"{repo}: index.npz does not match the sha256 in index.json")
    path.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(npz, path / "index.npz.tmp")
    os.replace(path / "index.npz.tmp", path / "index.npz")
    (path / "index.json.tmp").write_text(json.dumps(meta, indent=1))
    os.replace(path / "index.json.tmp", path / "index.json")
    return meta


def save(path: Path, recids: Any, vectors: Any, model: str, newest: str) -> None:
    """Write an index directory; each file is written aside and renamed into place."""
    import numpy as np

    path.mkdir(parents=True, exist_ok=True)
    with open(path / "index.npz.tmp", "wb") as f:
        np.savez(f, recids=recids.astype(np.int64), vectors=vectors.astype(np.float16))
    os.replace(path / "index.npz.tmp", path / "index.npz")
    meta = {
        "model": model,
        "query_prefix": query_prefix(model),
        "records": int(len(recids)),
        "newest": newest,
        "sha256": sha256(path / "index.npz"),
    }
    (path / "index.json.tmp").write_text(json.dumps(meta, indent=1))
    os.replace(path / "index.json.tmp", path / "index.json")


def _embed(embedder: Any, texts: list[str]) -> Any:
    import numpy as np

    emb = np.array(list(embedder.embed(texts, batch_size=64)), dtype=np.float32)
    return emb / np.linalg.norm(emb, axis=1, keepdims=True)


async def build(
    path: Path, model: str = DEFAULT_MODEL, update: bool = False, client: InspireClient | None = None
) -> int:
    """Build the index in `path`, or with `update` add the records dated since its newest date. Returns
    the number of records embedded in this run."""
    import numpy as np

    path.mkdir(parents=True, exist_ok=True)
    meta = json.loads((path / "index.json").read_text()) if update else {}
    model = meta.get("model", model)
    since = date.fromisoformat(meta["newest"]) - timedelta(days=31) if update else FIRST_DATE
    embedder = _embedder(model)
    recids: list[int] = []
    vectors: list[Any] = []
    newest = meta.get("newest", FIRST_DATE.isoformat())
    async with client or InspireClient() as inspire:
        async for batch in harvest(inspire, since):
            if not batch:
                continue
            emb = await asyncio.to_thread(_embed, embedder, [text for _, text, _ in batch])
            vectors.append(emb.astype(np.float16))
            recids += [r for r, _, _ in batch]
            dates = [d[:10] for _, _, d in batch if d]
            newest = max([newest, *dates])
            log.info("index: %d records embedded", len(recids))
    new_ids = np.array(recids, dtype=np.int64)
    new_vecs = np.concatenate(vectors) if vectors else np.zeros((0, 0), dtype=np.float16)
    if update and (path / "index.npz").exists():
        with np.load(path / "index.npz") as old:
            old_ids, old_vecs = old["recids"], old["vectors"]
        keep = ~np.isin(old_ids, new_ids)  # a re-embedded record replaces its old row
        new_ids = np.concatenate([old_ids[keep], new_ids])
        new_vecs = np.concatenate([old_vecs[keep], new_vecs]) if len(new_vecs) else old_vecs[keep]
    # a record listed twice (e.g. harvested in two months) keeps one row: the last, most recently fetched
    _, from_end = np.unique(new_ids[::-1], return_index=True)
    last = np.sort(len(new_ids) - 1 - from_end)
    save(path, new_ids[last], new_vecs[last], model, newest)
    return len(recids)


LOAD_ROWS = 1 << 14  # vectors converted at a time: a 12.5 MB block of float16 at 384 dimensions


def load_arrays(npz: Path, rows: int = LOAD_ROWS) -> tuple[Any, Any]:
    """Record ids and float32 vectors of an index.npz.

    The float16 matrix is read and converted a block of rows at a time, so loading holds the float32 matrix
    and one block instead of also the whole float16 one: 1.09 instead of 1.51 times the float32 matrix
    (tracemalloc, same load time), 1.3 instead of 1.9 GB at 836k records. A reload keeps the old index
    serving until the new one is ready: its peak drops from about 3.2 GB, at the 3Gi the Kubernetes
    manifest gives a server with the index, to about 2.6 GB.
    """
    import zipfile

    import numpy as np

    read_header = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}
    with zipfile.ZipFile(npz) as archive:
        with archive.open("recids.npy") as f:
            recids = np.lib.format.read_array(f)
        with archive.open("vectors.npy") as f:
            version = np.lib.format.read_magic(f)
            shape, fortran, dtype = read_header[version](f) if version in read_header else ((), True, np.float16)
            if fortran or len(shape) != 2:  # not as save() writes it: read it whole
                with np.load(npz) as arrays:
                    return recids, arrays["vectors"].astype(np.float32)
            dtype = np.dtype(dtype)
            vectors = np.empty(shape, dtype=np.float32)
            row_bytes = shape[1] * dtype.itemsize
            for start in range(0, shape[0], rows):
                n = min(rows, shape[0] - start)
                block = f.read(n * row_bytes)
                if len(block) != n * row_bytes:
                    raise ValueError(f"{npz}: vectors end after {start} of {shape[0]} rows")
                vectors[start : start + n] = np.frombuffer(block, dtype=dtype).reshape(n, shape[1])
    return recids, vectors


class DenseIndex:
    """Nearest INSPIRE records to a question by meaning (cosine similarity of the model's embeddings)."""

    def __init__(self, path: Path, embedder: Any = None) -> None:
        meta = json.loads((path / "index.json").read_text())
        self.path, self.model, self.prefix = path, meta["model"], meta.get("query_prefix", "")
        self.newest = meta.get("newest")
        # float32 in memory: a matrix-vector product in ~50 ms for 836k records (float16 is ~20x slower in numpy)
        self._recids, self._vectors = load_arrays(path / "index.npz")
        if len(self._recids) != len(self._vectors):
            raise ValueError(f"{path}: {len(self._recids)} record ids for {len(self._vectors)} vectors")
        self.records = len(self._recids)
        self._embedder = embedder or _embedder(self.model)
        self.name = f"dense-index:{self.model.split('/')[-1]}:{self.records}"

    def search(self, question: str, k: int) -> list[int]:
        import numpy as np

        q = np.asarray(next(iter(self._embedder.embed([self.prefix + question]))), dtype=np.float32)
        scores = self._vectors @ (q / np.linalg.norm(q))
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        return [int(r) for r in self._recids[top[np.argsort(-scores[top])]]]
