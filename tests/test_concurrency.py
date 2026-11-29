import asyncio
import threading
import time

import httpx
import respx
from mcp import Client

from inspire_mcp import InspireClient, build_server
from inspire_mcp.client import BASE_URL
from inspire_mcp.semantic import semantic_search

from .conftest import ATLAS_HIGGS, hits


class SlowReranker:
    """CPU-bound like a real model: blocks its thread for half a second."""

    name = "slow"
    fuse_with_inspire = False

    def scores(self, query, docs):
        time.sleep(0.5)
        return [0.0 for _ in docs]


@respx.mock
async def test_reranking_does_not_block_other_requests():
    respx.get(f"{BASE_URL}/literature").mock(return_value=httpx.Response(200, json=hits(ATLAS_HIGGS)))
    server = build_server(InspireClient(min_interval=0, cache_ttl=0), reranker=SlowReranker())
    async with Client(server) as client:
        done: dict[str, float] = {}
        start = time.perf_counter()

        async def slow():
            await client.call_tool("semantic_search", {"question": "higgs boson"})
            done["semantic"] = time.perf_counter() - start

        async def fast():
            await asyncio.sleep(0.05)  # let the slow call reach the reranker first
            await client.call_tool("search_literature", {"query": "higgs"})
            done["search"] = time.perf_counter() - start

        await asyncio.gather(slow(), fast())
    # The property that matters, independent of machine load: the fast call does not wait for the
    # slow one. With a blocked event loop it would finish after it.
    assert done["search"] < done["semantic"], done
    assert done["semantic"] >= 0.5


class CountingThreads:
    """Records how many worker threads are inside `scores` at once. It has no lock of its own, unlike the
    real models, so any overlap comes from the callers."""

    name = "threads"
    fuse_with_inspire = False

    def __init__(self) -> None:
        self.active = self.peak = 0
        self._lock = threading.Lock()

    def scores(self, query, docs):
        with self._lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
        time.sleep(0.05)
        with self._lock:
            self.active -= 1
        return [0.0 for _ in docs]


@respx.mock
async def test_concurrent_searches_wait_for_the_model_without_holding_threads():
    respx.get(f"{BASE_URL}/literature").mock(return_value=httpx.Response(200, json=hits(ATLAS_HIGGS)))
    reranker = CountingThreads()
    async with InspireClient(min_interval=0) as client:
        results = await asyncio.gather(
            *(semantic_search(client, f"higgs boson {i}", reranker=reranker) for i in range(6))
        )
    assert len(results) == 6
    # Searches queue on the event loop; only the one running inference holds a worker thread.
    assert reranker.peak == 1


def test_readyz_waits_for_warmup_and_metrics_count_calls():
    from starlette.testclient import TestClient

    from inspire_mcp.metrics import Metrics

    metrics = Metrics()
    server = build_server(InspireClient(min_interval=0), reranker=SlowReranker(), warmup=True, metrics=metrics)
    app = server.streamable_http_app()
    with TestClient(app) as http:
        assert http.get("/healthz").status_code == 200
        first = http.get("/readyz")
        assert first.status_code == 503 and first.json()["ready"] is False
        deadline = time.time() + 5
        while http.get("/readyz").status_code != 200 and time.time() < deadline:
            time.sleep(0.05)
        assert http.get("/readyz").json() == {"ready": True, "reranker": "slow"}
        metrics.observe("get_paper", "ok", 0.07)
        body = http.get("/metrics").text
    assert 'inspire_mcp_tool_calls_total{tool="get_paper",outcome="ok"} 1' in body
    assert 'inspire_mcp_tool_latency_seconds_bucket{tool="get_paper",le="0.1"} 1' in body
    assert 'inspire_mcp_ready{reranker="slow"} 1' in body


@respx.mock
async def test_tool_calls_are_recorded_in_metrics():
    from inspire_mcp.metrics import Metrics

    respx.get(f"{BASE_URL}/literature").mock(return_value=httpx.Response(500))
    metrics = Metrics()
    async with Client(build_server(InspireClient(min_interval=0), metrics=metrics)) as client:
        await client.call_tool("search_literature", {"query": "higgs"})
        await client.call_tool("export_citations", {"identifiers": []})
    body = metrics.render()
    assert 'tool="search_literature",outcome="upstream_error"} 1' in body
    assert 'tool="export_citations",outcome="error"} 1' in body
