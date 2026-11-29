import asyncio
import time

import httpx
import pytest
import respx

from inspire_mcp.client import BASE_URL, InspireClient, InspireError, identifier_query, parse_author, parse_paper

from .conftest import ATLAS_HIGGS, MATHML_TITLE, WITTEN, hits


@pytest.mark.parametrize(
    ("ident", "query"),
    [
        ("1124337", "recid:1124337"),
        ("1207.7214", "arxiv:1207.7214"),
        ("arXiv:1207.7214v2", "arxiv:1207.7214"),
        ("hep-th/9711200", "arxiv:hep-th/9711200"),
        ("10.1016/j.physletb.2012.08.020", 'doi:"10.1016/j.physletb.2012.08.020"'),
        ("doi:10.1103/PhysRevLett.116.061102", 'doi:"10.1103/PhysRevLett.116.061102"'),
        # links, as users and agents paste them
        ("https://inspirehep.net/literature/1124337", "recid:1124337"),
        ("inspirehep.net/api/literature/1124337/?ui-citation-summary=true", "recid:1124337"),
        ("https://arxiv.org/abs/1207.7214v2", "arxiv:1207.7214"),
        ("http://export.arxiv.org/pdf/1207.7214.pdf", "arxiv:1207.7214"),
        ("https://arxiv.org/abs/hep-th/9711200#", "arxiv:hep-th/9711200"),
        ("https://doi.org/10.1103/PhysRevLett.116.061102", 'doi:"10.1103/PhysRevLett.116.061102"'),
        ("https://dx.doi.org/10.1007%2FJHEP01%282016%29001", 'doi:"10.1007/JHEP01(2016)001"'),
    ],
)
def test_identifier_query(ident, query):
    assert identifier_query(ident) == query


@pytest.mark.parametrize(
    "ident", ["higgs boson", "https://inspirehep.net/authors/983328", "https://example.org/literature/1124337"]
)
def test_identifier_query_rejects_free_text_and_other_links(ident):
    with pytest.raises(InspireError):
        identifier_query(ident)


def test_parse_paper_prefers_arxiv_abstract_and_truncates_authors():
    paper = parse_paper(ATLAS_HIGGS)
    assert paper.abstract.startswith("A search for the Standard Model")
    assert len(paper.authors) == 5 and paper.author_count == 2932
    assert paper.journal == "Phys.Lett.B 716 1" and paper.year == 2012
    assert paper.arxiv_id == "1207.7214" and paper.collaborations == ["ATLAS"]
    assert paper.url == "https://inspirehep.net/literature/1124337"


def test_parse_paper_strips_mathml_and_falls_back_to_earliest_date():
    paper = parse_paper(MATHML_TITLE)
    assert paper.title == "Observation of a J/ψ state"
    assert paper.year == 2023 and paper.abstract is None


def test_parse_author_current_institution():
    author = parse_author(WITTEN)
    assert (author.bai, author.current_institution) == ("Edward.Witten.1", "Princeton, Inst. Advanced Study")


@respx.mock
async def test_search_sends_query_fields_and_sort():
    route = respx.get(f"{BASE_URL}/literature").mock(return_value=httpx.Response(200, json=hits(ATLAS_HIGGS, total=42)))
    async with InspireClient(min_interval=0) as client:
        total, papers = await client.search_literature("cn atlas", size=3, sort="mostcited")
    params = route.calls.last.request.url.params
    assert (params["q"], params["size"], params["sort"]) == ("cn atlas", "3", "mostcited")
    assert "citation_count" in params["fields"]
    assert total == 42 and papers[0].recid == 1124337


@respx.mock
async def test_retries_on_rate_limit(monkeypatch):
    monkeypatch.setattr("inspire_mcp.client._retry_after", lambda resp, attempt: 0)
    respx.get(f"{BASE_URL}/literature").mock(
        side_effect=[httpx.Response(429), httpx.Response(200, json=hits(ATLAS_HIGGS))]
    )
    async with InspireClient(min_interval=0) as client:
        _, papers = await client.search_literature("x")
    assert len(papers) == 1


@respx.mock
async def test_http_error_raises():
    respx.get(f"{BASE_URL}/literature").mock(return_value=httpx.Response(500))
    async with InspireClient(min_interval=0) as client:
        with pytest.raises(InspireError, match="500") as raised:
            await client.search_literature("x")
    assert raised.value.status == 500


@respx.mock
async def test_citing_papers_uses_refersto():
    route = respx.get(f"{BASE_URL}/literature").mock(return_value=httpx.Response(200, json=hits(total=17848)))
    async with InspireClient(min_interval=0) as client:
        total, _ = await client.citing_papers(1124337, size=2)
    assert route.calls.last.request.url.params["q"] == "refersto:recid:1124337" and total == 17848


@respx.mock
async def test_transport_errors_back_off_outside_the_lock(monkeypatch):
    respx.get(f"{BASE_URL}/literature").mock(
        side_effect=[
            httpx.ConnectError("down"),
            httpx.ConnectError("down"),
            httpx.Response(200, json=hits(ATLAS_HIGGS)),
        ]
    )
    async with InspireClient(min_interval=0) as client:
        backoffs = []

        def fake_backoff(attempt):
            backoffs.append((attempt, client._lock.locked()))
            return 0

        monkeypatch.setattr("inspire_mcp.client._backoff", fake_backoff)
        _, papers = await client.search_literature("x")
    assert len(papers) == 1
    assert backoffs == [(0, False), (1, False)]


@respx.mock
async def test_transport_errors_exhaust_retries(monkeypatch):
    monkeypatch.setattr("inspire_mcp.client._backoff", lambda attempt: 0)
    route = respx.get(f"{BASE_URL}/literature").mock(side_effect=httpx.ConnectError("down"))
    async with InspireClient(min_interval=0, max_retries=2) as client:
        with pytest.raises(InspireError, match="unreachable: ConnectError"):
            await client.search_literature("x")
    assert route.call_count == 3


@respx.mock
async def test_user_agent_names_project_and_version():
    from inspire_mcp import __version__

    route = respx.get(f"{BASE_URL}/literature").mock(return_value=httpx.Response(200, json=hits(ATLAS_HIGGS)))
    async with InspireClient(min_interval=0) as client:
        await client.search_literature("x")
    agent = route.calls.last.request.headers["User-Agent"]
    assert agent == f"inspire-mcp/{__version__} (+https://github.com/JacopoTorasso/inspire-mcp)"


class _SlowTransport(httpx.AsyncBaseTransport):
    """Answers every request after a delay and records start times and peak concurrency."""

    def __init__(self, delay: float) -> None:
        self.delay, self.starts, self.active, self.peak = delay, [], 0, 0

    async def handle_async_request(self, request):
        self.starts.append(time.monotonic())
        self.active += 1
        self.peak = max(self.peak, self.active)
        await asyncio.sleep(self.delay)
        self.active -= 1
        return httpx.Response(200, json=hits(ATLAS_HIGGS), request=request)


async def test_requests_overlap_instead_of_queueing():
    transport = _SlowTransport(delay=0.2)
    async with InspireClient(transport=transport, cache_ttl=0) as client:
        await asyncio.gather(*(client.search_literature(f"q{i}") for i in range(3)))
    assert transport.peak == 3


async def test_rate_window_is_kept():
    transport = _SlowTransport(delay=0)
    async with InspireClient(transport=transport, cache_ttl=0, max_requests=2, period=0.3) as client:
        await asyncio.gather(*(client.search_literature(f"q{i}") for i in range(3)))
    starts = sorted(transport.starts)
    assert starts[1] - starts[0] < 0.1
    assert starts[2] - starts[0] >= 0.3 - 1e-3
