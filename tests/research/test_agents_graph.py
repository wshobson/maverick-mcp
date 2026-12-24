"""Tests for `maverick.research.agents.graph.DeepResearchAgent`.

Fully mocked: fake search clients (no network), a deterministic fake chat
model (no real LLM calls, no API keys). Pins the behaviors this task's
brief calls for: the graph runs to completion and produces a typed
`ResearchReport` from fixture search results; persona conditioning
appears in the prompts the fake model receives; error propagation
(no configured search client, and an all-providers-failure run, both
resolve cleanly rather than hanging or raising an unhandled exception).
"""

from __future__ import annotations

import asyncio
import json
import re
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("langgraph")

from langchain_core.messages import HumanMessage, SystemMessage  # noqa: E402

from maverick.research.agents.graph import (  # noqa: E402
    DeepResearchAgent,
    ResearchAgentError,
)
from maverick.research.types import (  # noqa: E402
    InsufficientEvidenceError,
    ResearchReport,
    SearchLimitError,
)

from ._fakes import FakeChatModel, FakeSearchClient, make_source  # noqa: E402


def _analysis_json(direction: str = "bullish", confidence: float = 0.8) -> str:
    return json.dumps(
        {
            "KEY_INSIGHTS": ["Key insight one"],
            "SENTIMENT": {"direction": direction, "confidence": confidence},
            "RISK_FACTORS": ["A risk"],
            "OPPORTUNITIES": ["An opportunity"],
            "CREDIBILITY": 0.8,
            "RELEVANCE": 0.7,
            "SUMMARY": "A summary.",
        }
    )


def _dispatching_responder(messages: list) -> str:
    """Route by which node's system prompt is present -- content analysis
    gets JSON, synthesis gets free text -- deterministic regardless of
    call ordering under concurrent batches."""
    system = next((m.content for m in messages if isinstance(m, SystemMessage)), "")
    if "financial research synthesizer" in system:
        return "Executive summary: strong fundamentals with moderate risk."
    return _analysis_json()


def _fixture_search_client(count: int = 3) -> FakeSearchClient:
    return FakeSearchClient(
        results=[
            make_source(
                url=f"https://sec.gov/filing-{i}",
                title=f"Filing {i}",
                content=f"Company reports strong growth and revenue in period {i}.",
                published_date="2026-06-01T00:00:00+00:00",
            )
            for i in range(count)
        ]
    )


def _agent(**kwargs) -> DeepResearchAgent:
    llm = FakeChatModel(responder=_dispatching_responder)
    client = _fixture_search_client()
    return DeepResearchAgent(llm=llm, search_clients=[client], **kwargs)


class TestGraphReachesTerminalStateWithTypedReport:
    def test_research_comprehensive_returns_research_report(self) -> None:
        agent = _agent(persona="moderate")

        report = asyncio.run(
            agent.research_comprehensive(topic="AAPL", session_id="s-1")
        )

        assert isinstance(report, ResearchReport)
        assert report.status == "success"
        assert report.agent_type == "deep_research"
        assert report.persona == "moderate"
        assert report.research_topic == "AAPL"
        assert report.sources_analyzed > 0
        assert report.confidence_score > 0.0
        assert len(report.citations) == report.sources_analyzed
        assert report.execution_time_ms >= 0.0

    def test_research_topic_wrapper_delegates(self) -> None:
        agent = _agent()
        report = asyncio.run(agent.research_topic("AAPL outlook", session_id="s-2"))
        assert report.research_topic == "AAPL outlook"

    def test_research_company_comprehensive_builds_topic_from_symbol(self) -> None:
        agent = _agent()
        report = asyncio.run(
            agent.research_company_comprehensive("MSFT", session_id="s-3")
        )
        assert report.research_topic is not None
        assert "MSFT" in report.research_topic

    def test_analyze_market_sentiment_selects_sentiment_branch_and_completes(
        self,
    ) -> None:
        """`focus_areas=["sentiment", ...]` drives `_route_specialized_analysis`
        to the "sentiment" branch, exercising the fixed single-dispatch
        routing (see graph.py's module docstring) end to end -- this would
        raise `InvalidUpdateError` under the legacy dual-dispatch bug."""
        agent = _agent()
        report = asyncio.run(agent.analyze_market_sentiment("AAPL", session_id="s-4"))
        assert isinstance(report, ResearchReport)
        assert report.status == "success"


class TestPersonaConditioning:
    def test_persona_appears_in_captured_synthesis_prompt(self) -> None:
        llm = FakeChatModel(responder=_dispatching_responder)
        client = _fixture_search_client()
        agent = DeepResearchAgent(
            llm=llm, search_clients=[client], persona="aggressive"
        )

        asyncio.run(agent.research_comprehensive(topic="TSLA", session_id="s-5"))

        synthesis_prompts = [
            m
            for messages in llm.captured_prompts
            for m in messages
            if isinstance(m, HumanMessage) and "Synthesize comprehensive" in m.content
        ]
        assert len(synthesis_prompts) == 1
        assert "aggressive investor" in synthesis_prompts[0].content

    def test_persona_appears_in_content_analysis_prompts(self) -> None:
        llm = FakeChatModel(responder=_dispatching_responder)
        client = _fixture_search_client()
        agent = DeepResearchAgent(
            llm=llm, search_clients=[client], persona="conservative"
        )

        asyncio.run(agent.research_comprehensive(topic="KO", session_id="s-6"))

        analysis_prompts = [
            m
            for messages in llm.captured_prompts
            for m in messages
            if isinstance(m, HumanMessage) and "conservative investor" in m.content
        ]
        assert len(analysis_prompts) > 0


class TestErrorPropagation:
    def test_no_search_clients_raises_clean_error(self) -> None:
        llm = FakeChatModel(responder=_dispatching_responder)
        agent = DeepResearchAgent(llm=llm, search_clients=[])

        with pytest.raises(ResearchAgentError):
            asyncio.run(agent.research_comprehensive(topic="AAPL", session_id="s-7"))

    def test_all_providers_failing_completes_without_hanging(self) -> None:
        """Failed providers must stop before synthesis."""
        llm = FakeChatModel(responder=_dispatching_responder)
        failing_client = FakeSearchClient(fail=True)
        agent = DeepResearchAgent(llm=llm, search_clients=[failing_client])

        with pytest.raises(InsufficientEvidenceError):
            asyncio.run(agent.research_comprehensive(topic="AAPL", session_id="s-8"))
        assert not llm.captured_prompts

    def test_search_limit_reaches_the_caller_when_nothing_was_found(self) -> None:
        """A provider's limit message says what to do next, so it replaces the
        generic "no usable sources" text."""

        class LimitedClient(FakeSearchClient):
            async def search(self, query, num_results=10, timeout_budget=None):
                raise SearchLimitError("free limit reached, set A_KEY")

        llm = FakeChatModel(responder=_dispatching_responder)
        agent = DeepResearchAgent(llm=llm, search_clients=[LimitedClient()])

        with pytest.raises(InsufficientEvidenceError, match="set A_KEY"):
            asyncio.run(agent.research_comprehensive(topic="AAPL", session_id="s-8"))
        assert not llm.captured_prompts

    def test_search_limit_does_not_discard_results_already_found(self) -> None:
        class LimitedClient(FakeSearchClient):
            async def search(self, query, num_results=10, timeout_budget=None):
                raise SearchLimitError("free limit reached, set A_KEY")

        agent = DeepResearchAgent(
            llm=FakeChatModel(responder=_dispatching_responder),
            search_clients=[LimitedClient(), _fixture_search_client()],
        )
        report = asyncio.run(
            agent.research_comprehensive(topic="AAPL", session_id="s-8")
        )
        assert report.status == "success"

    def test_failed_searches_are_logged_without_the_query(self, caplog) -> None:
        agent = DeepResearchAgent(
            llm=FakeChatModel(responder=_dispatching_responder),
            search_clients=[FakeSearchClient(fail=True)],
        )
        with pytest.raises(InsufficientEvidenceError):
            asyncio.run(
                agent.research_comprehensive(topic="private topic", session_id="s-8")
            )
        assert "simulated provider failure" in caplog.text
        assert "private topic" not in caplog.text

    def test_llm_failure_during_synthesis_raises_research_agent_error(
        self, caplog
    ) -> None:
        def failing_synth_responder(messages: list) -> str:
            system = next(
                (m.content for m in messages if isinstance(m, SystemMessage)), ""
            )
            if "financial research synthesizer" in system:
                raise RuntimeError("simulated LLM outage")
            return _analysis_json()

        llm = FakeChatModel(responder=failing_synth_responder)
        client = _fixture_search_client()
        agent = DeepResearchAgent(llm=llm, search_clients=[client])

        with pytest.raises(ResearchAgentError):
            asyncio.run(
                agent.research_comprehensive(topic="private topic", session_id="s-9")
            )
        assert "simulated LLM outage" in caplog.text
        assert "private topic" not in caplog.text


class TestDefaultLlmSeam:
    def test_no_llm_injected_and_unconfigured_raises_clear_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Constructing without an injected `llm` falls back to
        `platform.llm.get_llm()` -- with no `LLM_PROVIDER` configured that
        raises a clear, typed error rather than hanging or silently
        defaulting to some provider."""
        monkeypatch.delenv("LLM_PROVIDER", raising=False)

        with pytest.raises(ValueError, match="No LLM configured"):
            DeepResearchAgent(search_clients=[_fixture_search_client()])


@pytest.mark.parametrize("include_competitive_analysis", [True, False])
def test_company_competitive_flag_runs_actual_specialized_agent_once(
    monkeypatch, include_competitive_analysis
):
    from maverick.research.agents import subagents

    competitive = AsyncMock(wraps=subagents.run_competitive_research)
    monkeypatch.setattr(subagents, "run_competitive_research", competitive)
    report = asyncio.run(
        _agent().research_company_comprehensive(
            "AAPL",
            "competitive",
            include_competitive_analysis=include_competitive_analysis,
        )
    )
    assert report.status == "success"
    assert competitive.await_count == int(include_competitive_analysis)


def test_all_rejected_sources_stop_before_synthesis(monkeypatch):
    from maverick.research.agents import synthesis

    llm = FakeChatModel(responder=_dispatching_responder)
    agent = DeepResearchAgent(llm=llm, search_clients=[_fixture_search_client()])
    monkeypatch.setattr(synthesis, "meets_credibility_threshold", lambda score: False)
    with pytest.raises(InsufficientEvidenceError):
        asyncio.run(agent.research_comprehensive("AAPL", "rejected"))
    assert llm.captured_prompts
    assert not any(
        isinstance(message, SystemMessage)
        and "financial research synthesizer" in message.content
        for messages in llm.captured_prompts
        for message in messages
    )


class _TaggedSearchClient(FakeSearchClient):
    """New pages for every search, marked by which step asked: the main searches ask
    for 5 results each, and the extra searches of a specialized step for fewer."""

    def __init__(self, shared_url: str | None = None) -> None:
        super().__init__()
        self.shared_url = shared_url

    async def search(self, query, num_results=10, timeout_budget=None):
        self.queries.append(query)
        kind = "main" if num_results == 5 else "extra"
        base = f"https://{kind}-{len(self.queries)}.org"
        urls = [f"{base}/{i}" for i in range(num_results)]
        if self.shared_url:
            urls[0] = self.shared_url
        return [make_source(url=url, title=url, content=url) for url in urls]


def _tagged_responder(messages: list) -> str:
    """Three insights per page, each naming its page. Extra pages are bearish."""
    if "financial research synthesizer" in str(messages[0].content):
        return "Summary."
    page = re.search(r"https://\S+", str(messages[-1].content))
    assert page is not None
    return json.dumps(
        {
            "KEY_INSIGHTS": [f"{page.group()} insight {i}" for i in range(3)],
            "SENTIMENT": {
                "direction": "bearish" if "extra" in page.group() else "bullish",
                "confidence": 0.8,
            },
            "RISK_FACTORS": [f"{page.group()} risk {i}" for i in range(3)],
            "OPPORTUNITIES": [f"{page.group()} chance {i}" for i in range(3)],
            "CREDIBILITY": 0.9,
            "RELEVANCE": 0.9,
        }
    )


def _read_pages(llm: FakeChatModel) -> list[str]:
    """The page each content-analysis call was given."""
    return [
        re.search(r"https://\S+", str(prompt[-1].content)).group()  # ty: ignore
        for prompt in llm.captured_prompts
        if "financial research synthesizer" not in str(prompt[0].content)
    ]


_EXTRA_SEARCH_RUNS = [
    pytest.param(
        lambda agent: agent.research_company_comprehensive(
            "AAPL", "extra", include_competitive_analysis=True
        ),
        "moderate",
        id="competitors",
    ),
    pytest.param(
        lambda agent: agent.analyze_market_sentiment("AAPL", "extra"),
        "moderate",
        id="sentiment",
    ),
    pytest.param(
        lambda agent: agent.research_topic("AAPL", "extra"),
        "day_trader",
        id="day_trader",
    ),
]


@pytest.mark.parametrize(("run", "persona"), _EXTRA_SEARCH_RUNS)
def test_extra_searches_reach_the_summary_and_the_results(run, persona) -> None:
    llm = FakeChatModel(responder=_tagged_responder, captured_prompts=[])
    agent = DeepResearchAgent(
        llm=llm, search_clients=[_TaggedSearchClient()], persona=persona
    )

    report = asyncio.run(run(agent))

    pages = _read_pages(llm)
    assert {"main", "extra"} == {re.split(r"[/-]", page)[2] for page in pages}

    # Every page that was paid for is in the summary prompt, the citations and the counts.
    summary_prompt = str(llm.captured_prompts[-1][-1].content)
    assert all(page in summary_prompt for page in pages)
    assert sorted(c.url for c in report.citations) == sorted(pages)
    assert report.sources_analyzed == len(pages)
    assert report.findings["overall_sentiment"]["source_count"] == len(pages)

    # The tools show only the first 3 to 5 points, so both kinds must be among them.
    implications = report.findings["investment_implications"]
    for points in (
        report.findings["key_insights"][:3],
        report.findings["risk_assessment"][:3],
        implications["opportunities"][:3],
        implications["threats"][:3],
    ):
        assert any("main" in point for point in points)
        assert any("extra" in point for point in points)


def test_a_page_found_by_both_steps_is_read_once() -> None:
    llm = FakeChatModel(responder=_tagged_responder, captured_prompts=[])
    client = _TaggedSearchClient(shared_url="https://shared-page.org/a")
    agent = DeepResearchAgent(llm=llm, search_clients=[client])

    report = asyncio.run(agent.analyze_market_sentiment("AAPL", "shared"))

    pages = _read_pages(llm)
    assert pages.count("https://shared-page.org/a") == 1
    assert len(report.citations) == len(pages) == len(set(pages))


def test_extra_searches_can_carry_a_report_on_their_own() -> None:
    class OnlyExtraFinds(_TaggedSearchClient):
        async def search(self, query, num_results=10, timeout_budget=None):
            found = await super().search(query, num_results, timeout_budget)
            return [] if num_results == 5 else found

    agent = DeepResearchAgent(
        llm=FakeChatModel(responder=_tagged_responder),
        search_clients=[OnlyExtraFinds()],
    )
    report = asyncio.run(agent.analyze_market_sentiment("AAPL", "only-extra"))
    assert report.sources_analyzed > 0


@pytest.mark.parametrize(
    ("max_sources", "depth", "persona", "main", "extra", "searches"),
    [
        pytest.param(None, "standard", "moderate", 5, 0, 2, id="no-limit"),
        pytest.param(2, "standard", "moderate", 2, 0, 2, id="lower-than-the-depth"),
        pytest.param(50, "standard", "moderate", 5, 0, 2, id="cannot-raise-the-depth"),
        pytest.param(None, "standard", "day_trader", 5, 10, 7, id="extra-no-limit"),
        pytest.param(12, "standard", "day_trader", 5, 5, 7, id="extra-one-per-search"),
        pytest.param(8, "standard", "day_trader", 5, 3, 5, id="extra-fewer-searches"),
        pytest.param(5, "standard", "day_trader", 5, 0, 2, id="no-room-for-extra"),
    ],
)
def test_max_sources_limits_the_pages_read(
    max_sources, depth, persona, main, extra, searches
) -> None:
    """Each page read is a paid model call, and so is each search on most providers, so
    an extra search runs only when a page it finds can still be read."""
    llm = FakeChatModel(responder=_tagged_responder, captured_prompts=[])
    client = _TaggedSearchClient()
    agent = DeepResearchAgent(
        llm=llm,
        search_clients=[client],
        persona=persona,
        default_depth=depth,
        max_sources=max_sources,
    )

    report = asyncio.run(agent.research_topic("AAPL", "limit"))

    pages = _read_pages(llm)
    assert sum("main" in page for page in pages) == main
    assert sum("extra" in page for page in pages) == extra
    assert len(client.queries) == searches
    assert report.sources_analyzed == len(report.citations) == main + extra
