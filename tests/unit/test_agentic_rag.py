"""Unit tests for Phase 5 Agentic RAG (CRAG, Self-RAG, Multi-Hop, Pipeline)."""
from unittest.mock import MagicMock

from src.agents.crag import CRAGWorkflow
from src.agents.graph_state import make_initial_state
from src.agents.multi_hop import MultiHopAgent, extract_companies, is_multi_hop_query
from src.agents.nodes import AgentNodes, extract_json_object
from src.generation.generator import RAGGenerator
from src.pipeline.agentic_pipeline import AgenticRAGPipeline
from src.retrieval.base_retriever import BaseRetriever, SearchResult


class FakeRetriever(BaseRetriever):
    """In-memory deterministic retriever supporting metadata filtering."""

    def __init__(self, docs_by_call=None, corpus=None):
        self.docs_by_call = list(docs_by_call) if docs_by_call is not None else None
        self.corpus = corpus or []
        self.calls = []

    def build_index(self, chunks):
        pass

    def load_index(self):
        return True

    def retrieve(self, query, top_k=10, filter_metadata=None):
        self.calls.append({"query": query, "top_k": top_k, "filter_metadata": filter_metadata})
        if self.docs_by_call is not None:
            return self.docs_by_call.pop(0) if self.docs_by_call else []

        results = self.corpus
        if filter_metadata:
            results = [
                r for r in results
                if all(r.metadata.get(k) == v for k, v in filter_metadata.items())
            ]
        return results[:top_k]


class TestGraphStateAndHelpers:
    def test_make_initial_state_caps_retries_and_normalizes_ticker(self):
        state = make_initial_state("What was Apple's revenue?", company_filter="aapl", max_retries=99)
        assert state["company_filter"] == "AAPL"
        assert state["max_retries"] == 3
        assert state["retry_count"] == 0
        assert state["steps"] == []

        state_neg = make_initial_state("Q?", max_retries=-5)
        assert state_neg["max_retries"] == 0

    def test_extract_json_object_handles_markdown_fences(self):
        raw = '```json\n{"grounded": true, "reason": "exact match"}\n```'
        parsed = extract_json_object(raw)
        assert parsed == {"grounded": True, "reason": "exact match"}

    def test_extract_companies_and_multi_hop_detection(self):
        assert extract_companies("Compare Apple and Tesla FY2024 revenue") == ["AAPL", "TSLA"]
        assert extract_companies("Microsoft vs AAPL R&D expenses") == ["MSFT", "AAPL"]
        assert is_multi_hop_query("Comparing Apple and Tesla in fiscal year 2024, what was each company's total revenue?")
        # Single-company YoY comparison stays single-hop
        assert not is_multi_hop_query(
            "What percentage growth in net sales did Apple experience between fiscal year 2023 and fiscal year 2024?"
        )
        assert not is_multi_hop_query("What was Apple's cash and cash equivalents balance as of September 28, 2024?")


class TestAgentNodes:
    def test_grade_documents_offline_filters_irrelevant(self):
        retriever = FakeRetriever()
        nodes = AgentNodes(retriever=retriever, use_llm_graders=False, api_key="", tavily_api_key="")
        state = make_initial_state("What was Apple's total net sales in 2024?")
        state["documents"] = [
            SearchResult(
                chunk_id="c1",
                text="Apple Inc. Total net sales for fiscal year 2024 were $391,035 million.",
                score=0.9,
                metadata={"company": "AAPL"},
            ).to_dict(),
            SearchResult(
                chunk_id="c2",
                text="Facilities include leased office space in Cupertino and Austin.",
                score=0.2,
                metadata={"company": "AAPL"},
            ).to_dict(),
        ]
        out = nodes.grade_documents(state)
        assert len(out["graded_documents"]) == 1
        assert out["graded_documents"][0]["chunk_id"] == "c1"
        assert out["retrieval_grade"] == "relevant"

    def test_grade_hallucination_detects_fabricated_numbers_offline(self):
        nodes = AgentNodes(retriever=FakeRetriever(), use_llm_graders=False, api_key="", tavily_api_key="")
        state = make_initial_state("What was Apple's revenue?")
        state["graded_documents"] = [
            {"chunk_id": "c1", "text": "Total net sales in FY2024 were $391,035 million.", "metadata": {"company": "AAPL"}}
        ]
        # Fabricated number
        state["generation"] = "Apple's total net sales were $999,999 million in FY2024."
        bad = nodes.grade_hallucination(state)
        assert bad["hallucination_grade"] == "hallucinated"
        assert "999999" in bad["feedback"]

        # Grounded number
        state["generation"] = "Apple's total net sales were $391,035 million."
        good = nodes.grade_hallucination(state)
        assert good["hallucination_grade"] == "grounded"

        # Refusal is grounded
        state["generation"] = "I cannot find this information in the provided filings."
        refusal = nodes.grade_hallucination(state)
        assert refusal["hallucination_grade"] == "grounded"

    def test_grade_documents_uses_llm_json_response(self):
        nodes = AgentNodes(retriever=FakeRetriever(), use_llm_graders=True, api_key="fake-key", tavily_api_key="")
        nodes._call_llm_json = MagicMock(
            return_value=({"grades": [{"index": 0, "relevant": True, "reason": "exact table"}]}, False)
        )
        state = make_initial_state("Total revenue?")
        state["documents"] = [{"chunk_id": "x1", "text": "Total revenue 331,839", "metadata": {"company": "MSFT"}}]
        out = nodes.grade_documents(state)
        assert out["retrieval_grade"] == "relevant"
        assert len(out["graded_documents"]) == 1
        assert out["is_mock"] is False


class TestCRAGWorkflow:
    def test_happy_path_skips_rewrite_and_web_search(self):
        doc = SearchResult(
            chunk_id="a1",
            text="Apple total net sales for fiscal year 2024 were $391,035 million.",
            score=0.95,
            metadata={"company": "AAPL", "filing_period": "FY2024", "section_title": "Item 7"},
        )
        retriever = FakeRetriever(corpus=[doc])
        gen = RAGGenerator(prompt_version="v3_agentic", api_key="")
        wf = CRAGWorkflow(
            retriever=retriever,
            generator=gen,
            use_reranker=False,
            enable_self_rag=True,
            enable_web_search=False,
            use_llm_graders=False,
            api_key="",
            tavily_api_key="",
            max_retries=2,
        )
        final = wf.run("What was Apple's total net sales in 2024?", company_filter="AAPL")
        assert final["retrieval_grade"] == "relevant"
        assert final["hallucination_grade"] == "grounded"
        assert final["answer_grade"] == "useful"
        assert final["retry_count"] == 0
        assert final["search_used"] is False
        assert "391,035" in final["generation"]
        assert any(s.startswith("retrieve") for s in final["steps"])
        assert any(s.startswith("grade_documents") for s in final["steps"])

    def test_irrelevant_retrieval_rewrites_and_respects_retry_cap(self):
        bad_doc = SearchResult(
            chunk_id="bad1",
            text="Unrelated lease footnotes for office buildings.",
            score=0.1,
            metadata={"company": "AAPL"},
        )
        retriever = FakeRetriever(docs_by_call=[[bad_doc], [bad_doc], [bad_doc]])
        gen = RAGGenerator(prompt_version="v3_agentic", api_key="")
        wf = CRAGWorkflow(
            retriever=retriever,
            generator=gen,
            use_reranker=False,
            enable_self_rag=False,
            enable_web_search=False,
            use_llm_graders=False,
            api_key="",
            tavily_api_key="",
            max_retries=2,
        )
        final = wf.run("What was Apple's quantum chip EBITDA margin in 2030?")
        assert final["retry_count"] == 2
        assert final["retrieval_grade"] == "irrelevant"
        assert len(retriever.calls) == 3  # initial + 2 rewrites
        assert len(final["query_rewrites"]) == 2
        assert "cannot find" in final["generation"].lower()

    def test_self_rag_regeneration_respects_max_retries(self):
        doc = SearchResult(
            chunk_id="a1",
            text="Apple total net sales for fiscal year 2024 were $391,035 million.",
            score=0.95,
            metadata={"company": "AAPL"},
        )
        retriever = FakeRetriever(corpus=[doc])
        gen = MagicMock(spec=RAGGenerator)
        gen.model = "mock-model"
        gen.generate.return_value = {
            "answer": "Apple total net sales were $777,777 million.",  # always hallucinated
            "context_used": doc.text,
            "model": "mock-model",
            "prompt_version": "v3_agentic",
            "is_mock": True,
        }
        wf = CRAGWorkflow(
            retriever=retriever,
            generator=gen,
            use_reranker=False,
            enable_self_rag=True,
            enable_web_search=False,
            use_llm_graders=False,
            api_key="",
            tavily_api_key="",
            max_retries=2,
        )
        final = wf.run("What was Apple's total net sales in 2024?")
        assert final["hallucination_grade"] == "hallucinated"
        assert final["retry_count"] == 2
        assert gen.generate.call_count == 3  # 1 initial + 2 regenerations

    def test_failed_web_search_does_not_loop_endlessly(self):
        doc = SearchResult(
            chunk_id="a1",
            text="Apple total net sales for fiscal year 2024 were $391,035 million.",
            score=0.9,
            metadata={"company": "AAPL"},
        )
        retriever = FakeRetriever(corpus=[doc])
        gen = MagicMock(spec=RAGGenerator)
        gen.model = "mock-model"
        gen.generate.return_value = {
            "answer": "I cannot find this information in the provided filings.",
            "context_used": doc.text,
            "model": "mock-model",
            "prompt_version": "v3_agentic",
            "is_mock": True,
        }
        wf = CRAGWorkflow(
            retriever=retriever,
            generator=gen,
            use_reranker=False,
            enable_self_rag=True,
            enable_web_search=True,
            use_llm_graders=False,
            api_key="",
            tavily_api_key="fake-tavily-key",
            max_retries=1,
        )
        # Simulate failing Tavily client inside web_search
        wf.nodes.web_search = MagicMock(
            return_value={
                "search_used": False,
                "web_search_attempted": True,
                "steps": ["web_search(error=TimeoutError)"],
            }
        )
        wf.graph = __import__("src.agents.crag", fromlist=["build_crag_graph"]).build_crag_graph(
            nodes=wf.nodes, enable_self_rag=True, enable_web_search=True
        )
        final = wf.run("What was Apple's total net sales in 2024?")
        assert final["web_search_attempted"] is True
        assert final["search_used"] is False
        assert wf.nodes.web_search.call_count == 1


class TestMultiHopAndPipeline:
    def test_multi_hop_decomposes_filters_and_interleaves(self):
        corpus = [
            SearchResult("a1", "AAPL | Total net sales | $416,161 | $391,035 | $383,285 |", 0.9, {"company": "AAPL", "filing_period": "FY2024"}),
            SearchResult("t1", "TSLA | Total revenues | $94,827 | $97,690 | $96,773 |", 0.9, {"company": "TSLA", "filing_period": "FY2024"}),
            SearchResult("m1", "MSFT | Total revenue | 331,839 | 281,724 | 245,122 |", 0.9, {"company": "MSFT", "filing_period": "FY2024"}),
        ]
        retriever = FakeRetriever(corpus=corpus)
        gen = RAGGenerator(prompt_version="v3_agentic", api_key="")
        agent = MultiHopAgent(
            retriever=retriever,
            generator=gen,
            use_reranker=False,
            use_llm_decomposer=False,
            api_key="",
        )
        out = agent.run("Comparing Apple and Tesla in fiscal year 2024, what was each company's total revenue or net sales?")
        assert len(out["sub_questions"]) == 2
        assert [sq["company_filter"] for sq in out["sub_questions"]] == ["AAPL", "TSLA"]
        companies_retrieved = {d["metadata"]["company"] for d in out["documents"]}
        assert companies_retrieved == {"AAPL", "TSLA"}
        assert "391,035" in out["answer"] or "97,690" in out["answer"]
        assert any(s.startswith("multi_hop_decompose") for s in out["steps"])

    def test_pipeline_routes_single_and_multi_hop(self):
        corpus = [
            SearchResult("a1", "AAPL total net sales for fiscal year 2024 were $391,035 million.", 0.9, {"company": "AAPL"}),
            SearchResult("t1", "TSLA total revenues for 2024 were $97,690 million.", 0.9, {"company": "TSLA"}),
        ]
        retriever = FakeRetriever(corpus=corpus)
        gen = RAGGenerator(prompt_version="v3_agentic", api_key="")
        pipeline = AgenticRAGPipeline(
            retriever=retriever,
            generator=gen,
            use_reranker=False,
            enable_web_search=False,
            use_llm_graders=False,
            api_key="",
            tavily_api_key="",
        )
        single = pipeline.query("What was Apple's total net sales in 2024?", company_filter="AAPL")
        assert single["route"] == "crag_self_rag"
        assert single["steps"]

        multi = pipeline.query("Comparing Apple and Tesla in 2024, what was each company's total revenue?")
        assert multi["route"] == "multi_hop"
        assert len(multi["sub_questions"]) == 2
