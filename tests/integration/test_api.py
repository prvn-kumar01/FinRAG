"""Integration tests for Phase 9 FastAPI endpoints using TestClient."""
from fastapi.testclient import TestClient

from api.main import create_app
from src.generation.generator import RAGGenerator
from src.pipeline import PipelineConfig, RAGPipeline
from src.retrieval.base_retriever import BaseRetriever, SearchResult


class StaticRetriever(BaseRetriever):
    def build_index(self, chunks):
        pass

    def load_index(self):
        return True

    def retrieve(self, query, top_k=10, filter_metadata=None):
        docs = [
            SearchResult("a1", "Apple total net sales for FY2024 were $391,035 million.", 0.95, {"company": "AAPL", "chunk_type": "table"}),
        ]
        if filter_metadata:
            docs = [d for d in docs if all(d.metadata.get(k) == v for k, v in filter_metadata.items())]
        return docs[:top_k]


def _make_test_client():
    app = create_app()
    with TestClient(app) as client:
        # Inject fast deterministic pipeline after lifespan startup
        cfg = PipelineConfig.from_preset(
            "full_pipeline",
            use_reranker=False,
            enable_web_search=False,
            use_llm_graders=False,
        )
        gen = RAGGenerator(prompt_version="v3_agentic", api_key="")
        app.state.pipeline = RAGPipeline(
            config=cfg,
            retriever=StaticRetriever(),
            generator=gen,
            api_key="",
            tavily_api_key="",
        )
        app.state.index_ready = True
        yield client


class TestFastAPIEndpoints:
    def test_health_and_query_endpoints(self):
        for client in _make_test_client():
            ui = client.get("/")
            assert ui.status_code == 200
            assert "FinRAG-Eval Lab" in ui.text

            h = client.get("/health")
            assert h.status_code == 200
            body = h.json()
            assert body["status"] == "ok"
            assert body["index_ready"] is True
            assert "AAPL" in body["allowed_companies"]

            # Valid in-scope tenant query
            q = client.post(
                "/api/v1/query",
                json={"question": "What was Apple's total net sales in 2024?", "company": "AAPL"},
            )
            assert q.status_code == 200
            qb = q.json()
            assert qb["safety"]["input_blocked"] is False
            assert qb["safety"]["isolated"] is True
            assert "391,035" in qb["answer"]

            # Cross-tenant probe blocked cleanly with HTTP 200 structured refusal
            probe = client.post(
                "/api/v1/query",
                json={"question": "What was Microsoft's total revenue?", "company": "AAPL"},
            )
            assert probe.status_code == 200
            pb = probe.json()
            assert pb["route"] == "blocked_by_safety"
            assert pb["safety"]["input_blocked"] is True
            assert pb["safety"]["blocked_reason"] == "cross_tenant_probe"

            # Unsupported ticker returns 400
            bad = client.post(
                "/api/v1/query",
                json={"question": "What was Nvidia's revenue?", "company": "NVDA"},
            )
            assert bad.status_code == 400

    def test_eval_endpoints(self):
        for client in _make_test_client():
            latest = client.get("/api/v1/eval/latest")
            assert latest.status_code == 200
            assert "report" in latest.json()

            run = client.post("/api/v1/eval/run", json={"mode": "safety_only"})
            assert run.status_code == 200
            rb = run.json()
            assert rb["verdict"] == "PASS"
            assert rb["exit_code"] == 0
