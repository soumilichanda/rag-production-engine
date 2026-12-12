"""Async pytest suite for Phase 59: Multi-Modal Table & Structured Markdown Schema Extractor."""

import pytest
from httpx import ASGITransport, AsyncClient

from app.ingestion.structured_table_extractor import StructuredTableExtractor
from app.main import app


def test_markdown_html_and_kv_schema_extraction():
    extractor = StructuredTableExtractor()
    doc = """
# Service Tier Matrix

| Tier | Latency_SLA | Replicas | Multi_Region |
| :--- | :---: | :---: | :---: |
| Standard | 45ms | 2 | false |
| Enterprise | 12ms | 6 | true |

<table>
  <thead><tr><th>Region</th><th>Endpoint</th><th>Active</th></tr></thead>
  <tbody>
    <tr><td>us-east-1</td><td><code>rag-use1.internal</code></td><td>yes</td></tr>
    <tr><td>eu-central-1</td><td><code>rag-euc1.internal</code></td><td>yes</td></tr>
  </tbody>
</table>

Hardware Profile:
Accelerator: NVIDIA H100
VRAM: 80GB
Precision: FP8
"""
    report = extractor.ingest_document(doc_id="spec_v59", content=doc, tenant_id="acme")
    assert report["tables_extracted"] == 3
    assert report["breakdown"] == {"markdown": 1, "html": 1, "key_value": 1}
    assert report["rows_indexed"] == 7

    md_table = report["tables"][0]
    assert md_table["column_types"]["Latency_SLA"] == "numeric"
    assert md_table["column_types"]["Replicas"] == "numeric"
    assert md_table["column_types"]["Multi_Region"] == "boolean"
    assert md_table["column_types"]["Tier"] == "string"


def test_hybrid_row_query_and_tenant_isolation():
    extractor = StructuredTableExtractor()
    extractor.ingest_document(
        doc_id="pricing_alpha",
        tenant_id="tenant_a",
        content=(
            "| Model | Context_Window | Cost_Per_1M |\n"
            "| --- | --- | --- |\n"
            "| gemini-flash | 1000000 | $0.15 |\n"
            "| gemini-pro | 2000000 | $1.25 |\n"
        ),
    )
    extractor.ingest_document(
        doc_id="pricing_beta",
        tenant_id="tenant_b",
        content=(
            "| Model | Context_Window | Cost_Per_1M |\n"
            "| --- | --- | --- |\n"
            "| internal-70b | 128000 | $0.90 |\n"
        ),
    )

    res_a = extractor.query_rows(
        query="gemini context window",
        tenant_id="tenant_a",
        column_filters={"Model": "pro"},
    )
    assert res_a["matched_rows"] == 1
    assert res_a["results"][0]["cell_map"]["Model"] == "gemini-pro"
    assert res_a["results"][0]["cell_map"]["Cost_Per_1M"] == "$1.25"

    res_b = extractor.query_rows(query="gemini", tenant_id="tenant_b")
    assert res_b["matched_rows"] == 0


@pytest.mark.asyncio
async def test_structured_table_gateway_endpoints():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        ingest_resp = await client.post(
            "/v1/rag/ingest/tables",
            json={
                "doc_id": "sla_matrix_59",
                "tenant_id": "org_59",
                "content": (
                    "| Component | Target_P99 | Owner |\n"
                    "| --- | --- | --- |\n"
                    "| VectorStore | 8ms | CoreInfra |\n"
                    "| Reranker | 14ms | SearchML |\n"
                ),
            },
        )
        assert ingest_resp.status_code == 200
        ingest_data = ingest_resp.json()
        assert ingest_data["tables_extracted"] == 1
        assert ingest_data["rows_indexed"] == 2

        query_resp = await client.post(
            "/v1/rag/query/tables",
            json={
                "query": "VectorStore latency",
                "tenant_id": "org_59",
                "column_filters": {"Owner": "CoreInfra"},
            },
        )
        assert query_resp.status_code == 200
        q_data = query_resp.json()
        assert q_data["matched_rows"] == 1
        assert q_data["results"][0]["cell_map"]["Target_P99"] == "8ms"

        telem_resp = await client.get("/v1/rag/tables/telemetry")
        assert telem_resp.status_code == 200
        telem_data = telem_resp.json()
        assert telem_data["structured_tables"]["markdown_tables_extracted"] >= 1
