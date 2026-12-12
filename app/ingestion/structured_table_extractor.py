"""
Phase 59: Multi-Modal Table & Structured Markdown Schema Extractor.

Parses Markdown tables, HTML tables, and structured Key-Value specification blocks
into typed column schemas and row-level hybrid tabular-semantic retrieval chunks.
"""

from __future__ import annotations

import hashlib
import re
import threading
import time
from typing import Any

_MD_SEPARATOR_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?\s*$")
_HTML_TABLE_RE = re.compile(r"<table\b[^>]*>(.*?)</table>", re.IGNORECASE | re.DOTALL)
_HTML_ROW_RE = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.IGNORECASE | re.DOTALL)
_HTML_CELL_RE = re.compile(r"<t[hd]\b[^>]*>(.*?)</t[hd]>", re.IGNORECASE | re.DOTALL)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_KV_LINE_RE = re.compile(
    r"^\s*(?:[-*]\s+)?([A-Za-z][A-Za-z0-9 _/()-]{1,40})\s*:\s*(.+?)\s*$"
)
_NUMERIC_RE = re.compile(
    r"^[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:%|ms|s|GB|MB|KB|USD|\$)?$", re.IGNORECASE
)


def _infer_value_type(raw: str) -> str:
    val = raw.strip()
    if not val:
        return "empty"
    if val.lower() in {"true", "false", "yes", "no"}:
        return "boolean"
    cleaned = val.lstrip("$€£").rstrip("%")
    if _NUMERIC_RE.match(cleaned):
        return "numeric"
    return "string"


def _strip_html(fragment: str) -> str:
    return re.sub(r"\s+", " ", _HTML_TAG_RE.sub(" ", fragment)).strip()


class StructuredTableExtractor:
    """Extracts Markdown tables, HTML tables, and Key-Value schemas for hybrid retrieval."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._indexed_tables: dict[str, dict[str, Any]] = {}
        self._row_chunks: list[dict[str, Any]] = []
        self._total_documents = 0
        self._markdown_tables_extracted = 0
        self._html_tables_extracted = 0
        self._kv_blocks_extracted = 0
        self._total_rows_indexed = 0
        self._queries_served = 0
        self._latencies_ms: list[float] = []

    def _parse_markdown_tables(self, text: str) -> list[dict[str, Any]]:
        lines = text.splitlines()
        tables: list[dict[str, Any]] = []
        i = 0
        while i < len(lines) - 1:
            line = lines[i].strip()
            next_line = lines[i + 1].strip()
            if "|" in line and _MD_SEPARATOR_RE.match(next_line):
                headers = [c.strip() for c in line.strip("|").split("|")]
                headers = [h if h else f"col_{idx}" for idx, h in enumerate(headers)]
                rows: list[list[str]] = []
                j = i + 2
                while j < len(lines):
                    row_line = lines[j].strip()
                    if (
                        not row_line
                        or "|" not in row_line
                        or _MD_SEPARATOR_RE.match(row_line)
                    ):
                        break
                    cells = [c.strip() for c in row_line.strip("|").split("|")]
                    if len(cells) < len(headers):
                        cells.extend([""] * (len(headers) - len(cells)))
                    elif len(cells) > len(headers):
                        cells = cells[: len(headers)]
                    rows.append(cells)
                    j += 1
                if rows:
                    tables.append(
                        {
                            "format": "markdown",
                            "headers": headers,
                            "rows": rows,
                        }
                    )
                i = j
            else:
                i += 1
        return tables

    def _parse_html_tables(self, text: str) -> list[dict[str, Any]]:
        tables: list[dict[str, Any]] = []
        for table_match in _HTML_TABLE_RE.finditer(text):
            body = table_match.group(1)
            raw_rows = _HTML_ROW_RE.findall(body)
            parsed_rows: list[list[str]] = []
            for r in raw_rows:
                cells = [_strip_html(c) for c in _HTML_CELL_RE.findall(r)]
                if cells:
                    parsed_rows.append(cells)
            if len(parsed_rows) < 2:
                continue
            headers = [h if h else f"col_{idx}" for idx, h in enumerate(parsed_rows[0])]
            data_rows: list[list[str]] = []
            for r in parsed_rows[1:]:
                row_cells = list(r)
                if len(row_cells) < len(headers):
                    row_cells.extend([""] * (len(headers) - len(row_cells)))
                elif len(row_cells) > len(headers):
                    row_cells = row_cells[: len(headers)]
                data_rows.append(row_cells)
            if data_rows:
                tables.append(
                    {
                        "format": "html",
                        "headers": headers,
                        "rows": data_rows,
                    }
                )
        return tables

    def _parse_kv_blocks(self, text: str) -> list[dict[str, Any]]:
        blocks: list[dict[str, Any]] = []
        current_pairs: list[tuple[str, str]] = []
        for raw_line in text.splitlines():
            stripped = raw_line.strip()
            if "|" in stripped or stripped.startswith("<"):
                if len(current_pairs) >= 2:
                    blocks.append(self._build_kv_table(current_pairs))
                current_pairs = []
                continue
            m = _KV_LINE_RE.match(stripped)
            if m and not stripped.startswith(("http://", "https://")):
                current_pairs.append((m.group(1).strip(), m.group(2).strip()))
            else:
                if len(current_pairs) >= 2:
                    blocks.append(self._build_kv_table(current_pairs))
                current_pairs = []
        if len(current_pairs) >= 2:
            blocks.append(self._build_kv_table(current_pairs))
        return blocks

    @staticmethod
    def _build_kv_table(pairs: list[tuple[str, str]]) -> dict[str, Any]:
        return {
            "format": "key_value",
            "headers": ["Attribute", "Value"],
            "rows": [[k, v] for k, v in pairs],
        }

    def _build_schema_record(
        self,
        doc_id: str,
        table_idx: int,
        raw_table: dict[str, Any],
        tenant_id: str = "default",
    ) -> dict[str, Any]:
        headers: list[str] = raw_table["headers"]
        rows: list[list[str]] = raw_table["rows"]
        col_types: dict[str, str] = {}
        for c_idx, h in enumerate(headers):
            observed = {_infer_value_type(r[c_idx]) for r in rows if r[c_idx].strip()}
            if not observed:
                col_types[h] = "empty"
            elif len(observed) == 1:
                col_types[h] = next(iter(observed))
            else:
                col_types[h] = "mixed"

        digest = hashlib.sha256(
            f"{tenant_id}:{doc_id}:{table_idx}:{','.join(headers)}".encode()
        ).hexdigest()[:12]
        table_id = f"tbl_{digest}"

        row_records: list[dict[str, Any]] = []
        for r_idx, r_vals in enumerate(rows):
            cell_map = {headers[c_idx]: r_vals[c_idx] for c_idx in range(len(headers))}
            semantic_text = "; ".join(f"{k}: {v}" for k, v in cell_map.items() if v)
            row_records.append(
                {
                    "chunk_id": f"{table_id}_r{r_idx}",
                    "table_id": table_id,
                    "doc_id": doc_id,
                    "tenant_id": tenant_id,
                    "format": raw_table["format"],
                    "row_index": r_idx,
                    "headers": headers,
                    "cell_map": cell_map,
                    "column_types": col_types,
                    "semantic_text": semantic_text,
                }
            )

        return {
            "table_id": table_id,
            "doc_id": doc_id,
            "tenant_id": tenant_id,
            "format": raw_table["format"],
            "headers": headers,
            "column_types": col_types,
            "row_count": len(row_records),
            "rows": row_records,
        }

    def ingest_document(
        self,
        doc_id: str,
        content: str,
        tenant_id: str = "default",
        extract_kv: bool = True,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        if not content or not content.strip():
            raise ValueError("content must not be empty")

        md_tables = self._parse_markdown_tables(content)
        html_tables = self._parse_html_tables(content)
        kv_tables = self._parse_kv_blocks(content) if extract_kv else []

        combined = md_tables + html_tables + kv_tables
        schema_tables: list[dict[str, Any]] = []
        for idx, raw_tbl in enumerate(combined):
            schema_tables.append(
                self._build_schema_record(
                    doc_id=doc_id,
                    table_idx=idx,
                    raw_table=raw_tbl,
                    tenant_id=tenant_id,
                )
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            self._total_documents += 1
            self._markdown_tables_extracted += len(md_tables)
            self._html_tables_extracted += len(html_tables)
            self._kv_blocks_extracted += len(kv_tables)
            self._latencies_ms.append(elapsed_ms)

            # Replace any prior rows for this doc_id + tenant_id
            self._row_chunks = [
                rc
                for rc in self._row_chunks
                if not (rc["doc_id"] == doc_id and rc["tenant_id"] == tenant_id)
            ]
            for tbl in schema_tables:
                self._indexed_tables[tbl["table_id"]] = tbl
                self._row_chunks.extend(tbl["rows"])
                self._total_rows_indexed += tbl["row_count"]

        return {
            "doc_id": doc_id,
            "tenant_id": tenant_id,
            "tables_extracted": len(schema_tables),
            "breakdown": {
                "markdown": len(md_tables),
                "html": len(html_tables),
                "key_value": len(kv_tables),
            },
            "rows_indexed": sum(t["row_count"] for t in schema_tables),
            "tables": schema_tables,
            "latency_ms": round(elapsed_ms, 3),
        }

    def query_rows(
        self,
        query: str,
        tenant_id: str = "default",
        column_filters: dict[str, str] | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        q_terms = set(re.findall(r"[a-zA-Z0-9_.-]+", query.lower()))
        filters = {k.lower(): str(v).lower() for k, v in (column_filters or {}).items()}

        with self._lock:
            candidates = [rc for rc in self._row_chunks if rc["tenant_id"] == tenant_id]

        scored: list[tuple[float, dict[str, Any]]] = []
        for rc in candidates:
            cell_map_lower = {
                k.lower(): str(v).lower() for k, v in rc["cell_map"].items()
            }
            if filters:
                matched_all = True
                for fk, fv in filters.items():
                    if fk not in cell_map_lower or fv not in cell_map_lower[fk]:
                        matched_all = False
                        break
                if not matched_all:
                    continue

            row_terms = set(re.findall(r"[a-zA-Z0-9_.-]+", rc["semantic_text"].lower()))
            if not q_terms:
                score = 1.0
            else:
                overlap = len(q_terms & row_terms)
                if overlap == 0 and not filters:
                    continue
                score = overlap / max(len(q_terms), 1)
            scored.append((score, rc))

        scored.sort(key=lambda item: (item[0], -item[1]["row_index"]), reverse=True)
        top_hits = [
            {
                **rc,
                "hybrid_score": round(float(score), 4),
            }
            for score, rc in scored[:top_k]
        ]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            self._queries_served += 1
            self._latencies_ms.append(elapsed_ms)

        return {
            "query": query,
            "tenant_id": tenant_id,
            "matched_rows": len(top_hits),
            "results": top_hits,
            "latency_ms": round(elapsed_ms, 3),
        }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            avg_latency = (
                sum(self._latencies_ms) / len(self._latencies_ms)
                if self._latencies_ms
                else 0.0
            )
            return {
                "phase": "Phase 59 — Multi-Modal Table & Structured Markdown Schema Extractor",
                "total_documents_processed": self._total_documents,
                "indexed_tables": len(self._indexed_tables),
                "active_row_chunks": len(self._row_chunks),
                "markdown_tables_extracted": self._markdown_tables_extracted,
                "html_tables_extracted": self._html_tables_extracted,
                "kv_blocks_extracted": self._kv_blocks_extracted,
                "queries_served": self._queries_served,
                "avg_latency_ms": round(avg_latency, 3),
            }
