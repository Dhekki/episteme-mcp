"""Tests for Zero-Dependency CPU MCP Server (PalaceMCPService + MCPStdioServer)."""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from palace import ColdStore, MentalPalace
from palace.mcp_server import (
    DEFAULT_PROTOCOL_VERSION,
    MCPStdioServer,
    PalaceMCPService,
    ResourceNotFoundError,
)
from palace.mental_palace import EpistemicControllerError


def _seed_v1_v2_documents(service: PalaceMCPService) -> Dict[str, Any]:
    """Ingest v1 (obsolete model) and v2 (updated mechanism) documents."""
    v1_doc = service.ingest_document(
        doc_id="paper_v1",
        title="Early model of confined growth arrest",
        source="Lab Notebook v1",
        published_year=2022,
        text=(
            "Results\n"
            "Early hypothesis posited that spectinomycin translational arrest immediately halts "
            "osmolyte synthesis and stops growth-induced pressure rise inside confined channels. "
            "Unique marker V1_OBSOLETE_MARKER_2022 was recorded in the preliminary assay."
        ),
    )
    v2_doc = service.ingest_document(
        doc_id="paper_v2",
        title="Pre-existing enzymes drive confined overpressurization",
        source="Nature Microbiology",
        published_year=2026,
        text=(
            "Results\n"
            "Direct measurements show that under continuous nutrient perfusion, spectinomycin "
            "does not prevent growth-induced pressure rise because pre-existing metabolic enzymes "
            "continue synthesizing intracellular osmolytes at 120 kPa/h. "
            "Unique marker V2_ACTIVE_MARKER_2026 confirms sustained turgor buildup."
        ),
    )
    return {"v1_doc": v1_doc, "v2_doc": v2_doc}


def test_service_full_lifecycle_and_budget_profiles(tmp_path: Path) -> None:
    palace_dir = tmp_path / "palace"
    service = PalaceMCPService(palace_dir=str(palace_dir), default_profile="balanced_7b")

    docs = _seed_v1_v2_documents(service)
    v1_ptr = docs["v1_doc"]["chunk_ids"][0]
    v2_ptr = docs["v2_doc"]["chunk_ids"][0]
    assert docs["v1_doc"]["chunk_count"] == 1
    assert docs["v1_doc"]["chunks_preview"][0]["chunk_id"] == v1_ptr
    assert len(docs["v1_doc"]["chunks_preview"][0]["preview"]) <= 180

    # SCL controller rejects hallucinated pointer
    with pytest.raises(EpistemicControllerError):
        service.propose_claim(
            cause="Spectinomycin",
            relation="stops",
            effect="Growth-induced pressure",
            evidence_ptrs=["paper_v1::c9999"],
        )

    # Propose v1 claim (negative polarity) then conflicting v2 claim (positive polarity)
    c1_res = service.propose_claim(
        cause="Spectinomycin",
        relation="inhibits",
        effect="Growth-induced pressure",
        evidence_ptrs=[v1_ptr],
        polarity=-1,
        mechanism="Early model assumed halting translation stops osmolyte accumulation.",
        boundary_conditions=["continuous nutrient perfusion"],
        confidence=0.75,
        domain="biophysics",
    )
    c2_res = service.propose_claim(
        cause="Spectinomycin",
        relation="permits",
        effect="Growth-induced pressure",
        evidence_ptrs=[v2_ptr],
        polarity=1,
        mechanism="Pre-existing enzymes continue synthesizing osmolytes despite translation block.",
        boundary_conditions=["continuous nutrient perfusion"],
        quantitative_note="120 kPa/h pressure buildup",
        confidence=0.95,
        domain="biophysics",
    )
    c1_id = c1_res["claim"]["claim_id"]
    c2_id = c2_res["claim"]["claim_id"]
    assert c2_res["claim"]["status"] == "contested"
    assert any("Epistemic conflict detected" in w for w in c2_res["warnings"])

    # Revise belief via supersede
    rev_res = service.revise_belief(
        action="supersede",
        target_claim_id=c1_id,
        new_claim_id=c2_id,
        reason="2026 perfusion measurements refute translational-arrest pressure halt.",
    )
    assert rev_res["status"] == "superseded"
    assert rev_res["superseded_by"] == c2_id
    assert rev_res["event"]["event_type"] == "supersede"

    # Sleep consolidation (deterministic CPU EvoSCM + fallback note when LLM unconfigured)
    sleep_res = service.sleep_consolidate(use_llm_adjudicator=True)
    assert sleep_res["llm_adjudicator_used"] is False
    assert "note" in sleep_res
    assert sleep_res["active_claims_after"] >= 1

    # Query across all three budget profiles
    for profile in ("compact_3b", "balanced_7b", "full_cloud"):
        q_res = service.query(
            query="Does spectinomycin stop growth-induced pressure under continuous nutrient perfusion?",
            budget_profile=profile,
            include_historical=True,
            include_cold_excerpts=True,
        )
        assert q_res["budget_profile"] == profile
        assert q_res["context_chars"] == len(q_res["formatted_context"])
        assert q_res["context_chars"] > 0
        assert "OUTDATED / SUPERSEDED" in q_res["formatted_context"]
        assert any(c["claim_id"] == c2_id for c in q_res["active_claims"])
        assert any(c["claim_id"] == c1_id and c["status"] == "superseded" for c in q_res["historical_claims"])
        cold_ids = [p["chunk_id"] for p in q_res["cold_ptrs"]]
        assert v1_ptr not in cold_ids
        assert "V1_OBSOLETE_MARKER_2022" not in q_res["formatted_context"]

    # Explicit max_chars cap
    tight = service.query(
        query="spectinomycin growth-induced pressure",
        budget_profile="compact_3b",
        max_chars=900,
    )
    assert tight["context_chars"] <= 900

    # O(1) dereference chunks (found + missing)
    deref = service.dereference_chunks([v2_ptr, "nonexistent::c0000", v2_ptr])
    assert len(deref["chunks"]) == 1
    assert deref["chunks"][0]["chunk_id"] == v2_ptr
    assert "V2_ACTIVE_MARKER_2026" in deref["chunks"][0]["text"]
    assert deref["missing_ids"] == ["nonexistent::c0000"]

    # Curiosity frontier & resources
    frontier = service.curiosity_frontier(top_k=5)
    assert "curiosity_frontier" in frontier
    assert frontier["stats"]["documents"] == 2
    assert json.loads(service.read_resource("palace://stats"))["documents"] == 2
    rev_log = json.loads(service.read_resource("palace://revision-log"))
    assert any(e["event_type"] == "supersede" for e in rev_log)
    assert isinstance(json.loads(service.read_resource("palace://curiosity-frontier")), list)

    with pytest.raises(ResourceNotFoundError):
        service.read_resource("palace://unknown")


def test_revise_belief_falsify_and_validation(tmp_path: Path) -> None:
    service = PalaceMCPService(palace_dir=str(tmp_path / "palace"))
    doc = service.ingest_document(
        doc_id="d1",
        title="Control assay",
        text="ProteinX appeared to trigger lysis in early buffer, later disproved in purified control.",
    )
    ptr = doc["chunk_ids"][0]
    clm = service.propose_claim(
        cause="ProteinX",
        relation="causes",
        effect="Lysis",
        evidence_ptrs=[ptr],
        boundary_conditions=["standard buffer"],
    )
    cid = clm["claim"]["claim_id"]

    with pytest.raises(EpistemicControllerError):
        service.revise_belief(action="falsify", target_claim_id=cid, reason="missing ptrs")

    res = service.revise_belief(
        action="falsify",
        target_claim_id=cid,
        reason="Purified control showed zero lysis.",
        evidence_ptrs=[ptr],
    )
    assert res["status"] == "falsified"
    assert res["event"]["event_type"] == "falsify"


def test_asymmetric_external_reload(tmp_path: Path) -> None:
    palace_dir = tmp_path / "shared_palace"
    service = PalaceMCPService(palace_dir=str(palace_dir), auto_save=True)
    docs = _seed_v1_v2_documents(service)
    v1_ptr = docs["v1_doc"]["chunk_ids"][0]
    v2_ptr = docs["v2_doc"]["chunk_ids"][0]

    c1 = service.propose_claim(
        cause="OldRegime",
        relation="blocks",
        effect="Turgor",
        evidence_ptrs=[v1_ptr],
        polarity=-1,
        boundary_conditions=["perfusion"],
    )
    c1_id = c1["claim"]["claim_id"]

    # External worker process opens the palace from disk, adds a new claim, supersedes c1, and saves
    external = MentalPalace.load(str(palace_dir))
    c2, _ = external.propose_claim(
        cause_name="NewEnzymeFlux",
        relation="drives",
        effect_name="Turgor",
        evidence_ptrs=[v2_ptr],
        polarity=1,
        boundary_conditions=["perfusion"],
        quantitative_note="120 kPa/h",
    )
    external.supersede_claim(c1_id, c2.claim_id, reason="External Ollama indexer updated mechanism.")
    external.save(str(palace_dir))

    # Running service must automatically reload disk changes before answering query
    q_res = service.query("NewEnzymeFlux Turgor perfusion")
    active_ids = {c["claim_id"] for c in q_res["active_claims"]}
    hist_ids = {c["claim_id"] for c in q_res["historical_claims"]}
    assert c2.claim_id in active_ids
    assert c1_id in hist_ids
    assert service.get_stats()["claims_by_status"].get("superseded") == 1


def _run_stdio_frames(server: MCPStdioServer, lines: List[str]) -> List[Dict[str, Any]]:
    in_buf = io.StringIO("\n".join(lines) + "\n")
    out_buf = io.StringIO()
    server.serve_streams(in_buf, out_buf)
    raw_out = [ln for ln in out_buf.getvalue().splitlines() if ln.strip()]
    return [json.loads(ln) for ln in raw_out]


def test_mcp_stdio_protocol_and_error_handling(tmp_path: Path) -> None:
    service = PalaceMCPService(palace_dir=str(tmp_path / "mcp_palace"))
    server = MCPStdioServer(service)

    frames = [
        # 1. Initialize with supported 2025-03-26 protocol
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-03-26", "capabilities": {}},
            }
        ),
        # 2. Notification: MUST produce zero response frames
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        # 3. Ping
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}),
        # 4. Malformed JSON -> -32700 Parse error, server stays alive
        "{this is not valid json",
        # 5. Unknown method -> -32601 Method not found
        json.dumps({"jsonrpc": "2.0", "id": 3, "method": "nonexistent/method"}),
        # 6. tools/list
        json.dumps({"jsonrpc": "2.0", "id": 4, "method": "tools/list"}),
        # 7. resources/list
        json.dumps({"jsonrpc": "2.0", "id": 5, "method": "resources/list"}),
        # 8. Ingest via tools/call
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "palace_ingest_document",
                    "arguments": {
                        "doc_id": "doc_mcp",
                        "title": "MCP Doc",
                        "text": "RcsB activation requires mechanical confinement under flow.",
                    },
                },
            }
        ),
        # 9. Hallucinated pointer -> isError: True (no crash)
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "palace_propose_claim",
                    "arguments": {
                        "cause": "Confinement",
                        "relation": "activates",
                        "effect": "RcsB",
                        "evidence_ptrs": ["doc_mcp::c9999"],
                    },
                },
            }
        ),
        # 10. Valid claim -> isError not set
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {
                    "name": "palace_propose_claim",
                    "arguments": {
                        "cause": "Mechanical confinement",
                        "relation": "activates",
                        "effect": "RcsB",
                        "evidence_ptrs": ["doc_mcp::c0000"],
                        "boundary_conditions": ["under flow"],
                    },
                },
            }
        ),
        # 11. Query + resources/read
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": {
                    "name": "palace_query",
                    "arguments": {"query": "RcsB mechanical confinement", "budget_profile": "compact_3b"},
                },
            }
        ),
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "resources/read",
                "params": {"uri": "palace://stats"},
            }
        ),
        # 12. Unknown resource -> JSON-RPC error -32002
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 11,
                "method": "resources/read",
                "params": {"uri": "palace://missing"},
            }
        ),
    ]

    responses = _run_stdio_frames(server, frames)
    # 13 input lines minus 1 notification = 12 JSON-RPC responses
    assert len(responses) == 12

    by_id = {r["id"]: r for r in responses if r.get("id") is not None}
    assert by_id[1]["result"]["protocolVersion"] == "2025-03-26"
    assert by_id[1]["result"]["serverInfo"]["name"] == "mental-palace"
    assert by_id[2]["result"] == {}

    parse_errs = [r for r in responses if r.get("error", {}).get("code") == -32700]
    assert len(parse_errs) == 1
    assert by_id[3]["error"]["code"] == -32601

    tool_names = {t["name"] for t in by_id[4]["result"]["tools"]}
    assert tool_names == {
        "palace_remember",
        "palace_recall",
        "palace_ingest_document",
        "palace_propose_claim",
        "palace_revise_belief",
        "palace_query",
        "palace_dereference_chunks",
        "palace_sleep_consolidate",
        "palace_curiosity_frontier",
    }
    res_uris = {r["uri"] for r in by_id[5]["result"]["resources"]}
    assert res_uris == {
        "palace://stats",
        "palace://revision-log",
        "palace://curiosity-frontier",
    }

    assert by_id[6]["result"].get("isError") is not True
    assert by_id[7]["result"]["isError"] is True
    err_payload = json.loads(by_id[7]["result"]["content"][0]["text"])
    assert err_payload["error_type"] == "EpistemicControllerError"

    assert by_id[8]["result"].get("isError") is not True
    q_payload = json.loads(by_id[9]["result"]["content"][0]["text"])
    assert q_payload["budget_profile"] == "compact_3b"
    assert len(q_payload["active_claims"]) == 1

    stats_payload = json.loads(by_id[10]["result"]["contents"][0]["text"])
    assert stats_payload["claims_total"] == 1
    assert by_id[11]["error"]["code"] == -32002

    # Unsupported protocolVersion falls back to DEFAULT_PROTOCOL_VERSION
    fallback_init = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 99,
            "method": "initialize",
            "params": {"protocolVersion": "1999-01-01"},
        }
    )
    assert fallback_init is not None
    assert fallback_init["result"]["protocolVersion"] == DEFAULT_PROTOCOL_VERSION


def test_mcp_subprocess_smoke(tmp_path: Path) -> None:
    palace_dir = tmp_path / "subproc_palace"
    env = dict(os.environ)
    env["PYTHONPATH"] = SRC_DIR + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "palace_ingest_document",
                "arguments": {
                    "doc_id": "sub_doc",
                    "title": "Subprocess Smoke",
                    "text": "Osmolyte accumulation drives turgor under confinement.",
                },
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "palace_propose_claim",
                "arguments": {
                    "cause": "Osmolyte accumulation",
                    "relation": "drives",
                    "effect": "Turgor",
                    "evidence_ptrs": ["sub_doc::c0000"],
                    "boundary_conditions": ["confinement"],
                },
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "palace_query",
                "arguments": {"query": "Osmolyte accumulation turgor"},
            },
        },
        {"jsonrpc": "2.0", "id": 6, "method": "resources/list"},
        {"jsonrpc": "2.0", "id": 7, "method": "resources/read", "params": {"uri": "palace://curiosity-frontier"}},
        {"jsonrpc": "2.0", "id": 8, "method": "unknown/op"},
    ]
    stdin_data = "\n".join(json.dumps(r) for r in requests) + "\n{bad_json\n"

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "palace.mcp_server",
            "--palace-dir",
            str(palace_dir),
            "--default-profile",
            "balanced_7b",
        ],
        input=stdin_data,
        text=True,
        capture_output=True,
        env=env,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    # Every stdout line must be pure JSON-RPC (diagnostics must stay on stderr)
    out_lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(out_lines) == 9  # 8 requests with id + 1 parse error; notification suppressed
    parsed = [json.loads(ln) for ln in out_lines]
    by_id = {p["id"]: p for p in parsed if p.get("id") is not None}

    assert by_id[1]["result"]["protocolVersion"] == "2024-11-05"
    assert len(by_id[2]["result"]["tools"]) == 9
    assert json.loads(by_id[3]["result"]["content"][0]["text"])["chunk_count"] == 1
    assert json.loads(by_id[4]["result"]["content"][0]["text"])["claim"]["status"] == "active"
    q_data = json.loads(by_id[5]["result"]["content"][0]["text"])
    assert q_data["budget_profile"] == "balanced_7b"
    assert len(q_data["active_claims"]) == 1
    assert len(by_id[6]["result"]["resources"]) == 3
    assert isinstance(json.loads(by_id[7]["result"]["contents"][0]["text"]), list)
    assert by_id[8]["error"]["code"] == -32601
    assert any(p.get("error", {}).get("code") == -32700 for p in parsed)
    assert "[mental-palace-mcp]" in proc.stderr


def test_palace_remember_recall_supersession_and_sqlite_fts5_scale(tmp_path: Path) -> None:
    palace_dir = tmp_path / "sqlite_palace"
    service = PalaceMCPService(palace_dir=str(palace_dir), default_profile="full_cloud", storage="sqlite")

    # 1. Remember v1 rule with inline claim (zero manual chunk_id juggling)
    r1 = service.remember(
        doc_id="auth_v1",
        title="Auth Spec v1",
        text="Production access tokens use HS256 with a 3600 s TTL in X-Legacy-Token.",
        published_year=2023,
        boundary_conditions=["production"],
        claims=[
            {
                "cause": "Production Auth",
                "relation": "enforces",
                "effect": "Token TTL",
                "quantitative_note": "3600 s",
                "mechanism": "HS256 symmetric tokens expire after 3600 s.",
            }
        ],
    )
    assert r1["doc_id"] == "auth_v1"
    assert len(r1["claims_committed"]) == 1
    assert (palace_dir / "palace.sqlite").is_file()

    # 2. Remember v2 rule explicitly superseding auth_v1 in one atomic call
    r2 = service.remember(
        doc_id="auth_v2",
        title="Auth Spec v2",
        text="Production access tokens now require EdDSA with DPoP and a strict 300 s TTL.",
        published_year=2026,
        boundary_conditions=["production"],
        supersedes_doc_ids=["auth_v1"],
        claims=[
            {
                "cause": "Production Auth",
                "relation": "enforces",
                "effect": "Token TTL",
                "quantitative_note": "300 s",
                "mechanism": "EdDSA + DPoP tokens expire after 300 s.",
            }
        ],
    )
    assert r2["docs_superseded"] == ["auth_v1"]
    assert r2["claims_superseded"] >= 1

    # 3. Recall via high-level palace_recall must suppress superseded auth_v1 chunks
    rec = service.recall("What is the current production access token TTL and signing algorithm?")
    assert "300 s" in rec["briefing"] or "EdDSA" in rec["briefing"]
    assert all(p["doc_id"] != "auth_v1" for p in rec["cold_ptrs"])
    assert len(rec["historical_claims"]) >= 1

    # 4. Auto-generated doc_id & title when omitted
    r3 = service.remember(text="Sandbox CI pipelines may omit DPoP headers for local smoke tests.")
    assert r3["doc_id"].startswith("mem_")
    assert r3["chunk_count"] == 1

    # 5. Scale check: 1,500 chunks in SQLite + FTS5 roundtrip + fast search
    scale_dir = tmp_path / "scale_sqlite"
    store = ColdStore()
    for i in range(150):
        body = "\n\n".join(
            f"Service_{i % 15} module_{j} configures timeout {100 + i} ms and burst {50 + j}. " * 14
            for j in range(10)
        )
        store.ingest_text(f"sdoc_{i:04d}", f"Service {i} Spec", body, published_year=2025, chunk_words=100, overlap_words=10)
    assert len(store.chunks) >= 1500
    p_scale = MentalPalace(store)
    p_scale.save(str(scale_dir), storage="sqlite")
    reloaded = MentalPalace.load(str(scale_dir))
    assert len(reloaded.cold_store.chunks) == len(store.chunks)
    hits = reloaded.cold_store.search_bm25("Service_7 module_4 timeout burst", top_k=5)
    assert hits and hits[0][0].doc_id.startswith("sdoc_")

