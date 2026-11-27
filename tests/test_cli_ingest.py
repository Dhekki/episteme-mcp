"""Tests for the unified episteme-mcp CLI (ingest, query, stats, serve routing)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from palace import MentalPalace
from palace import cli as palace_cli
from palace import mcp_server


def _seed_docs_tree(docs_dir: Path) -> None:
    (docs_dir / "adr").mkdir(parents=True, exist_ok=True)
    (docs_dir / ".git").mkdir(parents=True, exist_ok=True)
    (docs_dir / "node_modules" / "pkg").mkdir(parents=True, exist_ok=True)

    (docs_dir / "adr" / "001-cache.md").write_text(
        "# Cache Policy\n\n"
        "Edge cache TTL is 3600 s across all production POPs.\n",
        encoding="utf-8",
    )
    (docs_dir / "notes.txt").write_text(
        "Session tokens expire after 15 min when refresh rotation is enabled.\n",
        encoding="utf-8",
    )
    # Ignored files: hidden dir, noise dir, non-matching extension
    (docs_dir / ".git" / "config").write_text("[core]\n\trepositoryformatversion = 0\n", encoding="utf-8")
    (docs_dir / "node_modules" / "pkg" / "README.md").write_text("# Ignore me\n", encoding="utf-8")
    (docs_dir / "script.py").write_text("print('ignore')\n", encoding="utf-8")


def test_ingest_idempotent_and_supersession_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    docs_dir = tmp_path / "docs"
    palace_dir = tmp_path / "palace"
    _seed_docs_tree(docs_dir)

    # 1. Initial ingest
    rc = palace_cli.main(
        ["ingest", str(docs_dir), "--palace-dir", str(palace_dir), "--json"]
    )
    assert rc == 0
    first = json.loads(capsys.readouterr().out)
    assert first["ingested"] == 2
    assert first["skipped_unchanged"] == 0
    assert first["updated_and_superseded"] == 0
    assert first["scanned_files"] == 2
    assert first["stats"]["documents"] == 2

    palace = MentalPalace.load(str(palace_dir))
    assert "file::adr/001-cache.md" in palace.cold_store.documents
    assert "file::notes.txt" in palace.cold_store.documents
    cache_doc_v1 = palace.cold_store.documents["file::adr/001-cache.md"]
    assert cache_doc_v1.title == "Cache Policy"
    assert cache_doc_v1.source == "file://adr/001-cache.md"
    notes_doc = palace.cold_store.documents["file::notes.txt"]
    assert notes_doc.title.startswith("Session tokens expire")

    # 2. Idempotent second ingest
    rc = palace_cli.main(
        ["ingest", str(docs_dir), "--palace-dir", str(palace_dir), "--json"]
    )
    assert rc == 0
    second = json.loads(capsys.readouterr().out)
    assert second["ingested"] == 0
    assert second["skipped_unchanged"] == 2
    assert second["updated_and_superseded"] == 0

    # 3. Edit adr/001-cache.md (TTL 3600 s -> TTL 300 s) and re-ingest
    (docs_dir / "adr" / "001-cache.md").write_text(
        "# Cache Policy\n\n"
        "Edge cache TTL is 300 s across all production POPs following the v2 rollout.\n",
        encoding="utf-8",
    )
    rc = palace_cli.main(
        ["ingest", str(docs_dir), "--palace-dir", str(palace_dir), "--json"]
    )
    assert rc == 0
    third = json.loads(capsys.readouterr().out)
    assert third["ingested"] == 0
    assert third["skipped_unchanged"] == 1
    assert third["updated_and_superseded"] == 1

    palace_after = MentalPalace.load(str(palace_dir))
    assert "file::adr/001-cache.md@v2" in palace_after.cold_store.documents
    v1_doc = palace_after.cold_store.documents["file::adr/001-cache.md"]
    v2_doc = palace_after.cold_store.documents["file::adr/001-cache.md@v2"]
    assert (v2_doc.published_year or 0) > (v1_doc.published_year or 0)

    weights = palace_after._passage_epistemic_weights()
    assert v1_doc.chunk_ids
    for old_cid in v1_doc.chunk_ids:
        assert weights.get(old_cid, 1.0) <= 0.02

    # 4. Query returns 300 s with zero old-version chunk leakage
    rc = palace_cli.main(
        [
            "query",
            "What is the edge cache TTL?",
            "--palace-dir",
            str(palace_dir),
            "--profile",
            "full_cloud",
            "--json",
        ]
    )
    assert rc == 0
    q_out = json.loads(capsys.readouterr().out)
    assert "300 s" in q_out["briefing"]
    assert "3600 s" not in q_out["briefing"]
    retrieved_doc_ids = {ptr["doc_id"] for ptr in q_out["cold_ptrs"]}
    assert "file::adr/001-cache.md" not in retrieved_doc_ids
    assert "file::adr/001-cache.md@v2" in retrieved_doc_ids

    # 5. Edit again -> @v3 supersedes @v2
    (docs_dir / "adr" / "001-cache.md").write_text(
        "# Cache Policy\n\n"
        "Edge cache TTL is 60 s across all production POPs.\n",
        encoding="utf-8",
    )
    rc = palace_cli.main(
        ["ingest", str(docs_dir), "--palace-dir", str(palace_dir), "--json"]
    )
    assert rc == 0
    fourth = json.loads(capsys.readouterr().out)
    assert fourth["updated_and_superseded"] == 1
    palace_v3 = MentalPalace.load(str(palace_dir))
    assert "file::adr/001-cache.md@v3" in palace_v3.cold_store.documents
    weights_v3 = palace_v3._passage_epistemic_weights()
    for cid in palace_v3.cold_store.documents["file::adr/001-cache.md@v2"].chunk_ids:
        assert weights_v3.get(cid, 1.0) <= 0.02


def test_ingest_dry_run_and_stats_and_query_text(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    docs_dir = tmp_path / "docs"
    palace_dir = tmp_path / "palace"
    _seed_docs_tree(docs_dir)

    # Stats on uninitialized directory reports empty JSON
    rc = palace_cli.main(["stats", "--palace-dir", str(palace_dir)])
    assert rc == 0
    empty_stats = json.loads(capsys.readouterr().out)
    assert empty_stats["documents"] == 0
    assert empty_stats["cold_chunks"] == 0

    # Dry-run on fresh directory does not write anything to disk
    rc = palace_cli.main(
        ["ingest", str(docs_dir), "--palace-dir", str(palace_dir), "--dry-run", "--json"]
    )
    assert rc == 0
    dry = json.loads(capsys.readouterr().out)
    assert dry["dry_run"] is True
    assert dry["ingested"] == 2
    assert dry["updated_and_superseded"] == 0
    assert not palace_dir.exists()

    # Real ingest + stats + non-json query
    assert palace_cli.main(["ingest", str(docs_dir), "--palace-dir", str(palace_dir)]) == 0
    ingest_text_out = capsys.readouterr().out
    assert "ingested=2" in ingest_text_out

    assert palace_cli.main(["stats", "--palace-dir", str(palace_dir)]) == 0
    stats_out = json.loads(capsys.readouterr().out)
    assert stats_out["documents"] == 2
    assert stats_out["cold_chunks"] >= 2

    # Dry-run after an edit must not persist @v2
    (docs_dir / "notes.txt").write_text("Session tokens expire after 5 min.\n", encoding="utf-8")
    assert (
        palace_cli.main(
            ["ingest", str(docs_dir), "--palace-dir", str(palace_dir), "--dry-run", "--json"]
        )
        == 0
    )
    dry_edit = json.loads(capsys.readouterr().out)
    assert dry_edit["updated_and_superseded"] == 1
    assert "file::notes.txt@v2" not in MentalPalace.load(str(palace_dir)).cold_store.documents

    # Text query output
    assert (
        palace_cli.main(
            ["query", "Session", "tokens", "--palace-dir", str(palace_dir), "--max-chars", "4000"]
        )
        == 0
    )
    q_text = capsys.readouterr().out
    assert "15 min" in q_text


def test_single_file_ingest_and_llm_extraction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    single_file = tmp_path / "runbook.md"
    single_file.write_text("# Failover Runbook\nPrimary failover completes in 12 s.\n", encoding="utf-8")
    palace_dir = tmp_path / "palace"

    calls: List[str] = []

    class FakeLLM:
        def __init__(self, base_url: str, model_name: str, api_key: str = "EMPTY") -> None:
            self.base_url = base_url
            self.model_name = model_name
            self.api_key = api_key

        def generate(
            self,
            system_prompt: str,
            user_prompt: str,
            max_new_tokens: int = 512,
            temperature: float = 0.0,
        ) -> str:
            calls.append(user_prompt)
            return json.dumps(
                {
                    "claims": [
                        {
                            "cause": "Primary failover",
                            "relation": "completes_in",
                            "effect": "Region recovery",
                            "polarity": 1,
                            "mechanism": "Automated DNS health-check failover.",
                            "boundary_conditions": ["production"],
                            "quantitative_note": "12 s",
                            "confidence": 0.95,
                        }
                    ]
                }
            )

    monkeypatch.setattr(palace_cli, "OpenAICompatibleClient", FakeLLM)

    rc = palace_cli.main(
        [
            "ingest",
            str(single_file),
            "--palace-dir",
            str(palace_dir),
            "--extract-llm-url",
            "http://localhost:11434/v1",
            "--extract-llm-model",
            "qwen2.5:3b",
            "--json",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ingested"] == 1
    assert out["claims_extracted"] == 1
    assert len(calls) >= 1

    palace = MentalPalace.load(str(palace_dir))
    assert "file::runbook.md" in palace.cold_store.documents
    assert palace.cold_store.documents["file::runbook.md"].source == "file://runbook.md"
    assert len(palace.claims) == 1


def test_cli_help_and_mcp_stdio_routing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Top-level --help lists all subcommands
    with pytest.raises(SystemExit) as exc_info:
        palace_cli.main(["--help"])
    assert exc_info.value.code == 0
    top_help = capsys.readouterr().out
    for sub in ("serve", "ingest", "query", "stats"):
        assert sub in top_help

    # `serve --help` delegates to mcp_server.main(["--help"])
    with pytest.raises(SystemExit) as exc_serve:
        palace_cli.main(["serve", "--help"])
    assert exc_serve.value.code == 0
    serve_help = capsys.readouterr().out
    assert "--default-profile" in serve_help
    assert "--palace-dir" in serve_help

    # Empty argv or MCP flags route directly to mcp_server.main
    seen: List[List[str]] = []

    def fake_mcp_main(argv: Any = None) -> int:
        seen.append(list(argv or []))
        return 0

    monkeypatch.setattr(mcp_server, "main", fake_mcp_main)

    assert palace_cli.main([]) == 0
    assert palace_cli.main(["--palace-dir", "./p", "--default-profile", "full_cloud"]) == 0
    assert palace_cli.main(["serve", "--palace-dir", "./p2"]) == 0
    assert seen == [
        [],
        ["--palace-dir", "./p", "--default-profile", "full_cloud"],
        ["--palace-dir", "./p2"],
    ]
