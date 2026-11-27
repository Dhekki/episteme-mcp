# Mental Palace MCP Server Setup Guide

`src/palace/mcp_server.py` exposes the Mental Palace cognitive runtime (`mental-palace`, v`0.4.0`) as a **pure Python stdlib JSON-RPC 2.0 server over `stdio`** (`2024-11-05` and `2025-03-26` protocol versions).

- **Zero external dependencies / zero infra:** runs 100% on CPU with no `mcp` SDK, no `pydantic`, no Docker, and no Neo4j.
- **SQLite + FTS5 persistence by default (`palace.sqlite`):** WAL-mode incremental transactional writes (`~11.9 ms` per doc update at 7,500 chunks vs `101 ms` JSON rewrite) and native C FTS5 BM25 (`~14 ms` at 7,500 chunks; `9.2×` faster reload than JSON), with full backwards compatibility for legacy JSON directories.
- **Automatic asymmetric reload:** tracks SQLite `write_seq` (or JSON `mtime/size`) so an external cheap/local indexer can update disk state while a cloud IDE agent reads live updates.
- **Clean transport:** JSON-RPC messages use `stdin`/`stdout`; all diagnostics are routed to `stderr` (`[mental-palace-mcp] ...`).

---

## 1. Local Launch & Smoke Test

Run directly from the repository root (or install the package in editable mode):

```bash
PYTHONPATH=/home/dhekki/Documents/Projects/AGI/src \
  python3 -m palace.mcp_server \
  --palace-dir ./palace_data \
  --default-profile full_cloud \
  --storage sqlite
```

Verify the `stdio` handshake and tool listing locally without starting an IDE client:

```bash
printf '%s\n%s\n' \
  '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}}' \
  '{"jsonrpc":"2.0","id":2,"method":"tools/list"}' \
| PYTHONPATH=/home/dhekki/Documents/Projects/AGI/src \
  python3 -m palace.mcp_server --palace-dir /tmp/palace_smoke_test
```

### CLI Flags & Environment Variables

| CLI Flag | Env Var | Default | Description |
| :--- | :--- | :--- | :--- |
| `--palace-dir` | `PALACE_DIR` | `./palace_data` | Directory storing `palace.sqlite` (or legacy JSON files). |
| `--default-profile` | — | `balanced_7b` | Default budget profile for `palace_recall` / `palace_query` (`compact_3b`, `balanced_7b`, `full_cloud`). |
| `--storage` | `PALACE_STORAGE` | `sqlite` | Persistence backend: `sqlite` (WAL + FTS5, recommended), `json`, or `auto`. |
| `--embed-model` | `PALACE_EMBED_MODEL` | `None` | Optional opt-in embedding model for Hybrid `FTS5 + Dense RRF` retrieval (keeps zero-infra default when unset). |
| `--embed-base-url` | `PALACE_EMBED_BASE_URL` | `http://localhost:11434/v1` | OpenAI-compatible or Ollama base URL for opt-in embeddings. |
| `--sleep-llm-base-url` | `PALACE_SLEEP_LLM_BASE_URL` | `None` | Optional OpenAI-compatible/Ollama/Vertex base URL for LLM sleep adjudication. |
| `--sleep-llm-model` | `PALACE_SLEEP_LLM_MODEL` | `None` | Optional model name for sleep conflict & cross-version supersession adjudication. |
| — | `PALACE_SLEEP_LLM_API_KEY` | `"EMPTY"` | Optional API key (`"gcloud"` for Vertex AI) for the sleep adjudicator endpoint. |
| — | `PALACE_EMBED_API_KEY` | `"EMPTY"` | Optional API key for the opt-in embedding endpoint. |

---

## 2. Client Configurations

Replace `/home/dhekki/Documents/Projects/AGI` and `./palace_data` if your checkout or knowledge base directory lives elsewhere. Add `PALACE_SLEEP_LLM_*` under `env` only if you want `use_llm_adjudicator=true` during sleep consolidation.

### Antigravity (`mcp_config.json`)

```json
{
  "mcpServers": {
    "mental-palace": {
      "command": "python3",
      "args": [
        "-m",
        "palace.mcp_server",
        "--palace-dir",
        "/home/dhekki/Documents/Projects/AGI/palace_data",
        "--default-profile",
        "full_cloud"
      ],
      "env": {
        "PYTHONPATH": "/home/dhekki/Documents/Projects/AGI/src"
      }
    }
  }
}
```

### Claude Desktop (`claude_desktop_config.json`)

```json
{
  "mcpServers": {
    "mental-palace": {
      "command": "python3",
      "args": [
        "-m",
        "palace.mcp_server",
        "--palace-dir",
        "/home/dhekki/Documents/Projects/AGI/palace_data",
        "--default-profile",
        "full_cloud"
      ],
      "env": {
        "PYTHONPATH": "/home/dhekki/Documents/Projects/AGI/src"
      }
    }
  }
}
```

### Cursor (`.cursor/mcp.json`)

```json
{
  "mcpServers": {
    "mental-palace": {
      "command": "python3",
      "args": [
        "-m",
        "palace.mcp_server",
        "--palace-dir",
        "/home/dhekki/Documents/Projects/AGI/palace_data",
        "--default-profile",
        "balanced_7b"
      ],
      "env": {
        "PYTHONPATH": "/home/dhekki/Documents/Projects/AGI/src"
      }
    }
  }
}
```

> **Profile tip:** Use `full_cloud` (`k=6`, `20,000` chars, `verbatim`) for frontier cloud models (Claude, Gemini, GPT), `balanced_7b` (`k=5`, `12,500` chars, `tiered`) for mid-size local models, or `compact_3b` (`k=3`, `8,192` chars, `focused`) for small 3B local models.

---

## 3. Exposed Tools (9) & Resources (3)

### Primary High-Level Tools (Recommended Default Workflow)

| Tool Name | Required Parameters | Optional Parameters | Purpose |
| :--- | :--- | :--- | :--- |
| `palace_remember` | `text` | `title`, `doc_id`, `source`, `published_year`, `claims`, `supersedes_doc_ids`, `boundary_conditions`, `auto_consolidate` (`true`), `use_llm_adjudicator` (`false`) | One-shot write: ingests text, optionally commits inline claims, explicitly supersedes older `doc_ids` (gating all obsolete chunks), and runs EvoSCM consolidation. |
| `palace_recall` | `query` | `budget_profile`, `max_chars`, `include_historical` (`true`), `include_cold_excerpts` (`true`) | One-shot read: returns an epistemic-weighted briefing, active/historical claims, guardrails, and verbatim `ColdStore` excerpts. |

### Low-Level Primitives (Power-User / Custom Pipelines)

| Tool Name | Required Parameters | Optional Parameters | Purpose |
| :--- | :--- | :--- | :--- |
| `palace_ingest_document` | `doc_id`, `title`, `text` | `source`, `published_year`, `chunk_words` (`250`), `overlap_words` (`40`) | Store verbatim text in `ColdStore` and return `chunk_ids` + 180-char previews. |
| `palace_propose_claim` | `cause`, `relation`, `effect`, `evidence_ptrs` | `polarity` (`-1\|0\|1`), `mechanism`, `boundary_conditions`, `quantitative_note`, `status` (`active\|hypothesis`), `confidence` (`0.8`), `domain` (`general`) | Add a causal claim through the deterministic SCL gate (validates `ColdStore` `chunk_id` pointers). |
| `palace_revise_belief` | `action` (`supersede\|falsify`), `target_claim_id`, `reason` | `new_claim_id` (required for `supersede`), `evidence_ptrs` (required for `falsify`) | Perform evidence-gated belief revision without erasing audit history. |
| `palace_query` | `query` | `budget_profile`, `max_chars`, `lazy_read_chunks`, `include_historical` (`true`), `include_cold_excerpts` (`true`) | Lower-level epistemic query returning full claim & cold pointer metadata. |
| `palace_dereference_chunks` | `chunk_ids` | — | $O(1)$ lazy verbatim lookup of `ColdStore` chunks by `chunk_id`. |
| `palace_sleep_consolidate` | — | `use_llm_adjudicator` (`false`) | Run offline Sleep-Time Compute (Entity Resolution, EvoSCM opposite- & same-polarity supersession, MDL folding, curiosity frontier update). |
| `palace_curiosity_frontier` | — | `top_k` (`5`) | Return top epistemic uncertainty gaps and palace statistics. |

### Read-Only Resources

| URI | Name | Description |
| :--- | :--- | :--- |
| `palace://stats` | `palace-stats` | JSON summary counts for documents, cold chunks, concepts, claims, and revision events. |
| `palace://revision-log` | `palace-revision-log` | Last 100 immutable `BeliefRevisionEvent` audit log entries. |
| `palace://curiosity-frontier` | `palace-curiosity-frontier` | Top 10 epistemic uncertainty targets in the Mental Palace. |

---

## 4. Recommended Workflow (2-Tool Everyday Usage)

1. **Remember:** Call `palace_remember(text=..., doc_id="auth_v2", published_year=2026, supersedes_doc_ids=["auth_v1"])` — automatically chunks into `ColdStore`, gates every obsolete chunk of `auth_v1` to `<= 0.02` PPR weight, and consolidates quantitative replacements.
2. **Recall:** Before answering questions about changing specs, ADRs, or rules, call `palace_recall(query=...)` to get active facts, boundary conditions, and outdated-belief guardrails in one call.
3. **Deep audit (optional):** Call `palace_dereference_chunks` for raw paragraphs or `palace_sleep_consolidate(use_llm_adjudicator=true)` when running an asymmetric local/cloud sleep worker over uncurated versioned documents.
