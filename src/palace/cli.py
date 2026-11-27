"""Unified CLI for episteme-mcp: ingest, query, stats, and MCP stdio server routing."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

from . import mcp_server
from .cold_store import ColdStore
from .llm_client import (
    EXTRACTION_SYSTEM_PROMPT,
    OpenAICompatibleClient,
    parse_extracted_claims_json,
)
from .mental_palace import EpistemicControllerError, MentalPalace
from .schema import ClaimStatus, ColdDocument
from .sqlite_store import SQLITE_FILENAME

SUBCOMMANDS = ("serve", "ingest", "query", "stats")
DEFAULT_EXTENSIONS = ".md,.txt,.rst"
SKIP_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        "dist",
        "build",
    }
)
_VERSION_SUFFIX_RE = re.compile(r"@v(\d+)$")
_H1_RE = re.compile(r"^\s*#\s+(.+?)(?:\s+#+)?\s*$")


def _palace_exists(palace_dir: str) -> bool:
    sqlite_path = os.path.join(palace_dir, SQLITE_FILENAME)
    if os.path.isfile(sqlite_path):
        return True
    palace_json = os.path.join(palace_dir, "mental_palace.json")
    cold_json = os.path.join(palace_dir, "cold_store.json")
    return os.path.isfile(palace_json) and os.path.isfile(cold_json)


def _load_or_init_palace(palace_dir: str) -> Tuple[MentalPalace, bool]:
    if _palace_exists(palace_dir):
        return MentalPalace.load(palace_dir), True
    return MentalPalace(ColdStore()), False


def _parse_extensions(raw: str) -> Tuple[str, ...]:
    exts: List[str] = []
    for part in raw.split(","):
        cleaned = part.strip().lower()
        if not cleaned:
            continue
        if not cleaned.startswith("."):
            cleaned = f".{cleaned}"
        if cleaned not in exts:
            exts.append(cleaned)
    return tuple(exts)


def _collect_files(target: Path, extensions: Tuple[str, ...]) -> List[Tuple[Path, str]]:
    if target.is_file():
        return [(target, target.name)]

    collected: List[Tuple[Path, str]] = []
    for dirpath, dirnames, filenames in os.walk(target):
        dirnames[:] = sorted(
            d for d in dirnames if not d.startswith(".") and d not in SKIP_DIRS
        )
        for fname in sorted(filenames):
            if fname.startswith("."):
                continue
            fpath = Path(dirpath) / fname
            if extensions and fpath.suffix.lower() not in extensions:
                continue
            rel_posix = fpath.relative_to(target).as_posix()
            collected.append((fpath, rel_posix))

    collected.sort(key=lambda item: item[1])
    return collected


def _derive_title(text: str, fallback_name: str) -> str:
    for line in text.splitlines():
        m = _H1_RE.match(line)
        if m:
            heading = m.group(1).strip()
            if heading:
                return heading[:120]
    for line in text.splitlines():
        stripped = re.sub(r"^[#*\-\s]+", "", line).strip()
        if stripped:
            return stripped[:120]
    return fallback_name


def _doc_version(doc_id: str) -> int:
    m = _VERSION_SUFFIX_RE.search(doc_id)
    return int(m.group(1)) if m else 1


def _extract_claims_for_doc(
    palace: MentalPalace,
    doc: ColdDocument,
    llm: OpenAICompatibleClient,
) -> int:
    committed = 0
    for cid in doc.chunk_ids:
        ch = palace.cold_store.get_chunk(cid)
        if ch is None:
            continue
        prompt = (
            f"doc_id: {ch.doc_id}\n"
            f"chunk_id: {ch.chunk_id}\n"
            f"section: {ch.section}\n\n"
            f"EXCERPT:\n{ch.text}"
        )
        raw = llm.generate(
            EXTRACTION_SYSTEM_PROMPT,
            prompt,
            max_new_tokens=512,
            temperature=0.0,
        )
        for item in parse_extracted_claims_json(raw):
            cause = str(item.get("cause", "")).strip()
            effect = str(item.get("effect", "")).strip()
            if not cause or not effect:
                continue
            try:
                pol = int(item.get("polarity", 1))
                if pol not in (-1, 0, 1):
                    pol = 1
                conf = min(1.0, max(0.05, float(item.get("confidence", 0.8))))
                conds = [str(c) for c in (item.get("boundary_conditions") or []) if str(c).strip()]
                palace.propose_claim(
                    cause_name=cause,
                    relation=str(item.get("relation", "causes") or "causes"),
                    effect_name=effect,
                    evidence_ptrs=[ch.chunk_id],
                    polarity=pol,
                    mechanism=str(item.get("mechanism", "")),
                    boundary_conditions=conds,
                    quantitative_note=str(item.get("quantitative_note", "")),
                    confidence=conf,
                )
                committed += 1
            except (EpistemicControllerError, ValueError, TypeError):
                continue
    return committed


def _supersede_old_file_version(
    palace: MentalPalace,
    latest_old: ColdDocument,
    new_doc: ColdDocument,
    rel_path: str,
    title: str,
    source_uri: str,
) -> int:
    if not new_doc.chunk_ids:
        return 0

    anchor_claim, _ = palace.propose_claim(
        cause_name=title,
        relation="establishes",
        effect_name=f"document:{rel_path}",
        evidence_ptrs=list(new_doc.chunk_ids[:2]),
        polarity=1,
        mechanism=f"Current specification recorded in {new_doc.doc_id} ({source_uri}).",
        boundary_conditions=[f"source:{rel_path}"],
        confidence=0.9,
    )

    superseded_count = 0
    for clm in list(palace.claims.values()):
        if clm.status not in (
            ClaimStatus.ACTIVE,
            ClaimStatus.HYPOTHESIS,
            ClaimStatus.CONTESTED,
        ):
            continue
        d_ids, _ = palace._claim_doc_info(clm)
        if d_ids == {latest_old.doc_id}:
            palace.supersede_claim(
                clm.claim_id,
                anchor_claim.claim_id,
                reason=f"File updated ({latest_old.doc_id} -> {new_doc.doc_id}).",
            )
            superseded_count += 1

    cited_ptrs = {ptr for c in palace.claims.values() for ptr in c.evidence_ptrs}
    uncited = [cid for cid in latest_old.chunk_ids if cid not in cited_ptrs]
    if uncited:
        archival, _ = palace.propose_claim(
            cause_name=latest_old.title,
            relation="specified",
            effect_name=f"superseded_document:{rel_path}",
            evidence_ptrs=uncited,
            polarity=1,
            mechanism=f"Archival lineage for superseded file version {latest_old.doc_id}.",
            boundary_conditions=[f"superseded_doc:{latest_old.doc_id}"],
            confidence=0.5,
        )
        palace.supersede_claim(
            archival.claim_id,
            anchor_claim.claim_id,
            reason=f"File updated ({latest_old.doc_id} -> {new_doc.doc_id}); gated uncited chunks.",
        )

    return superseded_count


def _cmd_ingest(args: argparse.Namespace) -> int:
    target = Path(args.path)
    if not target.exists():
        print(f"Error: path does not exist: {args.path}", file=sys.stderr)
        return 1

    palace_dir = os.path.abspath(args.palace_dir)
    extensions = _parse_extensions(args.extensions)
    files = _collect_files(target, extensions)
    palace, _ = _load_or_init_palace(palace_dir)

    ext_llm: Optional[OpenAICompatibleClient] = None
    if args.extract_llm_url and args.extract_llm_model and not args.dry_run:
        ext_llm = OpenAICompatibleClient(
            base_url=args.extract_llm_url,
            model_name=args.extract_llm_model,
            api_key=args.extract_llm_api_key or "EMPTY",
        )

    ingested = 0
    updated_and_superseded = 0
    skipped_unchanged = 0
    claims_extracted = 0
    file_records: List[Dict[str, Any]] = []

    for fpath, rel_path in files:
        text = fpath.read_text(encoding="utf-8", errors="replace")
        source_uri = f"file://{rel_path}"
        file_sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
        file_year = (
            args.year
            if args.year is not None
            else datetime.fromtimestamp(fpath.stat().st_mtime).year
        )
        title = _derive_title(text, fpath.name)

        matching = [
            doc for doc in palace.cold_store.documents.values() if doc.source == source_uri
        ]
        if matching:
            latest_old = max(
                matching,
                key=lambda d: (_doc_version(d.doc_id), d.ingested_at),
            )
            if latest_old.sha256 == file_sha256:
                skipped_unchanged += 1
                file_records.append(
                    {
                        "source": source_uri,
                        "doc_id": latest_old.doc_id,
                        "action": "skipped_unchanged",
                    }
                )
                continue

            next_ver = _doc_version(latest_old.doc_id) + 1
            new_doc_id = f"file::{rel_path}@v{next_ver}"
            new_year = max((latest_old.published_year or 0) + 1, file_year)
            updated_and_superseded += 1
            file_records.append(
                {
                    "source": source_uri,
                    "doc_id": new_doc_id,
                    "supersedes": latest_old.doc_id,
                    "action": "updated_and_superseded" if not args.dry_run else "would_update",
                }
            )
            if args.dry_run:
                continue

            new_doc = palace.cold_store.ingest_text(
                doc_id=new_doc_id,
                title=title,
                text=text,
                source=source_uri,
                published_year=new_year,
                chunk_words=args.chunk_words,
                overlap_words=args.overlap_words,
            )
            _supersede_old_file_version(
                palace=palace,
                latest_old=latest_old,
                new_doc=new_doc,
                rel_path=rel_path,
                title=title,
                source_uri=source_uri,
            )
            if ext_llm is not None:
                claims_extracted += _extract_claims_for_doc(palace, new_doc, ext_llm)
        else:
            new_doc_id = f"file::{rel_path}"
            ingested += 1
            file_records.append(
                {
                    "source": source_uri,
                    "doc_id": new_doc_id,
                    "action": "ingested" if not args.dry_run else "would_ingest",
                }
            )
            if args.dry_run:
                continue

            new_doc = palace.cold_store.ingest_text(
                doc_id=new_doc_id,
                title=title,
                text=text,
                source=source_uri,
                published_year=file_year,
                chunk_words=args.chunk_words,
                overlap_words=args.overlap_words,
            )
            if ext_llm is not None:
                claims_extracted += _extract_claims_for_doc(palace, new_doc, ext_llm)

    consolidation_report: Optional[Dict[str, Any]] = None
    if not args.dry_run:
        if not args.no_sleep:
            consolidation_report = palace.sleep_consolidate(llm=ext_llm)
        palace.save(palace_dir, storage=args.storage)

    summary = {
        "palace_dir": palace_dir,
        "storage": args.storage,
        "dry_run": bool(args.dry_run),
        "scanned_files": len(files),
        "ingested": ingested,
        "updated_and_superseded": updated_and_superseded,
        "skipped_unchanged": skipped_unchanged,
        "claims_extracted": claims_extracted,
        "files": file_records,
        "consolidation": consolidation_report,
        "stats": palace.stats(),
    }

    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        prefix = "[DRY RUN] " if args.dry_run else ""
        print(
            f"{prefix}Ingest summary ({palace_dir}, storage={args.storage}): "
            f"scanned={len(files)}, ingested={ingested}, "
            f"updated_and_superseded={updated_and_superseded}, "
            f"skipped_unchanged={skipped_unchanged}"
        )
        if ext_llm is not None:
            print(f"Extracted claims via LLM: {claims_extracted}")
        st = summary["stats"]
        print(
            f"Palace stats: documents={st['documents']}, cold_chunks={st['cold_chunks']}, "
            f"concepts={st['concepts']}, claims_total={st['claims_total']}"
        )
    return 0


def _cmd_query(args: argparse.Namespace) -> int:
    question = " ".join(args.question).strip()
    if not question:
        print("Error: question must be non-empty.", file=sys.stderr)
        return 1

    palace_dir = os.path.abspath(args.palace_dir)
    if not _palace_exists(palace_dir):
        print(
            f"Error: no Mental Palace found in {palace_dir}. Run 'episteme-mcp ingest <path>' first.",
            file=sys.stderr,
        )
        return 1

    palace = MentalPalace.load(palace_dir)
    result, formatted = palace.retrieve_context(
        question,
        budget_profile=args.profile,
        max_chars=args.max_chars,
    )

    if args.json:
        payload = {
            "query": question,
            "budget_profile": args.profile,
            "briefing": formatted,
            "context_chars": len(formatted),
            "active_claims": [
                {
                    "claim_id": c.claim_id,
                    "cause": (
                        palace.concepts[c.cause_id].canonical_name
                        if c.cause_id in palace.concepts
                        else c.cause_id
                    ),
                    "relation": c.relation,
                    "effect": (
                        palace.concepts[c.effect_id].canonical_name
                        if c.effect_id in palace.concepts
                        else c.effect_id
                    ),
                    "polarity": c.polarity,
                    "status": c.status.value,
                    "boundary_conditions": list(c.boundary_conditions),
                    "quantitative_note": c.quantitative_note,
                    "evidence_ptrs": list(c.evidence_ptrs),
                    "confidence": c.confidence,
                }
                for c in result.active_claims
            ],
            "historical_claims": [
                {
                    "claim_id": c.claim_id,
                    "cause": (
                        palace.concepts[c.cause_id].canonical_name
                        if c.cause_id in palace.concepts
                        else c.cause_id
                    ),
                    "relation": c.relation,
                    "effect": (
                        palace.concepts[c.effect_id].canonical_name
                        if c.effect_id in palace.concepts
                        else c.effect_id
                    ),
                    "status": c.status.value,
                    "superseded_by": c.superseded_by,
                }
                for c in result.historical_claims
            ],
            "cold_ptrs": [
                {
                    "chunk_id": ch.chunk_id,
                    "doc_id": ch.doc_id,
                    "section": ch.section,
                    "char_len": len(ch.text),
                }
                for ch in result.lazy_cold_chunks
            ],
            "epistemic_alerts": list(result.epistemic_alerts),
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(formatted)
    return 0


def _cmd_stats(args: argparse.Namespace) -> int:
    palace_dir = os.path.abspath(args.palace_dir)
    palace, _ = _load_or_init_palace(palace_dir)
    print(json.dumps(palace.stats(), ensure_ascii=False, indent=2))
    return 0


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="episteme-mcp",
        description=(
            "Episteme Mental Palace CLI: ingest local docs/ADRs/vaults, "
            "query epistemic memory, inspect stats, or run the MCP stdio server."
        ),
    )
    subparsers = parser.add_subparsers(dest="subcommand", metavar="<subcommand>")

    subparsers.add_parser(
        "serve",
        help="Run the MCP JSON-RPC 2.0 stdio server (default when no subcommand is given).",
        add_help=False,
    )

    default_dir = os.environ.get("PALACE_DIR", "./palace_data")

    p_ingest = subparsers.add_parser(
        "ingest",
        help="Ingest a file or directory into the Mental Palace with incremental sha256 tracking.",
    )
    p_ingest.add_argument("path", help="File or directory to ingest.")
    p_ingest.add_argument(
        "--palace-dir",
        default=default_dir,
        help="Directory storing palace data (default: PALACE_DIR or ./palace_data).",
    )
    p_ingest.add_argument(
        "--storage",
        choices=list(mcp_server.VALID_STORAGE_MODES),
        default="sqlite",
        help="Persistence backend: sqlite (default), json, or auto.",
    )
    p_ingest.add_argument(
        "--extensions",
        default=DEFAULT_EXTENSIONS,
        help="Comma-separated file extensions to ingest (default: .md,.txt,.rst).",
    )
    p_ingest.add_argument(
        "--year",
        type=int,
        default=None,
        help="Optional publication year override (default: file mtime year).",
    )
    p_ingest.add_argument(
        "--chunk-words",
        type=int,
        default=250,
        help="Words per ColdStore chunk (default: 250).",
    )
    p_ingest.add_argument(
        "--overlap-words",
        type=int,
        default=40,
        help="Overlapping words between adjacent chunks (default: 40).",
    )
    p_ingest.add_argument(
        "--dry-run",
        action="store_true",
        help="Scan and report changes without writing to disk.",
    )
    p_ingest.add_argument(
        "--no-sleep",
        action="store_true",
        help="Skip sleep_consolidate() after ingestion.",
    )
    p_ingest.add_argument(
        "--extract-llm-url",
        default=None,
        help="Optional OpenAI-compatible base URL for LLM claim extraction and sleep adjudication.",
    )
    p_ingest.add_argument(
        "--extract-llm-model",
        default=None,
        help="Optional model name for LLM claim extraction and sleep adjudication.",
    )
    p_ingest.add_argument(
        "--extract-llm-api-key",
        default=os.environ.get("PALACE_EXTRACT_LLM_API_KEY", "EMPTY"),
        help="API key for extraction LLM endpoint (default: PALACE_EXTRACT_LLM_API_KEY or EMPTY).",
    )
    p_ingest.add_argument(
        "--json",
        action="store_true",
        help="Output machine-readable JSON summary.",
    )

    p_query = subparsers.add_parser(
        "query",
        help="Query the Mental Palace from the terminal.",
    )
    p_query.add_argument("question", nargs="+", help="Question to retrieve context for.")
    p_query.add_argument(
        "--palace-dir",
        default=default_dir,
        help="Directory storing palace data (default: PALACE_DIR or ./palace_data).",
    )
    p_query.add_argument(
        "--profile",
        choices=list(mcp_server.VALID_BUDGET_PROFILES),
        default="full_cloud",
        help="Context budget profile (default: full_cloud).",
    )
    p_query.add_argument(
        "--max-chars",
        type=int,
        default=None,
        help="Optional character ceiling for formatted briefing.",
    )
    p_query.add_argument(
        "--json",
        action="store_true",
        help="Output machine-readable JSON result.",
    )

    p_stats = subparsers.add_parser(
        "stats",
        help="Print Mental Palace statistics as JSON.",
    )
    p_stats.add_argument(
        "--palace-dir",
        default=default_dir,
        help="Directory storing palace data (default: PALACE_DIR or ./palace_data).",
    )

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)

    # Backwards-compatible MCP stdio routing when called with no args or MCP flags
    if not args_list or args_list[0] not in (*SUBCOMMANDS, "-h", "--help"):
        return mcp_server.main(args_list)

    if args_list[0] == "serve":
        return mcp_server.main(args_list[1:])

    parser = build_cli_parser()
    args = parser.parse_args(args_list)

    if args.subcommand == "ingest":
        return _cmd_ingest(args)
    if args.subcommand == "query":
        return _cmd_query(args)
    if args.subcommand == "stats":
        return _cmd_stats(args)

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
