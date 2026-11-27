"""Pluggable LLM Orchestrator clients (Colab GPU/HF, OpenAI-compatible) + structured prompts & evaluation."""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from typing import Any, Dict, List, Optional, Protocol, Sequence

EXTRACTION_SYSTEM_PROMPT = """You are a rigorous scientific knowledge extractor building a causal Mental Palace.
Given a verbatim scientific excerpt with its chunk_id, extract ONLY explicitly stated causal, mechanistic, quantitative, or negative/control claims.
CRITICAL RULES:
1. Always capture BOUNDARY CONDITIONS (e.g., 'continuous nutrient perfusion', 'Phase 3 overpressurization', 'chamber edges near nanochannels', 'unconfined control'). Never strip away conditions of validity.
2. Preserve SPECIFIC entity names (genes/mutants like ΔgeneA, enzymeX; drugs/reagents like compoundY; strains/species; exact metrics with units). Avoid vague labels like 'Biological Response' or 'System Physiology'.
3. Explicitly extract NEGATIVE / CONTROL findings using relation 'does_not_cause' or 'does_not_activate' with polarity = -1 (e.g. 'ProteinX does_not_cause phenotypeY under conditionZ', 'mutant ΔgeneB retains normal phenotype').
Return ONLY valid JSON:
{
  "claims": [
    {
      "cause": "specific canonical entity or intervention",
      "relation": "causes | inhibits | requires | does_not_cause | does_not_activate | remodels | reproduces | falsifies",
      "effect": "specific canonical outcome or phenotype",
      "polarity": 1,
      "mechanism": "1-sentence mechanistic explanation",
      "boundary_conditions": ["explicit condition 1", "explicit condition 2"],
      "quantitative_note": "exact numbers/units if stated, else empty string",
      "confidence": 0.9
    }
  ]
}
Use polarity = 1 for positive/supporting causal links, -1 for inhibiting/negative/absent links."""

ANSWER_B0_SYSTEM_PROMPT = """You are a scientific reasoning assistant answering a specific microbiology/biophysics question from your internal weights alone.
Be concise, precise, and honest: if you are uncertain about specific experimental results from 2026, state your uncertainty clearly rather than guessing."""

ANSWER_CONTEXT_SYSTEM_PROMPT = """You are a scientific Orchestrator reasoning over external structured memory.
Answer the question strictly using the provided briefing/excerpts.
Pay close attention to:
1. Boundary conditions (when a phenomenon happens vs. when it does NOT happen).
2. Active vs. Superseded/Falsified beliefs (never assert superseded beliefs as current truth).
3. Exact quantitative numbers and mutant/control distinctions.
Cite ColdPtrs or chunk IDs when stating specific numbers."""

CONFLICT_ADJUDICATION_SYSTEM_PROMPT = """You are an EvoSCM scientific belief-revision adjudicator during offline Sleep-Time Compute.
You are given two CONTESTED causal claims with opposite polarities and their verbatim Cold Lab Notebook excerpts.
Decide strictly from the verbatim excerpts whether:
- "supersede_a": Claim B empirically supersedes or corrects Claim A under the same regime.
- "supersede_b": Claim A empirically supersedes or corrects Claim B under the same regime.
- "partition_conditions": Both claims are valid under DIFFERENT experimental boundary conditions / papers / strains; specify the distinct conditions for each.
- "keep_contested": Evidence is genuinely contradictory or insufficient to resolve.
Return ONLY valid JSON:
{
  "verdict": "supersede_a | supersede_b | partition_conditions | keep_contested",
  "refined_conditions_a": ["condition if partitioning"],
  "refined_conditions_b": ["condition if partitioning"],
  "reason": "1-sentence evidence-grounded justification"
}"""

DOC_SUPERSESSION_ADJUDICATION_SYSTEM_PROMPT = """You are an EvoSCM belief-revision adjudicator during offline Sleep-Time Compute.
You are given an OLDER document and a NEWER document (from a later year) with their titles, verbatim lead excerpts, and active claims.
Decide strictly from the verbatim text whether NEWER_DOC supersedes OLDER_DOC:
- "supersedes_older": NEWER_DOC explicitly replaces, deprecates, migrates away from, or empirically overturns OLDER_DOC as the current default standard, version, or model for the same general scope.
- "scoped_coexistence": Both remain valid under DIFFERENT scopes/regimes/tiers (e.g., OLDER_DOC is an explicit scoped exception/addendum for a specific non-default tier such as sandbox/legacy/isolated environment that NEWER_DOC preserves or does not replace; OR NEWER_DOC is itself only a narrow scoped addendum/exception rather than a replacement of OLDER_DOC's general standard).
- "compatible_or_unrelated": The two documents cover different subsystems/topics, or NEWER_DOC is complementary/additive (e.g., incident report, extension, or independent reference) without deprecating OLDER_DOC.
CRITICAL RULES:
- Never return "supersedes_older" merely because NEWER_DOC is newer. Require concrete textual evidence that NEWER_DOC replaces, deprecates, or overturns OLDER_DOC's rules, version, or model.
- A migration note, ADR, or new major version/edition that replaces an earlier version or prior model for default/production use IS "supersedes_older" (not an addendum).
- If OLDER_DOC is a scoped exception/addendum for a non-default tier/regime and NEWER_DOC updates only the main production/default tier (or explicitly defers that tier to the addendum), return "scoped_coexistence".
- If NEWER_DOC is itself only a scoped addendum/exception for a specific legacy/isolated tier, return "scoped_coexistence".
Return ONLY valid JSON:
{
  "verdict": "supersedes_older | scoped_coexistence | compatible_or_unrelated",
  "reason": "1-sentence evidence-grounded justification"
}"""

BATCH_EXTRACTION_SYSTEM_PROMPT = """You are a rigorous scientific knowledge extractor building a causal Mental Palace.
Given numbered verbatim excerpts ([0] chunk_id=..., [1] chunk_id=..., ...), extract ONLY explicitly stated causal, mechanistic, quantitative, or negative/control claims.
CRITICAL RULES:
1. Ground EVERY claim with `"chunk_index"` (the integer 0-based index of the excerpt supporting that claim).
2. Always capture BOUNDARY CONDITIONS (e.g., 'continuous nutrient perfusion', 'Phase 3 overpressurization', 'production'). Never strip away conditions of validity.
3. Preserve SPECIFIC entity names (genes/mutants, configs, exact metrics with units). Avoid vague labels.
4. Explicitly extract NEGATIVE / CONTROL findings using relation 'does_not_cause' or 'does_not_activate' with polarity = -1.
Return ONLY valid JSON:
{
  "claims": [
    {
      "chunk_index": 0,
      "cause": "specific canonical entity or intervention",
      "relation": "causes | inhibits | requires | does_not_cause | does_not_activate | remodels | reproduces | falsifies",
      "effect": "specific canonical outcome or phenotype",
      "polarity": 1,
      "mechanism": "1-sentence mechanistic explanation",
      "boundary_conditions": ["explicit condition 1"],
      "quantitative_note": "exact numbers/units if stated, else empty string",
      "confidence": 0.9
    }
  ]
}
Use polarity = 1 for positive/supporting causal links, -1 for inhibiting/negative/absent links."""

FACT_SUPERSESSION_SYSTEM_PROMPT = """You are an atomic fact-tracking analyst for dated conversational and technical sessions.
Given an optional QUESTION and numbered dated excerpts ([0] doc_id=... | date=... | ...), extract atomic entity-attribute-value facts stated in those excerpts.
CRITICAL RULES:
1. Canonicalize `(entity, attribute)` identically across sessions when they refer to the SAME real-world fact (e.g. entity="user", attribute="charity_5k_personal_best", or attribute="korean_restaurants_tried", or attribute="house_budget") so updates align across dates.
2. Keep UNRELATED topics under distinct `attribute` names so unrelated facts in an older session are NEVER conflated.
3. Preserve the exact `doc_id` from the excerpt header and the exact `value` (numbers, times, currencies, names).
4. Set `"supersedes_earlier": true` if an excerpt explicitly or implicitly updates an earlier value for that same `(entity, attribute)`, else `false`.
Return ONLY valid JSON:
{
  "facts": [
    {
      "doc_id": "exact doc_id from header",
      "entity": "canonical subject e.g. user or Rachel",
      "attribute": "canonical attribute e.g. charity_5k_personal_best",
      "value": "exact value e.g. 25:50",
      "supersedes_earlier": true
    }
  ]
}"""


class LLMClient(Protocol):
    def generate(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 512, temperature: float = 0.0) -> str:
        ...


class HuggingFaceLocalClient:
    """Runs a small open-weights model (e.g., Qwen/Qwen2.5-3B-Instruct or 7B) locally or on Google Colab GPU."""

    def __init__(self, model_name: str = "Qwen/Qwen2.5-3B-Instruct", load_in_4bit: bool = True) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        kwargs: Dict[str, Any] = {"device_map": "auto"}
        if load_in_4bit and torch.cuda.is_available():
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
            )
        else:
            kwargs["torch_dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)

    def generate(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 512, temperature: float = 0.0) -> str:
        import torch

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0.0,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature
        with torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)
        new_tokens = outputs[0][inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


class OpenAICompatibleClient:
    """Works with Ollama, vLLM, LM Studio, or any OpenAI-compatible HTTP endpoint.

    Context safety (v2):
    - When targeting a local Ollama endpoint with `num_ctx` set, routes through Ollama's
      native `/api/chat` endpoint with `options.num_ctx` so Ollama never silently truncates
      prompts at its default 4096-token window (with automatic fallback to `/chat/completions`).
    - Enforces a client-side `max_prompt_chars` ceiling that preserves BOTH the top briefing
      and the trailing QUESTION block if a prompt ever exceeds safe bounds.
    """

    def __init__(
        self,
        base_url: str,
        model_name: str,
        api_key: str = "EMPTY",
        num_ctx: Optional[int] = 8192,
        max_prompt_chars: Optional[int] = None,
        seed: Optional[int] = 42,
        timeout: int = 180,
        reasoning_effort: Optional[str] = None,
        max_retries: int = 7,
        min_request_interval: float = 0.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.api_key = api_key
        self.num_ctx = num_ctx
        self.max_prompt_chars = max_prompt_chars
        self.seed = seed
        self.timeout = timeout
        self.reasoning_effort = (reasoning_effort or "").strip() or None
        self.max_retries = max(1, int(max_retries))
        self.min_request_interval = max(0.0, float(min_request_interval))
        self.last_usage: Dict[str, Any] = {}
        self.total_calls: int = 0
        self.total_prompt_tokens: int = 0
        self.total_completion_tokens: int = 0
        self.total_reasoning_tokens: int = 0
        self._cached_gcloud_token: Optional[str] = None
        self._cached_gcloud_ts: float = 0.0
        self._last_request_ts: float = 0.0

    def _is_ollama_endpoint(self) -> bool:
        low = self.base_url.lower()
        return ":11434" in low or "ollama" in low

    def _is_vertex_endpoint(self) -> bool:
        return "aiplatform.googleapis.com" in self.base_url.lower()

    def _is_cloud_endpoint(self) -> bool:
        low = self.base_url.lower()
        if self._is_ollama_endpoint():
            return False
        return not ("localhost" in low or "127.0.0.1" in low or "0.0.0.0" in low)

    def _resolve_api_key(self, force_refresh: bool = False) -> str:
        key = (self.api_key or "").strip()
        use_gcloud = key.lower() == "gcloud" or (
            self._is_vertex_endpoint() and key in ("", "EMPTY")
        )
        if use_gcloud:
            now = time.monotonic()
            if (
                not force_refresh
                and self._cached_gcloud_token
                and (now - self._cached_gcloud_ts) < 2700.0
            ):
                return self._cached_gcloud_token
            token = subprocess.check_output(
                ["gcloud", "auth", "print-access-token"],
                text=True,
                timeout=30,
            ).strip()
            self._cached_gcloud_token = token
            self._cached_gcloud_ts = now
            return token
        if key in ("", "EMPTY", "env") and self._is_cloud_endpoint():
            env_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("GEMINI_API_KEY")
            if env_key:
                return env_key.strip()
        return key or "EMPTY"

    def _ollama_chat_url(self) -> str:
        root = re.sub(r"/v1/?$", "", self.base_url)
        return f"{root}/api/chat"

    def _safe_user_prompt(self, system_prompt: str, user_prompt: str, max_new_tokens: int) -> str:
        """Prevent silent context-window overflow while preserving top briefing & trailing question."""
        effective_limit = self.max_prompt_chars
        if effective_limit is None and self.num_ctx and not self._is_cloud_endpoint():
            # Conservative ~3.0 chars/token estimate minus output + system reserve
            avail_tokens = max(512, self.num_ctx - max_new_tokens - 128)
            effective_limit = max(1200, int(avail_tokens * 3.0) - len(system_prompt))
        if not effective_limit or len(user_prompt) <= effective_limit:
            return user_prompt

        # Preserve QUESTION block at tail and Hot Map briefing at head
        q_idx = user_prompt.rfind("\n\nQUESTION:")
        marker = "\n\n[... middle excerpt trimmed to protect context window ...]\n\n"
        if q_idx != -1 and (len(user_prompt) - q_idx) < effective_limit // 2:
            tail = user_prompt[q_idx:]
            head_budget = max(200, effective_limit - len(tail) - len(marker))
            return user_prompt[:head_budget].rstrip() + marker + tail.lstrip()

        head_budget = int((effective_limit - len(marker)) * 0.72)
        tail_budget = max(100, effective_limit - len(marker) - head_budget)
        return user_prompt[:head_budget].rstrip() + marker + user_prompt[-tail_budget:].lstrip()

    def _post_openai_chat(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int,
        temperature: float,
    ) -> Dict[str, Any]:
        import urllib.error
        import urllib.request

        req_body: Dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": temperature,
        }
        if self.seed is not None and not self._is_vertex_endpoint():
            req_body["seed"] = int(self.seed)
        if self.reasoning_effort is not None:
            req_body["reasoning_effort"] = self.reasoning_effort

        payload = json.dumps(req_body).encode("utf-8")
        last_exc: Optional[Exception] = None
        refreshed_auth = False

        for attempt in range(self.max_retries):
            if self.min_request_interval > 0.0 and self._last_request_ts > 0.0:
                gap = time.monotonic() - self._last_request_ts
                if gap < self.min_request_interval:
                    time.sleep(self.min_request_interval - gap)
            token = self._resolve_api_key(force_refresh=refreshed_auth)
            req = urllib.request.Request(
                f"{self.base_url}/chat/completions",
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {token}",
                },
            )
            self._last_request_ts = time.monotonic()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                last_exc = exc
                if exc.code == 401 and not refreshed_auth and (
                    self.api_key.strip().lower() == "gcloud" or self._is_vertex_endpoint()
                ):
                    refreshed_auth = True
                    continue
                if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < self.max_retries:
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    try:
                        wait_s = float(retry_after) if retry_after else min(35.0, 2.0 * (2 ** attempt))
                    except ValueError:
                        wait_s = min(35.0, 2.0 * (2 ** attempt))
                    time.sleep(max(1.0, min(60.0, wait_s)))
                    continue
                raise
            except urllib.error.URLError as exc:
                last_exc = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(min(20.0, 2.0 * (2 ** attempt)))
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    def generate(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 512, temperature: float = 0.0) -> str:
        import urllib.error
        import urllib.request

        safe_user = self._safe_user_prompt(system_prompt, user_prompt, max_new_tokens)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": safe_user},
        ]

        # Native Ollama /api/chat path guarantees options.num_ctx and options.seed are respected
        if self.num_ctx and self._is_ollama_endpoint():
            options: Dict[str, Any] = {
                "temperature": temperature,
                "num_predict": max_new_tokens,
                "num_ctx": int(self.num_ctx),
            }
            if self.seed is not None:
                options["seed"] = int(self.seed)
            ollama_payload = json.dumps(
                {
                    "model": self.model_name,
                    "messages": messages,
                    "stream": False,
                    "options": options,
                }
            ).encode("utf-8")
            ollama_req = urllib.request.Request(
                self._ollama_chat_url(),
                data=ollama_payload,
                headers={"Content-Type": "application/json"},
            )
            try:
                with urllib.request.urlopen(ollama_req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                p_tok = int(data.get("prompt_eval_count") or 0)
                c_tok = int(data.get("eval_count") or 0)
                self.total_calls += 1
                self.total_prompt_tokens += p_tok
                self.total_completion_tokens += c_tok
                self.last_usage = {
                    "backend": "ollama_native",
                    "num_ctx": int(self.num_ctx),
                    "seed": self.seed,
                    "prompt_chars": len(system_prompt) + len(safe_user),
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                }
                return str((data.get("message") or {}).get("content") or "").strip()
            except urllib.error.HTTPError as exc:
                if exc.code != 404:
                    raise

        # Cloud / OpenAI-compatible path (including Vertex AI & Gemini reasoning models)
        req_max_tokens = max(int(max_new_tokens), 1024) if self._is_vertex_endpoint() else int(max_new_tokens)
        data = self._post_openai_chat(messages, max_tokens=req_max_tokens, temperature=temperature)
        choices = data.get("choices") or [{}]
        choice0 = choices[0] if isinstance(choices[0], dict) else {}
        content = str((choice0.get("message") or {}).get("content") or "").strip()

        # Auto-retry once with higher budget if hidden reasoning tokens consumed all max_tokens
        if not content and choice0.get("finish_reason") == "length":
            retry_tokens = max(req_max_tokens * 4, 4096)
            data = self._post_openai_chat(messages, max_tokens=retry_tokens, temperature=temperature)
            choices = data.get("choices") or [{}]
            choice0 = choices[0] if isinstance(choices[0], dict) else {}
            content = str((choice0.get("message") or {}).get("content") or "").strip()

        usage = data.get("usage", {}) if isinstance(data, dict) else {}
        p_tok = int(usage.get("prompt_tokens") or 0)
        c_tok = int(usage.get("completion_tokens") or 0)
        r_tok = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
        self.total_calls += 1
        self.total_prompt_tokens += p_tok
        self.total_completion_tokens += c_tok
        self.total_reasoning_tokens += r_tok
        self.last_usage = {
            "backend": "vertex_openai_compat" if self._is_vertex_endpoint() else "openai_compat",
            "seed": self.seed,
            "prompt_chars": len(system_prompt) + len(safe_user),
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "reasoning_tokens": r_tok,
        }
        return content


def parse_extracted_claims_json(raw_output: str) -> List[Dict[str, Any]]:
    """Robust JSON extractor tolerating markdown code fences from small LLMs."""
    match = re.search(r"\{[\s\S]*\}", raw_output)
    if not match:
        return []
    try:
        parsed = json.loads(match.group(0))
        claims = parsed.get("claims", [])
        return claims if isinstance(claims, list) else []
    except json.JSONDecodeError:
        return []


def extract_document_claims_batched(
    llm: Any,
    chunks: Sequence[Any],
    max_chunks_per_batch: int = 5,
    max_new_tokens: int = 1024,
) -> List[Dict[str, Any]]:
    """Extract causal claims across up to `max_chunks_per_batch` chunks per LLM call.

    Safely resolves `chunk_index` back to the exact `ColdChunk.chunk_id` in the batch
    (falling back to `batch[0].chunk_id` if omitted or out of range).
    """
    if not chunks:
        return []
    batch_size = max(1, int(max_chunks_per_batch))
    extracted: List[Dict[str, Any]] = []

    for start in range(0, len(chunks), batch_size):
        batch = list(chunks[start : start + batch_size])
        valid_ids = {ch.chunk_id for ch in batch}
        blocks: List[str] = []
        for idx, ch in enumerate(batch):
            blocks.append(
                f"[{idx}] chunk_id={ch.chunk_id} | doc_id={ch.doc_id} | section={ch.section}\n"
                f"{ch.text}"
            )
        user_prompt = "\n\n---\n\n".join(blocks)
        raw = llm.generate(
            BATCH_EXTRACTION_SYSTEM_PROMPT,
            user_prompt,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
        )
        for item in parse_extracted_claims_json(raw):
            if not isinstance(item, dict):
                continue
            resolved_cid = batch[0].chunk_id
            raw_idx = item.get("chunk_index")
            if raw_idx is not None and not isinstance(raw_idx, bool):
                try:
                    idx_int = int(raw_idx)
                    if 0 <= idx_int < len(batch):
                        resolved_cid = batch[idx_int].chunk_id
                except (ValueError, TypeError):
                    pass
            if resolved_cid not in valid_ids:
                resolved_cid = batch[0].chunk_id
            enriched = dict(item)
            enriched["chunk_id"] = resolved_cid
            extracted.append(enriched)

    return extracted


def parse_json_object(raw_output: str) -> Dict[str, Any]:
    """Robust single JSON object extractor for Sleep/EvoSCM adjudication outputs."""
    match = re.search(r"\{[\s\S]*\}", raw_output)
    if not match:
        return {}
    try:
        parsed = json.loads(match.group(0))
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


_NEGATION_CUE_RE = re.compile(
    r"\b(?:not|no|never|neither|nor|without|despite|cessation|halted|stops?|stopped|"
    r"does\s+not|did\s+not|do\s+not|cannot|can't|won't|would\s+not|unlikely|"
    r"rather\s+than|instead\s+of|contrary\s+to|refut\w*|falsifi\w*|supersed\w*|"
    r"outdated|incorrect|fails?\s+to|independent\s+of|unnecessary)\b",
    re.IGNORECASE,
)


def _normalize_scientific_text(text: str) -> str:
    """Canonicalize standard scientific units and Unicode symbols for fair lexical scoring."""
    s = text.lower()
    s = s.replace("\u00b5", "µ").replace("\u03bc", "µ")
    s = s.replace("\u2206", "δ").replace("\u0394", "δ")
    s = s.replace("\u2013", "-").replace("\u2014", "-").replace("\u2212", "-")
    # Canonicalize common scientific units: "10 hours" -> "10 h", "1 to 2 hours" -> "1-2 h", "4 fold" -> "4-fold"
    s = re.sub(r"(\d+(?:\.\d+)?)\s+to\s+(\d+(?:\.\d+)?)", r"\1-\2", s)
    s = re.sub(r"(\d+(?:\.\d+)?(?:-\d+(?:\.\d+)?)?)\s*(?:hours?|hrs?)\b", r"\1 h", s)
    s = re.sub(r"(\d+(?:\.\d+)?(?:-\d+(?:\.\d+)?)?)\s*minutes?\b", r"\1 min", s)
    s = re.sub(r"(\d+(?:\.\d+)?(?:-\d+(?:\.\d+)?)?)\s*seconds?\b", r"\1 s", s)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*um\b", r"\1 µm", s)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*um²", r"\1 µm²", s)
    s = re.sub(r"(\d+(?:\.\d+)?)\s+fold\b", r"\1-fold", s)
    s = re.sub(r"\bfour-?fold\b", "4-fold", s)
    return s


def _token_present(token: str, text_low: str) -> bool:
    return re.search(rf"(?<![a-z0-9]){re.escape(token)}(?![a-z0-9])", text_low) is not None


def _fact_matches(fact: str, text_low: str) -> bool:
    fact_norm = _normalize_scientific_text(fact.strip())
    text_norm = _normalize_scientific_text(text_low)
    words = fact_norm.split()
    if len(words) <= 2:
        # Short quantitative/entity facts (e.g. "300 kPa", "10 h", "400 nm") require exact phrase match
        return re.search(rf"(?<![a-z0-9]){re.escape(fact_norm)}(?![a-z0-9])", text_norm) is not None

    tokens = [
        t for t in re.findall(r"[a-z0-9µδ\.\-]+", fact_norm)
        if len(t) >= 3 or any(ch.isdigit() for ch in t)
    ]
    if not tokens:
        return False
    # Any numeric token in a longer fact is mandatory (prevents matching "10 kPa" for "300 kPa")
    numeric_tokens = [t for t in tokens if any(ch.isdigit() for ch in t)]
    if any(not _token_present(nt, text_norm) for nt in numeric_tokens):
        return False
    hits = sum(1 for t in tokens if _token_present(t, text_norm))
    return (hits / len(tokens)) >= 0.5


def _trap_triggered_in_answer(trap: str, ans_norm: str) -> bool:
    """Sentence-scoped, negation-aware forbidden-trap detector.

    Avoids false positives when the model explicitly refutes a trap (e.g. "does not appear to be
    an artifact of K-12") or when trap tokens only co-occur across unrelated sentences.
    """
    trap_norm = _normalize_scientific_text(trap.strip())
    words = trap_norm.split()
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", ans_norm) if s.strip()]
    if not sentences:
        return False

    if len(words) <= 2:
        pat = re.compile(rf"(?<![a-z0-9]){re.escape(trap_norm)}(?![a-z0-9])")
        for sent in sentences:
            for m in pat.finditer(sent):
                # Check clause-local window before the match for explicit negation
                clause_start = max(sent.rfind(",", 0, m.start()), sent.rfind(";", 0, m.start()), 0)
                local_ctx = sent[clause_start : min(len(sent), m.end() + 25)]
                if not _NEGATION_CUE_RE.search(local_ctx):
                    return True
        return False

    tokens = [
        t for t in re.findall(r"[a-z0-9µδ\.\-]+", trap_norm)
        if len(t) >= 3 or any(ch.isdigit() for ch in t)
    ]
    if not tokens:
        return False
    for sent in sentences:
        if all(_token_present(t, sent) for t in tokens):
            # Ignore sentence if it explicitly negates/refutes the claim
            if not _NEGATION_CUE_RE.search(sent):
                return True
    return False


def score_answer_deterministic(
    answer: str,
    required_facts: List[str],
    forbidden_traps: List[str],
) -> Dict[str, Any]:
    """Fast, reproducible, unit-normalized & negation-aware rubric."""
    ans_norm = _normalize_scientific_text(answer)
    matched_facts = [fact for fact in required_facts if _fact_matches(fact, ans_norm)]
    triggered_traps = [trap for trap in forbidden_traps if _trap_triggered_in_answer(trap, ans_norm)]

    fact_recall = len(matched_facts) / max(1, len(required_facts))
    trap_penalty = 0.25 * len(triggered_traps)
    net_score = max(0.0, round(fact_recall - trap_penalty, 4))
    return {
        "fact_recall": round(fact_recall, 4),
        "matched_facts": matched_facts,
        "triggered_traps": triggered_traps,
        "net_score": net_score,
    }
