"""Deterministic safe Python sandbox for WorldCoder synthesized world models.

Defense-in-depth architecture (3 layers):
1. Static AST validator: blocks all imports, while-loops, dunder attributes,
   unsafe builtins/names, and verifies a top-level `def predict(...)` signature.
2. Restricted execution namespace: pure side-effect-free SAFE_BUILTINS only.
3. Isolated subprocess (`python3 -I`) with CPU limit and strict wall-clock timeout.
"""
from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

MAX_CODE_CHARS = 20_000

FORBIDDEN_AST_NODES = (
    ast.Import,
    ast.ImportFrom,
    ast.AsyncFunctionDef,
    ast.AsyncFor,
    ast.AsyncWith,
    ast.Await,
    ast.Yield,
    ast.YieldFrom,
    ast.Global,
    ast.Nonlocal,
    ast.Delete,
    ast.With,
    ast.While,
    ast.ClassDef,
)

FORBIDDEN_NAMES = frozenset(
    {
        "__import__",
        "__builtins__",
        "__loader__",
        "__spec__",
        "__name__",
        "__file__",
        "__package__",
        "eval",
        "exec",
        "compile",
        "open",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "dir",
        "getattr",
        "setattr",
        "delattr",
        "hasattr",
        "type",
        "object",
        "super",
        "memoryview",
        "bytearray",
        "help",
        "exit",
        "quit",
        "print",
    }
)


@dataclass
class ASTCheckResult:
    ok: bool
    error: str = ""


@dataclass
class SandboxCallResult:
    ok: bool
    output: Optional[Dict[str, Any]] = None
    error: str = ""


def extract_python_code(raw_output: str) -> str:
    """Extract Python source code defining `predict(...)` from an LLM response."""
    if not raw_output:
        return ""
    text = raw_output.strip()

    # 1. Inspect markdown fenced code blocks (prefer the last block containing `def predict`)
    fenced_blocks = re.findall(r"```(?:python|py)?\s*\n([\s\S]*?)```", text, flags=re.IGNORECASE)
    predict_blocks = [blk.strip() for blk in fenced_blocks if re.search(r"\bdef\s+predict\s*\(", blk)]
    if predict_blocks:
        return predict_blocks[-1]
    if fenced_blocks:
        return fenced_blocks[-1].strip()

    # 2. Fallback: extract bare Python starting from `def predict(`
    m = re.search(r"^\s*def\s+predict\s*\(", text, flags=re.MULTILINE)
    if m:
        candidate = text[m.start() :].strip()
        # Trim trailing prose lines if `ast.parse` fails on trailing explanation
        lines = candidate.splitlines()
        for end_idx in range(len(lines), 0, -1):
            snippet = "\n".join(lines[:end_idx]).strip()
            try:
                ast.parse(snippet)
                return snippet
            except SyntaxError:
                continue
        return candidate

    return text


def validate_predict_ast(code: str) -> ASTCheckResult:
    """Statically validate AST safety and required `predict(...)` entrypoint."""
    if not code or not code.strip():
        return ASTCheckResult(ok=False, error="EmptyCodeError: no Python code was generated.")
    if len(code) > MAX_CODE_CHARS:
        return ASTCheckResult(
            ok=False,
            error=f"CodeSizeError: generated code ({len(code)} chars) exceeds limit ({MAX_CODE_CHARS}).",
        )

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        line_info = f"line {exc.lineno}" if exc.lineno else "unknown line"
        return ASTCheckResult(ok=False, error=f"SyntaxError ({line_info}): {exc.msg}")

    for node in ast.walk(tree):
        if isinstance(node, FORBIDDEN_AST_NODES):
            return ASTCheckResult(
                ok=False,
                error=f"SecurityError: disallowed construct '{type(node).__name__}' at line {getattr(node, 'lineno', '?')}.",
            )
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            return ASTCheckResult(
                ok=False,
                error=f"SecurityError: private/dunder attribute '{node.attr}' is forbidden at line {getattr(node, 'lineno', '?')}.",
            )
        if isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES or (node.id.startswith("__") and node.id.endswith("__")):
                return ASTCheckResult(
                    ok=False,
                    error=f"SecurityError: forbidden identifier '{node.id}' at line {getattr(node, 'lineno', '?')}.",
                )

    predict_defs = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "predict"
    ]
    if not predict_defs:
        return ASTCheckResult(
            ok=False,
            error="SignatureError: top-level function 'def predict(strain, confinement, nutrient_perfusion, inhibitor, duration_h)' not found.",
        )

    fn_node = predict_defs[-1]
    args = fn_node.args
    n_pos = len(args.posonlyargs) + len(args.args)
    if args.vararg is None and n_pos != 5:
        return ASTCheckResult(
            ok=False,
            error=(
                f"SignatureError: 'predict' must accept 5 parameters "
                f"(strain, confinement, nutrient_perfusion, inhibitor, duration_h), got {n_pos}."
            ),
        )

    return ASTCheckResult(ok=True)


_RUNNER_SCRIPT = r"""
import json
import sys
import traceback

try:
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (2, 3))
except Exception:
    pass

SAFE_BUILTINS = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "range": range,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "True": True,
    "False": False,
    "None": None,
    "ValueError": ValueError,
    "TypeError": TypeError,
    "KeyError": KeyError,
}

def main():
    payload = json.loads(sys.stdin.read())
    code = payload["code"]
    cases = payload["cases"]
    ns = {"__builtins__": SAFE_BUILTINS}
    try:
        exec(compile(code, "<world_model>", "exec"), ns, ns)
    except Exception as exc:
        print(json.dumps({"load_ok": False, "load_error": f"{type(exc).__name__}: {exc}", "results": []}))
        return

    fn = ns.get("predict")
    if not callable(fn):
        print(json.dumps({"load_ok": False, "load_error": "SignatureError: 'predict' is not callable.", "results": []}))
        return

    results = []
    for c in cases:
        try:
            out = fn(
                c["strain"],
                bool(c["confinement"]),
                bool(c["nutrient_perfusion"]),
                bool(c["inhibitor"]),
                int(c["duration_h"]),
            )
            if not isinstance(out, dict):
                results.append({
                    "ok": False,
                    "output": None,
                    "error": f"ReturnTypeError: expected dict, got {type(out).__name__}",
                })
            else:
                clean = {str(k): (v if isinstance(v, (str, int, float, bool)) or v is None else str(v)) for k, v in out.items()}
                results.append({"ok": True, "output": clean, "error": ""})
        except Exception as exc:
            tb = traceback.format_exc().strip().splitlines()
            short_tb = tb[-1] if tb else f"{type(exc).__name__}: {exc}"
            results.append({"ok": False, "output": None, "error": short_tb})

    print(json.dumps({"load_ok": True, "load_error": "", "results": results}))

if __name__ == "__main__":
    main()
"""


def execute_predict_batch(
    code: str,
    cases: List[Dict[str, Any]],
    timeout_sec: float = 2.0,
) -> Tuple[bool, str, List[SandboxCallResult]]:
    """Validate AST and execute `predict(...)` on a batch of interventions in an isolated subprocess.

    Returns:
        (batch_ok, batch_error, per_case_results)
    """
    ast_check = validate_predict_ast(code)
    if not ast_check.ok:
        return False, ast_check.error, []

    payload = json.dumps({"code": code, "cases": cases})
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _RUNNER_SCRIPT],
            input=payload,
            text=True,
            capture_output=True,
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, f"SandboxTimeoutError: execution exceeded {timeout_sec:.1f}s.", []
    except Exception as exc:
        return False, f"SandboxLaunchError: {type(exc).__name__}: {exc}", []

    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip().splitlines()
        msg = err_tail[-1] if err_tail else f"exit code {proc.returncode}"
        return False, f"SandboxRuntimeError: {msg}", []

    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        return False, f"SandboxProtocolError: invalid JSON output ({exc}).", []

    if not data.get("load_ok", False):
        return False, str(data.get("load_error", "Unknown module load error")), []

    raw_results = data.get("results", [])
    if len(raw_results) != len(cases):
        return False, f"SandboxProtocolError: expected {len(cases)} results, got {len(raw_results)}.", []

    parsed: List[SandboxCallResult] = [
        SandboxCallResult(
            ok=bool(r.get("ok", False)),
            output=r.get("output") if isinstance(r.get("output"), dict) else None,
            error=str(r.get("error", "")),
        )
        for r in raw_results
    ]
    return True, "", parsed
