"""Static checks on a model-written policy.py and researcher.md before anything runs.

This is a guard, not the security boundary (that is isolation.py). It keeps proposals inside
the declared interface and dependency set so a rejection is explainable.
"""
from __future__ import annotations

import ast
import re

ALLOWED_IMPORTS = {"numpy", "scipy", "math", "random", "itertools", "functools", "heapq", "collections",
                   "dataclasses", "typing", "statistics", "bisect", "warnings", "__future__"}
BANNED_CALLS = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "input",
                "breakpoint", "getattr", "setattr", "delattr", "memoryview"}
BANNED_NAMES = {"os", "sys", "subprocess", "socket", "importlib", "ctypes", "builtins", "shutil", "pathlib",
                "pickle", "marshal", "signal", "threading", "multiprocessing", "inspect", "gc"}
MAX_POLICY_CHARS = 40000
MAX_STRATEGY_CHARS = 3000
PROVIDER_WORDS = re.compile(r"\b(openai|anthropic|google|deepmind|gemini|claude|chatgpt|gpt-?\d|astra|fable|"
                            r"neon|opus|sonnet|codex|antigravity|mythos)\b", re.I)


def check_policy(code: str) -> str | None:
    if len(code) > MAX_POLICY_CHARS:
        return f"policy.py is {len(code)} chars (limit {MAX_POLICY_CHARS})"
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"SyntaxError: {e.msg} (line {e.lineno})"
    has_suggest = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in ALLOWED_IMPORTS:
                    return f"import of '{a.name}' is not allowed (allowed: numpy, scipy, Python math/stdlib helpers)"
        elif isinstance(node, ast.ImportFrom):
            if node.level or (node.module or "").split(".")[0] not in ALLOWED_IMPORTS:
                return f"import from '{node.module}' is not allowed"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in BANNED_CALLS:
            return f"call to '{node.func.id}' is not allowed"
        elif isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            return f"use of '{node.id}' is not allowed"
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr not in ("__init__", "__name__"):
            return f"dunder attribute '{node.attr}' is not allowed"
        elif isinstance(node, ast.FunctionDef) and node.name == "suggest" and node.col_offset == 0:
            args = [a.arg for a in node.args.args]
            if len(args) != 4:
                return f"suggest must take exactly (X_observed, y_observed, X_pending, seed); got {args}"
            has_suggest = True
    if not has_suggest:
        return "policy.py must define a top-level suggest(X_observed, y_observed, X_pending, seed)"
    return None


def check_strategy(text: str) -> str | None:
    if not text.strip():
        return "researcher.md is empty"
    if len(text) > MAX_STRATEGY_CHARS:
        return f"researcher.md is {len(text)} chars (limit {MAX_STRATEGY_CHARS})"
    m = PROVIDER_WORDS.search(text)
    if m:
        return f"researcher.md mentions a provider or model identifier ('{m.group(0)}')"
    if re.search(r"https?://", text):
        return "researcher.md contains a URL"
    return None
