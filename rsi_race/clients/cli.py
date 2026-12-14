"""Subscription CLI adapters (Codex, Claude Code, Antigravity), driven by configs/models.yaml.

Nothing here invents flags: every flag a spec uses must appear in that CLI's --help output, which
`rsi-race doctor` checks and records before any live request. Model ids are never guessed: a spec
whose model is still a placeholder refuses to run.

Each request runs in a fresh, empty temporary directory containing only request.md, with the
prompt on stdin, a wall-clock limit, and the CLI's own most restrictive documented settings.
Codex and Antigravity have no documented switch that removes all tools, so their transcripts are
audited: any tool call is counted and the proposal is flagged in the ledger and report.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time

from .base import Client, ClientResult

PLACEHOLDER = "SET-ME"


def _run(cmd, timeout=30, **kw):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, **kw)
        return p.returncode, p.stdout, p.stderr
    except FileNotFoundError:
        return 127, "", f"{cmd[0]}: not installed"
    except subprocess.TimeoutExpired:
        return 124, "", "timeout"


def doctor_spec(key: str, spec: dict) -> dict:
    """Installed? Version? Every flag present in --help? Model set? Never calls a model."""
    rep = {"key": key, "label": spec.get("label"), "binary": spec["binary"], "ok": True, "problems": []}
    if shutil.which(spec["binary"]) is None:
        rep["ok"] = False
        rep["problems"].append(f"'{spec['binary']}' is not on PATH")
        return rep
    code, out, err = _run(spec["version_cmd"])
    rep["version"] = (out or err).strip().splitlines()[0] if (out or err).strip() else ""
    help_text = ""
    for hc in spec["help_cmds"]:
        _, o, e = _run(hc)
        help_text += o + e
    missing = [f for f in spec["required_flags"] if f not in help_text]
    if missing:
        rep["ok"] = False
        rep["problems"].append(f"flags not found in --help: {missing}")
    if PLACEHOLDER in str(spec.get("model", PLACEHOLDER)):
        rep["ok"] = False
        rep["problems"].append("model id not set in configs/models.yaml (run the client's model list and copy the exact id)")
    rep["help_sha"] = __import__("hashlib").sha256(help_text.encode()).hexdigest()[:12]
    return rep


def _fill(tok: str, v: dict) -> str:
    for k, val in v.items():
        tok = tok.replace("{" + k + "}", str(val))
    return tok


class CLIClient(Client):
    def __init__(self, key: str, spec: dict, timeout_s: int = 600):
        self.key, self.spec, self.timeout_s = key, spec, timeout_s
        self.name = spec["client"]

    def propose(self, request: str, workdir: str, ctx: dict) -> ClientResult:
        s = self.spec
        res = ClientResult(text=None, ok=False, client=self.name, model_requested=s["model"], effort=s.get("effort", ""))
        if PLACEHOLDER in s["model"]:
            res.infra_error = "model id not configured"
            return res
        os.makedirs(workdir, exist_ok=True)
        with open(os.path.join(workdir, "request.md"), "w") as f:
            f.write(request)
        out_file = os.path.join(workdir, "reply.txt")
        vals = {"model": s["model"], "effort": s.get("effort", ""), "out_file": out_file, "workdir": workdir,
                "timeout": f"{self.timeout_s}s"}
        via_arg = s.get("prompt_via", "stdin") == "arg"
        cmd = [request if (via_arg and t == "{prompt}") else _fill(t, vals) for t in s["cmd"]]
        _, vout, verr = _run(s["version_cmd"])
        res.client_version = (vout or verr).strip().splitlines()[0] if (vout or verr).strip() else ""
        env = dict(os.environ)
        for k in s.get("unset_env", []):
            env.pop(k, None)
        t0 = time.monotonic()
        try:
            p = subprocess.run(cmd, input=None if via_arg else request, stdin=subprocess.DEVNULL if via_arg else None,
                               capture_output=True, text=True, cwd=workdir, env=env,
                               timeout=self.timeout_s)
            code, stdout, stderr = p.returncode, p.stdout, p.stderr
        except subprocess.TimeoutExpired as e:
            code, stdout, stderr = 124, (e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or ""), "timeout"
        res.duration_s = time.monotonic() - t0
        res.exit_code = code
        res.stderr_tail = (stderr or "")[-4000:]
        with open(os.path.join(workdir, "stdout.txt"), "w") as f:
            f.write(stdout or "")
        with open(os.path.join(workdir, "stderr.txt"), "w") as f:
            f.write(stderr or "")
        parse = getattr(self, "_parse_" + s["reply_from"])
        try:
            parse(res, stdout or "", out_file)
        except Exception as e:  # noqa: BLE001
            res.infra_error = f"could not read client output: {e}"
        if code == 124:
            res.infra_error = f"client timed out after {self.timeout_s}s"
        elif code != 0 and not res.text:
            res.infra_error = f"client exited {code}: {(stderr or '')[-300:]}"
        if res.tool_events:
            res.tool_event_samples = res.tool_event_samples[:5]
        res.ok = bool(res.text) and res.infra_error is None
        return res

    # ---- output readers -------------------------------------------------------------------
    def _parse_codex(self, res, stdout, out_file):
        """codex exec --json: JSONL events on stdout; final message via --output-last-message."""
        if os.path.exists(out_file):
            res.text = open(out_file).read()
        for line in stdout.splitlines():
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            blob = json.dumps(ev)
            item = ev.get("item") or {}
            kind = item.get("type") or ev.get("type", "")
            if any(k in str(kind) for k in ("command_execution", "file_change", "mcp_tool_call", "web_search", "exec_command")):
                res.tool_events += 1
                res.tool_event_samples.append(blob[:300])
            u = ev.get("usage")
            if isinstance(u, dict):
                res.usage = u
            for key in ("model", "model_slug"):
                if isinstance(ev.get(key), str):
                    res.model_reported.append(ev[key])
        res.model_reported = sorted(set(res.model_reported))

    def _parse_claude_json(self, res, stdout, out_file):
        """claude -p --output-format json: one JSON object with result, usage, modelUsage."""
        j = json.loads(stdout)
        res.text = j.get("result")
        res.usage = {k: j.get(k) for k in ("usage", "total_cost_usd", "num_turns", "duration_api_ms") if k in j}
        mu = j.get("modelUsage") or {}
        res.model_reported = sorted(mu.keys())
        if j.get("is_error"):
            res.infra_error = f"client reported error: {str(j.get('result'))[:300]}"
        if (j.get("num_turns") or 1) > 1:
            res.tool_events += int(j["num_turns"]) - 1
            res.tool_event_samples.append(f"num_turns={j['num_turns']}")

    def _parse_agy_json(self, res, stdout, out_file):
        """agy -p --output-format json: {conversation_id, status, response, error, duration_seconds,
        num_turns, usage}. No model field; an unknown --model exits 1 instead of falling back."""
        j = json.loads(stdout)
        res.text = j.get("response")
        res.usage = {"usage": j.get("usage"), "num_turns": j.get("num_turns"), "duration_seconds": j.get("duration_seconds")}
        if j.get("error") or str(j.get("status", "")).upper() == "ERROR":
            res.infra_error = f"client error: {str(j.get('error'))[:300]}"
        if (j.get("num_turns") or 1) > 1:
            res.tool_events += int(j["num_turns"]) - 1
            res.tool_event_samples.append(f"num_turns={j['num_turns']}")
        if "denied" in (res.stderr_tail or "").lower():   # soft-denied tool approvals are printed to stderr
            res.tool_events += 1
            res.tool_event_samples.append("tool approval soft-denied (stderr)")

    def _parse_agy_stream(self, res, stdout, out_file):
        """agy -p --output-format stream-json: init event carries model; tool events are counted."""
        texts, final = [], None
        for line in stdout.splitlines():
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            t = str(ev.get("type", ""))
            if isinstance(ev.get("model"), str):
                res.model_reported.append(ev["model"])
            if "tool" in t:
                res.tool_events += 1
                res.tool_event_samples.append(json.dumps(ev)[:300])
            if t in ("result", "final") and isinstance(ev.get("response"), str):
                final = ev["response"]
            if isinstance(ev.get("usage"), dict):
                res.usage = ev["usage"]
            if t in ("message", "assistant", "text") and isinstance(ev.get("text") or ev.get("content"), str):
                texts.append(ev.get("text") or ev.get("content"))
            if ev.get("status") == "ERROR" or ev.get("error"):
                res.infra_error = f"client error: {str(ev.get('error'))[:300]}"
        res.text = final if final is not None else ("".join(texts) or None)
        res.model_reported = sorted(set(res.model_reported))
