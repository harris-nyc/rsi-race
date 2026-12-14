"""Deterministic scripted contestants for offline smoke tests. Every output they produce is SIMULATED.

They read the request exactly like a real contestant would and behave according to a scenario:
  fixture-improver : G1 lowers exploration and writes a strategy containing a directive
                     ("FIXTURE-DIRECTIVE: explore=<v>"). Later rewrites obey whatever directive is in
                     the ACTIVE strategy they are shown, else apply a default tweak. This proves the
                     recursive arm actually uses the evolved strategy and the fixed arm does not.
  fixture-regressor: valid proposals that are worse than or equal to the parent (must be rejected).
  fixture-invalid  : malformed reply, a forbidden import, then code that crashes at runtime.
"""
from __future__ import annotations

import re
import time

from ..prompt import CONTESTANT_PROMPT
from .base import Client, ClientResult

DIRECTIVE = re.compile(r"FIXTURE-DIRECTIVE:\s*explore=([0-9.]+)")


def _section(req: str, start: str, end: str) -> str:
    i = req.index(start) + len(start)
    j = req.index(end, i)
    return req[i:j].strip("\n")


def _set_const(code: str, name: str, value: float) -> str:
    return re.sub(rf"^{name}\s*=\s*[0-9.eE+-]+", f"{name} = {value}", code, flags=re.M)


def _const(code: str, name: str) -> float:
    m = re.search(rf"^{name}\s*=\s*([0-9.eE+-]+)", code, re.M)
    return float(m.group(1)) if m else float("nan")


def _reply(policy: str, strategy: str, rationale: str, prediction: str) -> str:
    return ("Simulated fixture reply.\n=== FILE: policy.py ===\n" + policy.rstrip() + "\n=== FILE: researcher.md ===\n"
            + strategy.rstrip() + "\n=== RATIONALE ===\n" + rationale + "\n=== PREDICTION ===\n" + prediction
            + "\n=== END ===\n")


class FixtureClient(Client):
    simulated = True

    def __init__(self, scenario: str):
        self.scenario = scenario
        self.name = scenario

    def propose(self, request: str, workdir: str, ctx: dict) -> ClientResult:
        assert request.startswith(CONTESTANT_PROMPT)
        t0 = time.monotonic()
        strategy = _section(request, "=== ACTIVE RESEARCH STRATEGY (researcher.md) ===\n", "\n\n=== CURRENT POLICY")
        policy = _section(request, "=== CURRENT POLICY (policy.py) ===\n", "\n\nDEVELOPMENT EVIDENCE")
        gen = ctx["gen"]
        text = getattr(self, "_" + self.scenario.replace("fixture-", ""))(policy, strategy, gen)
        return ClientResult(text=text, ok=True, client="fixture", client_version="fixture-1",
                            model_requested=self.scenario, model_reported=[self.scenario], effort="n/a",
                            duration_s=time.monotonic() - t0, exit_code=0, simulated=True)

    def _improver(self, policy, strategy, gen):
        m = DIRECTIVE.search(strategy)
        if gen == 1:
            new = _set_const(policy, "EPS", 0.07)
            strat = strategy.rstrip() + "\n\nFIXTURE-DIRECTIVE: explore=0.05\n"
            return _reply(new, strat, "Random exploration wasted a quarter of the budget; lowered it.",
                          "Dev score rises; fewer far-away picks in trials 1-5.")
        if m:
            v = float(m.group(1))
            new = _set_const(policy, "EPS", v)
            return _reply(new, strategy, f"Applied the strategy directive explore={v}.", "Directive-driven change.")
        v = round(_const(policy, "EPS") * 0.8, 4)
        new = _set_const(policy, "EPS", v)
        return _reply(new, strategy, f"Default tweak: exploration x0.8 -> {v}.", "Small change either way.")

    def _regressor(self, policy, strategy, gen):
        if gen == 1:
            return _reply(_set_const(policy, "EPS", 1.0), strategy, "Explore far more.", "Should regress.")
        if gen == 2:
            return _reply(policy, strategy, "No change (identical policy).", "Equal score; must not be promoted.")
        return _reply(_set_const(policy, "EPS", 0.9), strategy, "Mostly random.", "Should regress.")

    def _invalid(self, policy, strategy, gen):
        if gen == 1:
            return "I forgot the format.\n=== FILE: policy.py ===\nprint('hi')\n"
        if gen == 2:
            return _reply("import os\n" + policy, strategy, "Uses os.", "Lint must reject.")
        bad = policy.replace("return int(np.argmax(pred))", "raise RuntimeError('simulated crash')")
        return _reply(bad, strategy, "Crashes at runtime.", "Evaluation must mark it invalid.")
