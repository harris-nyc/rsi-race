"""Acceptance tests from the brief (section 8). Offline, no model calls, no GPU."""
import io
import json
import os
import re
import zipfile

import numpy as np
import pytest

from rsi_race import controller as C
from rsi_race import isolation
from rsi_race import parse as P
from rsi_race import score as S
from rsi_race.bench import common
from rsi_race.bench.common import Task
from rsi_race.clients.base import ClientResult
from rsi_race.clients.fixture import FixtureClient

ROOT = common.ROOT
G0 = open(os.path.join(ROOT, "agents/g0/policy.py")).read()
LEVEL = isolation.detect()


def tiny_task(n=12, seed=0, tid="t:0:0"):
    r = np.random.default_rng(seed)
    return Task(tid, "t", "0", "grp", r.random((n, 3)), r.random(n))


# ---------------------------------------------------------------- scoring
def test_hand_calculated_score():
    y = np.array([0.0, 1.0, 2.0, 3.0, 4.0])          # min 0, max 4
    # warm start row 1 (y=1 -> 0.25); picks: row 3 (0.75), row 2 (no change), row 4 (1.0)
    score, curve = S.trace_score(y, [1], [3, 2, 4], 3)
    assert curve == [0.75, 0.75, 1.0]
    assert score == pytest.approx((0.75 + 0.75 + 1.0) / 3)
    # warm start already contains the best: every trial scores 1 (missed warm start would give less)
    assert S.trace_score(y, [4, 0], [0], 2)[0] == 1.0
    # an episode that stops early carries the incumbent forward
    assert S.trace_score(y, [0], [2], 3)[1] == [0.5, 0.5, 0.5]


def test_direction_larger_is_better():
    y = np.array([10.0, 20.0, 30.0])
    hi = S.trace_score(y, [0], [2], 1)[0]
    lo = S.trace_score(y, [0], [1], 1)[0]
    assert hi > lo


@pytest.mark.skipif(LEVEL not in isolation.ALLOWED_FOR_UNTRUSTED, reason="no isolation on this host")
def test_replay_reproduces_score():
    t = tiny_task(40)
    seed = {"name": "s0", "init": [0, 1, 2, 3, 4]}
    a = S.run_episode(G0, t, seed, 6, LEVEL)
    b = S.run_episode(G0, t, seed, 6, LEVEL)
    assert a["picked_rows"] == b["picked_rows"] and a["score"] == b["score"]
    assert S.trace_score(t.y, a["init_rows"], a["picked_rows"], 6)[0] == a["score"]
    assert len(set(a["picked_rows"]) | set(seed["init"])) == 5 + 6     # no duplicates possible


# ---------------------------------------------------------------- failure visibility
BAD = {
    "out_of_range": "def suggest(X_observed, y_observed, X_pending, seed):\n    return len(X_pending) + 3\n",
    "crash": "def suggest(X_observed, y_observed, X_pending, seed):\n    raise ValueError('boom')\n",
    "import_error": "import numpy as np\nraise SystemExit(3)\ndef suggest(a, b, c, d):\n    return 0\n",
    "cpu": "def suggest(X_observed, y_observed, X_pending, seed):\n    x = 0\n    for i in range(10**9):\n        x += i\n    return 0\n",
    "non_int": "def suggest(X_observed, y_observed, X_pending, seed):\n    return 'a'\n",
}


@pytest.mark.skipif(LEVEL not in isolation.ALLOWED_FOR_UNTRUSTED, reason="no isolation on this host")
@pytest.mark.parametrize("kind", list(BAD))
def test_policy_failures_are_visible(kind, monkeypatch):
    monkeypatch.setattr(S, "DECISION_WALL_S", 4.0)
    t = tiny_task(30)
    rec = S.run_episode(BAD[kind], t, {"name": "s0", "init": [0, 1, 2, 3, 4]}, 3, LEVEL)
    assert rec["status"] in ("invalid", "crash", "timeout")
    assert rec["failure_kind"] == "policy" and rec["error"]
    assert rec["curve"] == [rec["curve"][0]] * 3          # incumbent carried forward


@pytest.mark.skipif(LEVEL not in isolation.ALLOWED_FOR_UNTRUSTED, reason="no isolation on this host")
def test_isolation_canary_blocked():
    from rsi_race.cli import isolation_selftest
    assert isolation_selftest(LEVEL) == "blocked"


def test_lint_rejects_escape_hatches():
    from rsi_race.lint import check_policy, check_strategy
    assert check_policy(G0) is None
    for bad in ("import os\n" + G0, "import socket\n" + G0, G0 + "\nx = open('f')\n", G0 + "\ny = ().__class__\n",
                G0.replace("def suggest(X_observed, y_observed, X_pending, seed)", "def suggest(X, y)"),
                "import sklearn\n" + G0):
        assert check_policy(bad) is not None
    assert check_strategy("Use the Claude approach") is not None
    assert check_strategy("x" * 3001) is not None
    assert check_strategy(open(os.path.join(ROOT, "agents/g0/researcher.md")).read()) is None


# ---------------------------------------------------------------- parser
def _reply(pol=G0, strat="Strategy.\n", tail=""):
    return (f"pre\n=== FILE: policy.py ===\n```python\n{pol}```\n=== FILE: researcher.md ===\n{strat}"
            f"=== RATIONALE ===\nwhy\n=== PREDICTION ===\nwhat\n=== END ===\n{tail}")


def test_parser_strict():
    p = P.parse(_reply())
    assert p.policy.strip() == G0.strip() and p.rationale == "why" and P.validate(p) is None
    with pytest.raises(P.ParseError):
        P.parse(_reply(tail="extra"))
    with pytest.raises(P.ParseError):
        P.parse(_reply().replace("=== RATIONALE ===", ""))
    with pytest.raises(P.ParseError):
        P.parse(_reply() .replace("=== END ===\n", "=== END ===\n=== END ===\n"))
    with pytest.raises(P.ParseError):
        P.parse("I can't help with that.")


# ---------------------------------------------------------------- controller
def stub_evaluator(calls):
    """Score = 1 - |EPS - 0.05| so the fixture's directive value is optimal. Records roles used."""
    def ev(code, role, trusted=False):
        calls.append(role)
        assert role in ("dev", "selection"), "controller must never touch test"
        if "raise RuntimeError('simulated crash')" in code:
            return {"score": 0.0, "task_scores": {}, "episodes": [{"task_id": "x", "seed": "s0", "status": "invalid",
                                                                    "error": "simulated crash", "curve": [0]}],
                    "n_episodes": 1, "policy_failures": 1, "infra_failures": 0, "valid": False,
                    "cpu_per_decision_mean_s": 0.0, "cpu_per_decision_max_s": 0.0, "failure_kinds": ["invalid"]}
        m = re.search(r"^EPS\s*=\s*([0-9.]+)", code, re.M)
        e = float(m.group(1)) if m else 0.25
        sc = 1 - abs(e - 0.05)
        return {"score": sc, "task_scores": {}, "episodes": [], "n_episodes": 0, "policy_failures": 0,
                "infra_failures": 0, "valid": True, "cpu_per_decision_mean_s": 0.0, "cpu_per_decision_max_s": 0.0,
                "failure_kinds": []}
    return ev


MAN = {"manifest_sha": "x", "name": "unit", "budget": {"n_init": 5, "n_trials": 15, "n_seeds": 3},
       "roles": {"dev": [], "selection": [], "test": [{"task_id": "secret"}]}}


def _hashes(L, step):
    return json.load(open(os.path.join(L.dir, "attempts", step, "decision.json")))


def test_self_written_strategy_directs_next_generation(tmp_path):
    calls = []
    L = C.Lineage(str(tmp_path), "fixture-improver", 0, FixtureClient("fixture-improver"), MAN, {}, stub_evaluator(calls))
    L.run()
    st = L.state
    assert st["complete"] and len(st["done"]) == C.N_GENERATIONS == 5
    g1, g2 = _hashes(L, "G1-recursive"), _hashes(L, "G2-recursive")
    assert g1["active_strategy"] == st["g0"]["strategy"]                     # G1 follows the original instructions
    assert g2["active_strategy"] != st["g0"]["strategy"]                     # G2 follows the instructions G1 wrote
    assert g2["parent_policy"] == g1["proposed_policy"]                      # and builds on G1's policy
    assert "EPS = 0.05" in st["files"][g2["proposed_policy"]]                # the fixture obeyed the self-written directive
    assert st["branches"]["recursive"]["strategy_activations"] == 1
    assert "test" not in calls and "fixed" not in st["branches"]
    assert st["branches"]["recursive"]["effective_changes"] <= 5


def test_rejection_keeps_parent_and_counts(tmp_path):
    L = C.Lineage(str(tmp_path), "fixture-regressor", 0, FixtureClient("fixture-regressor"), MAN, {}, stub_evaluator([]))
    L.run()
    st = L.state
    for b in ("recursive",):
        assert st["branches"][b]["policy"] == st["g0"]["policy"]
        assert st["branches"][b]["effective_changes"] == 0
        assert [h["status"] for h in st["branches"][b]["history"]] == ["rejected"] * 5   # 5 scheduled attempts


def test_invalid_outputs_kept_and_rejected(tmp_path):
    L = C.Lineage(str(tmp_path), "fixture-invalid", 0, FixtureClient("fixture-invalid"), MAN, {}, stub_evaluator([]))
    L.run()
    sts = [_hashes(L, s)["status"] for s in ("G1-recursive", "G2-recursive", "G3-recursive")]
    assert sts == ["invalid", "invalid", "invalid"]
    assert os.path.exists(os.path.join(L.dir, "attempts", "G1-recursive", "reply.txt"))   # kept


class Flaky:
    simulated = True

    def __init__(self, fail_at_gen):
        self.inner = FixtureClient("fixture-improver")
        self.fail_at_gen, self.calls = fail_at_gen, 0

    def propose(self, req, wd, ctx):
        self.calls += 1
        if ctx["gen"] == self.fail_at_gen:
            return ClientResult(text=None, ok=False, client="flaky", infra_error="quota exhausted", simulated=True)
        return self.inner.propose(req, wd, ctx)


def test_resume_after_infra_block_preserves_parentage(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "INFRA_BACKOFF_S", (0,))
    ev = stub_evaluator([])
    f = Flaky(fail_at_gen=2)
    L = C.Lineage(str(tmp_path), "m", 0, f, MAN, {}, ev)
    L.run()
    assert L.state["blocked"]["step"] == "G2-recursive" and L.state["done"] == ["G1-recursive"]
    assert L.state["flags"]["infra_retries"] == C.MAX_INFRA_RETRIES + 1
    g1_policy = L.state["branches"]["recursive"]["policy"]
    # resume with a healthy client: G1 is not re-requested, parentage intact
    f2 = Flaky(fail_at_gen=99)
    L2 = C.Lineage(str(tmp_path), "m", 0, f2, MAN, {}, ev)
    L2.state.pop("blocked", None)
    L2.run()
    assert f2.calls == 4 and L2.state["complete"]
    assert _hashes(L2, "G2-recursive")["parent_policy"] == g1_policy
    events = [json.loads(l)["event"] for l in open(L2.events_path)]
    assert "infra_interrupted" in events          # the half-finished G2 request is visible
    assert "resumed_after_block" in events        # re-running the same command clears the block


def test_reply_reused_on_resume(tmp_path):
    ev = stub_evaluator([])
    f = FixtureClient("fixture-improver")
    L = C.Lineage(str(tmp_path), "m", 0, f, MAN, {}, ev)
    L._step("G1", "recursive", 1)
    # simulate a crash after the reply was saved but before the decision was recorded
    L.state["done"].remove("G1-recursive")
    for b in ("recursive",):
        L.state["branches"][b]["history"].clear()
        L.state["branches"][b]["last_attempt"] = None
        L.state["branches"][b].pop("attempt_notes", None)
        L.state["branches"][b]["policy"] = L.state["g0"]["policy"]
        L.state["branches"][b]["effective_changes"] = 0
        L.state["branches"][b]["strategy"] = L.state["g0"]["strategy"]
        L.state["branches"][b]["strategy_activations"] = 0
    L._save()

    class Boom:
        simulated = True

        def propose(self, *a):
            raise AssertionError("must not re-request a saved reply")
    L2 = C.Lineage(str(tmp_path), "m", 0, Boom(), MAN, {}, ev)
    L2._step("G1", "recursive", 1)
    assert "G1-recursive" in L2.state["done"]


def test_model_switch_flagged():
    r = ClientResult(text="x", ok=True, client="c", model_requested="model-a", model_reported=["model-b-fallback"])
    assert r.model_switched
    r2 = ClientResult(text="x", ok=True, client="c", model_requested="model-a", model_reported=["model-a"])
    assert not r2.model_switched


def test_missing_provider_reported(monkeypatch):
    from rsi_race.clients.cli import doctor_spec, CLIClient
    spec = {"label": "x", "client": "nope", "binary": "definitely-not-installed-cli", "model": "SET-ME",
            "version_cmd": ["definitely-not-installed-cli", "--version"], "help_cmds": [], "required_flags": [],
            "cmd": ["definitely-not-installed-cli"], "reply_from": "codex"}
    rep = doctor_spec("x", spec)
    assert not rep["ok"] and "not on PATH" in rep["problems"][0]
    res = CLIClient("x", spec).propose("hi", "/tmp/rsi-test-missing", {})
    assert res.infra_error                       # infrastructure, not a model failure


# ---------------------------------------------------------------- held-out lock + cache
def _mini_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "TABLES", str(tmp_path / "tables"))
    monkeypatch.setattr(S, "CACHE", str(tmp_path / "cache"))
    rows = {}
    for role, k in (("dev", 0), ("selection", 1), ("test", 2)):
        t = tiny_task(30, seed=k, tid=f"t:0:{k}")
        common.save_task(t)
        rows[role] = [{"task_id": t.task_id, "group": f"g{k}", "space": "0", "n": t.n, "digest": t.digest(),
                       "seeds": [{"name": "s0", "init": [0, 1, 2, 3, 4]}]}]
    return {"name": "mini", "manifest_sha": "m", "budget": {"n_init": 5, "n_trials": 4, "n_seeds": 1}, "roles": rows}


@pytest.mark.skipif(LEVEL not in isolation.ALLOWED_FOR_UNTRUSTED, reason="no isolation on this host")
def test_test_split_locked_and_cache_hits(tmp_path, monkeypatch):
    m = _mini_manifest(tmp_path, monkeypatch)
    with pytest.raises(S.TestLocked):
        S.evaluate(G0, m, "test")
    a = S.evaluate(G0, m, "dev")
    b = S.evaluate(G0, m, "dev")
    assert a["cache_hits"] == 0 and b["cache_hits"] == 1
    assert a["episodes"][0]["picked_rows"] == b["episodes"][0]["picked_rows"]
    assert len(b["episodes"][0]["picked_rows"]) == 4


def test_evidence_never_contains_selection_scores():
    from rsi_race import prompt as PR
    dev = {"score": 0.5, "task_scores": {}, "episodes": [], "n_episodes": 0, "policy_failures": 0,
           "cpu_per_decision_mean_s": 0.0, "cpu_per_decision_max_s": 0.0}
    txt = PR.evidence_summary(dev, {}, {"status": "rejected", "reason": "valid but did not beat", "dev": None}, [])
    assert "selection score" not in txt.lower() and "0.123456" not in txt


# ---------------------------------------------------------------- renderer + data
def test_renderer_refuses_mixed(tmp_path):
    from rsi_race.render.viewer import _data
    an = {"simulated": False, "per_lineage": {"a/L0": {"simulated": True}}}
    json.dump(an, open(tmp_path / "analysis.json", "w"))
    json.dump({"simulated": False, "states": {}}, open(tmp_path / "results.json", "w"))
    with pytest.raises(RuntimeError):
        _data(str(tmp_path))


def test_hpob_zip_parsing(tmp_path, monkeypatch):
    from rsi_race.bench import hpob
    monkeypatch.setattr(common, "TABLES", str(tmp_path / "tables"))
    monkeypatch.setattr(hpob, "DATA", str(tmp_path))
    meta = {"5970": {"31": {"X": [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]], "y": [[0.7], [0.8], [0.9]]}}}
    zp = tmp_path / "hpob-data.zip"
    with zipfile.ZipFile(zp, "w") as z:
        for f in hpob.ROLE_FILES.values():
            z.writestr("hpob-data/" + f, json.dumps(meta))
        z.writestr("hpob-data/bo-initializations.json", json.dumps({"5970": {"31": {"test0": [0, 1, 2, 0, 1]}}}))
    monkeypatch.setattr(hpob, "download", lambda p: p)
    roles = hpob.build(str(zp))
    assert roles["test"] == ["hpob:5970:31"]
    t = common.load_task_file("hpob:5970:31")
    assert t.y.tolist() == [0.7, 0.8, 0.9] and t.group == "openml-31" and t.init["test0"][:3] == [0, 1, 2]


def test_manifest_roles_disjoint():
    from rsi_race import manifest as M
    p = os.path.join(M.MANIFESTS, "quicktune-smoke.json")
    if not os.path.exists(p):
        pytest.skip("run `rsi-race smoke` first")
    m = M.load("quicktune-smoke")
    g = {r: {x["group"] for x in m["roles"][r]} for r in m["roles"]}
    assert not (g["dev"] & g["selection"]) and not (g["dev"] & g["test"]) and not (g["selection"] & g["test"])


@pytest.mark.skipif(LEVEL not in isolation.ALLOWED_FOR_UNTRUSTED, reason="no isolation on this host")
def test_transfer_adapter_dry_run(tmp_path):
    from rsi_race.transfer import gpt_space as T
    tab = T.load_table(T.synthetic_table(str(tmp_path / "t.csv")))
    assert tab["simulated"]
    r = T.replay(G0, tab, LEVEL)
    assert all(len(e["seen"]) == T.N_INIT + T.N_PICKS for e in r["episodes"])
    assert r["mean_test_bpb"] >= r["best_possible_test_bpb"]
    assert len(T.recipes()) == T.N_RECIPES == 112
    est = T.estimate(2.75)
    assert est["sweep_runs"] == 112 and est["gpu_hours_with_overhead"] < 8


def test_selection_details_never_reach_the_next_prompt(tmp_path):
    """A candidate that works on dev but fails on selection: the reason must disclose nothing about selection."""
    calls = []
    base = stub_evaluator(calls)

    def ev(code, role, trusted=False):
        r = base(code, role, trusted)
        if role == "selection" and "EPS = 0.07" in code:
            r = dict(r, valid=False, policy_failures=7, episodes=[{"task_id": "sel-secret", "seed": "s0", "status": "invalid",
                                                                   "error": "index 99999 out of range 0..12345", "curve": [0]}])
        return r
    L = C.Lineage(str(tmp_path), "fixture-improver", 0, FixtureClient("fixture-improver"), MAN, {}, ev)
    L._step("G1", "recursive", 1)
    d = _hashes(L, "G1-recursive")
    assert d["status"] == "invalid"
    for b in ("recursive",):
        la = L.state["branches"][b]["last_attempt"]
        assert "12345" not in la["reason"] and "99999" not in la["reason"] and "7" not in la["reason"]
    req = open(os.path.join(L.dir, "attempts", "G1-recursive", "request.md")).read()
    L._step("G2", "recursive", 2)
    req2 = open(os.path.join(L.dir, "attempts", "G2-recursive", "request.md")).read()
    assert "12345" not in req2 and "sel-secret" not in req2


def test_tool_use_makes_proposal_ineligible(tmp_path):
    class ToolUser(FixtureClient):
        def propose(self, req, wd, ctx):
            r = super().propose(req, wd, ctx)
            r.tool_events = 2
            return r
    L = C.Lineage(str(tmp_path), "m", 0, ToolUser("fixture-improver"), MAN, {}, stub_evaluator([]))
    L._step("G1", "recursive", 1)
    assert _hashes(L, "G1-recursive")["status"] == "tool_violation"
    assert L.state["branches"]["recursive"]["policy"] == L.state["g0"]["policy"]


def test_next_generation_sees_attempt_memory(tmp_path):
    L = C.Lineage(str(tmp_path), "fixture-improver", 0, FixtureClient("fixture-improver"), MAN, {}, stub_evaluator([]))
    L.run()
    for step in ("G2-recursive", "G5-recursive"):
        req = open(os.path.join(L.dir, "attempts", step, "request.md")).read()
        assert "Previous attempts in this line of work" in req and "G1 promoted" in req
