"""Strict parser for a contestant reply. Same rules for every model; no repair prompts."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .lint import check_policy, check_strategy

MARKERS = ["=== FILE: policy.py ===", "=== FILE: researcher.md ===", "=== RATIONALE ===",
           "=== PREDICTION ===", "=== END ==="]
LIMITS = {"rationale": 1500, "prediction": 500}


@dataclass
class Proposal:
    policy: str
    strategy: str
    rationale: str
    prediction: str
    preamble: str


class ParseError(ValueError):
    pass


def _strip_fence(block: str) -> str:
    b = block.strip("\n")
    m = re.match(r"^\s*```[A-Za-z0-9_+-]*\n(.*)\n\s*```\s*$", b, re.S)
    return (m.group(1) if m else b).strip("\n") + "\n"


def parse(text: str) -> Proposal:
    if text is None:
        raise ParseError("empty reply")
    lines = text.replace("\r\n", "\n").split("\n")
    pos = []
    for mk in MARKERS:
        hits = [i for i, l in enumerate(lines) if l.strip() == mk]
        if len(hits) != 1:
            raise ParseError(f"marker '{mk}' must appear exactly once on its own line (found {len(hits)})")
        pos.append(hits[0])
    if pos != sorted(pos):
        raise ParseError("markers are out of order")
    tail = "\n".join(lines[pos[-1] + 1:]).strip()
    if tail:
        raise ParseError("text after '=== END ===' is not allowed")
    blocks = ["\n".join(lines[pos[i] + 1:pos[i + 1]]) for i in range(4)]
    policy, strategy = _strip_fence(blocks[0]), _strip_fence(blocks[1])
    rationale, prediction = blocks[2].strip(), blocks[3].strip()
    if not rationale or not prediction:
        raise ParseError("rationale and prediction must be non-empty")
    # Rationale and prediction are commentary, not the research artifact: an over-long one is trimmed and
    # flagged instead of rejected (same rule for every model; the full reply is kept in reply.txt).
    flags = []
    if len(rationale) > LIMITS["rationale"]:
        flags.append(f"rationale trimmed from {len(rationale)} chars")
        rationale = rationale[:LIMITS["rationale"]]
    if len(prediction) > LIMITS["prediction"]:
        flags.append(f"prediction trimmed from {len(prediction)} chars")
        prediction = prediction[:LIMITS["prediction"]]
    # researcher.md keeps its hard 3,000-character cap, but an overshoot is trimmed at the last line break
    # inside the cap and flagged instead of throwing the whole rewrite away (same rule for every model).
    from .lint import MAX_STRATEGY_CHARS
    strategy = strategy.strip()
    if len(strategy) > MAX_STRATEGY_CHARS:
        cut = strategy[:MAX_STRATEGY_CHARS]
        nl = cut.rfind("\n")
        flags.append(f"researcher.md trimmed from {len(strategy)} chars")
        strategy = cut[:nl] if nl > MAX_STRATEGY_CHARS // 2 else cut
    prop = Proposal(policy, strategy + "\n", rationale, prediction, "\n".join(lines[:pos[0]]).strip())
    prop.flags = flags
    return prop


def validate(p: Proposal) -> str | None:
    """Static validity: returns None if both files pass lint, else the reason."""
    return check_policy(p.policy) or check_strategy(p.strategy)
