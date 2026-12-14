"""Client layer (trusted). Turns one request text into one reply text plus provenance.

Every client returns a ClientResult. Provider authentication stays inside the vendor CLI;
nothing here reads API keys. The generated code is never executed by this layer.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ClientResult:
    text: str | None
    ok: bool
    client: str
    client_version: str = ""
    model_requested: str = ""
    model_reported: list = field(default_factory=list)   # model ids the client says it actually used
    effort: str = ""
    duration_s: float = 0.0
    exit_code: int | None = None
    usage: dict = field(default_factory=dict)
    tool_events: int = 0              # tool calls observed in the transcript (should be 0)
    tool_event_samples: list = field(default_factory=list)
    refusal: bool = False
    infra_error: str | None = None    # client crash, auth, quota, timeout: not a model failure
    stderr_tail: str = ""
    simulated: bool = False

    @property
    def model_switched(self) -> bool:
        rep = [m for m in self.model_reported if m]
        return bool(rep) and any(self.model_requested.lower() not in m.lower() and m.lower() not in
                                 self.model_requested.lower() for m in rep)


class Client:
    name = "base"
    simulated = False

    def propose(self, request: str, workdir: str, ctx: dict) -> ClientResult:  # pragma: no cover
        raise NotImplementedError
