"""Policy-based safety gate evaluating LLM fix proposals before execution."""

from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class Decision:
    kind: str  # allow | approve | deny | escalate
    reason: str = ""
    actions: list = field(default_factory=list)


def decide(result, policy: dict, state: dict) -> Decision:
    """Evaluate RCAResult against policy confidence, budget, cooldown, and target allowlist."""
    if not result.hypotheses:
        return Decision("escalate", "no hypotheses proposed")

    top = result.hypotheses[0]
    if top.confidence < policy["min_confidence"]:
        return Decision("escalate", "confidence %.2f below threshold" % top.confidence)

    acts = [a for a in result.fix_actions if a.action_id != "none"]
    if not acts:
        return Decision("escalate", "no action proposed")

    if state.get("actions_done", 0) + len(acts) > policy["max_actions"]:
        return Decision("escalate", "action budget used up")

    if time.time() - state.get("last_action_ts", 0) < policy["cooldown_seconds"]:
        return Decision("escalate", "cooldown active")

    needs_approval = False
    for a in acts:
        spec = policy["actions"].get(a.action_id)
        if spec is None or a.target not in spec["targets"]:
            return Decision("deny", "not allowed: %s on %s" % (a.action_id, a.target))
        needs_approval = needs_approval or not spec["auto"]

    return Decision("approve" if needs_approval else "allow", "ok", acts)
