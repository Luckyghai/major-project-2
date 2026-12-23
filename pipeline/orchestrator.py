"""End-to-end detection, retrieval, RCA, safety gating, execution, and verification loop."""

from __future__ import annotations

import pathlib
import time

from detection.features import count_matrix, sandbox_windows
from healing.executor import ACTIONS, execute
from healing.safety import decide
from healing.verify import verify
from parsing.drain_parser import parse
from rca.context import build_context
from rca.llm import Escalate, run_llm
from retrieval.retrieve import retrieve as default_retrieve
from sandbox.collect import collect


def ask_human(res) -> bool:
    """Prompt an operator on the console to approve a medium-risk fix action."""
    summary = ", ".join(f"{a.action_id}:{a.target}" for a in res.fix_actions)
    ans = input(f"Approve proposed actions [{summary}]? (y/n): ").strip().lower()
    return ans in ("y", "yes")


def escalate(ctx: dict, res, reason: str, report_dir: str = "reports") -> str:
    """Write an escalation Markdown report for the on-call engineer."""
    out_dir = pathlib.Path(report_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{ctx['incident_id']}.md"
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# {ctx['incident_id']}\n\nReason: {reason}\n\n")
        f.write(
            "Top templates:\n"
            + "\n".join("- " + x["template"] for x in ctx.get("top_templates", []))
        )
        if res:
            f.write(
                "\n\nHypotheses:\n"
                + "\n".join(
                    f"- {h.category} ({h.confidence:.2f}): {h.explanation}"
                    for h in res.hypotheses
                )
            )
    return "escalated"


def handle_window(
    win,
    M,
    det,
    baseline: dict[int, float],
    cfg: dict,
    policy: dict,
    state: dict,
    kb=None,
    dry: bool = False,
) -> tuple[str, dict]:
    """Process one parsed sandbox window through all pipeline stages."""
    t: dict[str, float] = {}
    s = float(det.score(M)[-1])
    if s <= det.thr:
        state["consecutive_anomalies"] = 0
        return "monitoring", t

    need_consec = cfg.get("detection", {}).get("consecutive_windows", 1)
    state["consecutive_anomalies"] = state.get("consecutive_anomalies", 0) + 1
    if state["consecutive_anomalies"] < need_consec:
        return "monitoring", t

    t["detected"] = time.perf_counter()
    ctx = build_context(win, baseline, cfg["context"], "INC-%d" % int(time.time()), s)
    hits = (
        kb.retrieve(ctx, cfg["retrieval"]["k"])
        if kb is not None
        else default_retrieve(ctx, cfg["retrieval"]["k"])
    )

    try:
        res = run_llm(ctx, hits, {**cfg["llm"], "seed": cfg["seed"]})
    except Escalate as exc:
        return escalate(ctx, None, str(exc)), t
    t["diagnosed"] = time.perf_counter()

    d = decide(res, policy, state)
    if d.kind == "approve" and not ask_human(res):
        d.kind = "escalate"
        d.reason = "operator declined approval"
    if d.kind not in ("allow", "approve"):
        return escalate(ctx, res, d.reason), t

    if any(a.action_id not in ACTIONS for a in d.actions):
        return escalate(ctx, res, "action requires manual execution"), t

    execute(d.actions, dry=dry)
    state["actions_done"] = state.get("actions_done", 0) + len(d.actions)
    state["last_action_ts"] = time.time()

    if verify():
        t["recovered"] = time.perf_counter()
        if kb is not None:
            kb.add_verified(ctx, res)
        return "recovered", t
    return escalate(ctx, res, "verification failed"), t


def monitor_loop(
    miner,
    det,
    baseline: dict[int, float],
    cfg: dict,
    policy: dict,
    kb=None,
    poll_seconds: int = 5,
) -> tuple[str, dict]:
    """Poll sandbox logs periodically and stop after handling the first incident."""
    state = {"actions_done": 0, "last_action_ts": 0.0, "consecutive_anomalies": 0}
    win_sec = cfg["windows"]["sandbox_seconds"]
    while True:
        rows = collect(since="1m")
        if rows:
            df = sandbox_windows(parse(rows, miner), seconds=win_sec)
            if not df.empty:
                latest_win = df["win"].iloc[-1]
                win = df[df["win"] == latest_win]
                M = count_matrix(win, vocab=det.cols)
                status, timings = handle_window(win, M, det, baseline, cfg, policy, state, kb=kb)
                if status != "monitoring":
                    return status, timings
        time.sleep(poll_seconds)
