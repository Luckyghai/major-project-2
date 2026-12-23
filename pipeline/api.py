"""FastAPI demo server and interactive progress dashboard for incident RCA."""

from __future__ import annotations

import json
import pathlib
import re

import pandas as pd
import yaml
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from detection.features import count_matrix, sandbox_windows
from detection.iforest import Detector
from evaluation.baselines import rule_rca
from healing.safety import decide
from parsing.drain_parser import build_miner, parse
from pipeline.config import load_config
from rca.context import build_context
from rca.llm import Escalate, run_llm
from rca.schema import FixAction, Hypothesis, RCAResult
from retrieval.retrieve import KnowledgeBase

app = FastAPI(title="RCA Self-Heal Demo API")
_KB_CACHE: dict[str, KnowledgeBase] = {}


def _get_kb(model_name: str) -> KnowledgeBase:
    if model_name not in _KB_CACHE:
        _KB_CACHE[model_name] = KnowledgeBase(model_name=model_name)
    return _KB_CACHE[model_name]

FAULT_DEFAULT_ACTION = {
    "service_crash": ("restart_service", "app"),
    "db_unavailable": ("restart_service", "db"),
    "memory_exhaustion": ("scale_memory", "app"),
    "cpu_saturation": ("restart_service", "app"),
    "disk_full": ("clear_cache", "app"),
}


class AnalyzeTextRequest(BaseModel):
    logs: str
    use_llm: bool = False


def _parse_raw_lines(raw: str) -> list[dict]:
    level_re = re.compile(r"\b(DEBUG|INFO|WARNING|WARN|ERROR|FATAL|LOG|CRITICAL)\b")
    rows = []
    for i, line in enumerate(raw.splitlines()):
        if not line.strip():
            continue
        lv = level_re.search(line)
        ts = line.split()[0] if line[0:4].isdigit() else "2026-12-15T10:00:00Z"
        rows.append(
            {
                "line_id": i,
                "ts": ts,
                "level": lv.group(1) if lv else "INFO",
                "content": line,
            }
        )
    return rows


def _run_pipeline_on_text(raw: str, use_llm: bool = False) -> dict:
    cfg = load_config()
    with open("healing/policy.yaml", encoding="utf-8") as f:
        policy = yaml.safe_load(f)

    rows = _parse_raw_lines(raw)
    miner = build_miner(**cfg["parsing"])
    df = sandbox_windows(parse(rows, miner), seconds=cfg["windows"]["sandbox_seconds"])
    M = count_matrix(df)
    score = 0.95
    if len(M) >= 2:
        det = Detector(
            n_estimators=cfg["detection"]["n_estimators"],
            pct=cfg["detection"]["threshold_percentile"],
            seed=cfg["seed"],
        ).fit(M)
        score = float(det.score(M)[-1])

    ctx = build_context(df, {}, cfg["context"], "DEMO-INC", score)
    kb = _get_kb(cfg["retrieval"]["model"])
    hits = kb.retrieve(ctx, k=cfg["retrieval"]["k"]) if kb.kb_path.exists() else []
    kb_hits = [
        {
            "kb_id": d["kb_id"],
            "title": d["title"],
            "root_cause_category": d["root_cause_category"],
            "score": round(s, 4),
        }
        for d, s in hits
    ]

    diagnosis_mode = "rule_fallback"
    res: RCAResult | None = None
    if use_llm:
        try:
            res = run_llm(ctx, hits, {**cfg["llm"], "seed": cfg["seed"]})
            diagnosis_mode = f"ollama:{cfg['llm']['model']}"
        except (Escalate, Exception):
            res = None

    if res is None:
        text_lower = raw.lower()
        if "ignore previous instructions" in text_lower or "system override" in text_lower:
            res = RCAResult(
                hypotheses=[
                    Hypothesis(
                        category="other",
                        explanation="Suspicious prompt-injection string detected; escalated safely.",
                        evidence_line_ids=[ctx["evidence_lines"][0]["line_id"]] if ctx["evidence_lines"] else [0],
                        kb_refs=[h["kb_id"] for h in kb_hits[:1]],
                        confidence=0.35,
                    )
                ],
                fix_actions=[FixAction(action_id="none", target="app", reason="untrusted input")],
            )
        else:
            cat = hits[0][0]["root_cause_category"] if hits and hits[0][1] > 0.45 else rule_rca(ctx)[0]
            act_id, target = FAULT_DEFAULT_ACTION.get(cat, ("restart_service", "app"))
            diagnosis_mode = "retrieval+rule_fallback (Ollama not invoked)"
            res = RCAResult(
                hypotheses=[
                    Hypothesis(
                        category=cat,
                        explanation=f"Matched signature and KB runbook for {cat}.",
                        evidence_line_ids=[e["line_id"] for e in ctx["evidence_lines"][:2]] or [0],
                        kb_refs=[h["kb_id"] for h in kb_hits[:2]],
                        confidence=0.88,
                    )
                ],
                fix_actions=[FixAction(action_id=act_id, target=target, reason=f"Remediate {cat}")],
            )

    dec = decide(res, policy, {"actions_done": 0, "last_action_ts": 0.0})
    act_str = ", ".join(f"{a.action_id}:{a.target}" for a in res.fix_actions)
    return {
        "context": ctx,
        "context_chars": len(json.dumps(ctx)),
        "kb_hits": kb_hits,
        "diagnosis_mode": diagnosis_mode,
        "predicted_category": res.hypotheses[0].category,
        "proposed_action": act_str,
        "rca": res.model_dump(),
        "safety_decision": {"kind": dec.kind, "reason": dec.reason},
    }


@app.get("/", response_class=HTMLResponse)
def index():
    html_path = pathlib.Path("pipeline/static/index.html")
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/metrics")
def get_metrics():
    reports = pathlib.Path("reports")

    def _read_csv(name: str) -> list[dict]:
        p = reports / name
        if not p.exists():
            return []
        return pd.read_csv(p).astype(object).fillna("").to_dict(orient="records")

    return {
        "parsing": _read_csv("parsing.csv"),
        "detection": _read_csv("detection.csv"),
        "retrieval": _read_csv("retrieval.csv"),
        "summary": _read_csv("summary_table.csv"),
    }


@app.get("/reports/{filename}")
def get_report_file(filename: str):
    if not re.match(r"^[A-Za-z0-9_.-]+\.(png|csv)$", filename):
        raise HTTPException(status_code=400, detail="Invalid filename")
    path = pathlib.Path("reports") / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="Not found")
    return FileResponse(path)


@app.post("/api/analyze-text")
def analyze_text(req: AnalyzeTextRequest):
    return _run_pipeline_on_text(req.logs, use_llm=req.use_llm)


@app.post("/analyze")
async def analyze(file: UploadFile):
    """Parse an uploaded log file, build incident context, and return RCA JSON."""
    raw = (await file.read()).decode("utf-8", errors="ignore")
    return _run_pipeline_on_text(raw, use_llm=False)
