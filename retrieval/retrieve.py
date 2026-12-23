"""Embedding and FAISS retrieval for past incident runbooks."""

from __future__ import annotations

import json
import os
import pathlib
from typing import Any

# Prevent macOS ARM64 libomp double-init segfault when combining PyTorch and faiss-cpu.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


def doc_text(d: dict[str, Any]) -> str:
    """Format a KB record into searchable embedding text."""
    return d["title"] + ". " + " ; ".join(d.get("symptoms", []) + d.get("key_templates", []))


def query_text(ctx: dict[str, Any]) -> str:
    """Format an incident context bundle into a template query string."""
    return " ; ".join(t["template"] for t in ctx.get("top_templates", []))


class KnowledgeBase:
    """Lazy-loaded FAISS inner-product index over data/kb/kb.jsonl."""

    def __init__(
        self,
        kb_path: str | pathlib.Path = "data/kb/kb.jsonl",
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        index_path: str | pathlib.Path = "data/kb/kb.faiss",
    ):
        self.kb_path = pathlib.Path(kb_path)
        self.model_name = model_name
        self.index_path = pathlib.Path(index_path)
        self._model = None
        self.docs: list[dict[str, Any]] = []
        self.index = None

    def _get_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError(
                    "sentence-transformers is required; run `pip install sentence-transformers`."
                ) from exc
            try:
                self._model = SentenceTransformer(
                    self.model_name, device="cpu", local_files_only=True
                )
            except Exception:
                self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    def _get_faiss(self):
        try:
            import faiss
        except ImportError as exc:
            raise ImportError("faiss-cpu is required; run `pip install faiss-cpu`.") from exc
        return faiss

    def load_docs(self) -> list[dict[str, Any]]:
        if not self.kb_path.exists():
            self.docs = []
            return self.docs
        with open(self.kb_path, encoding="utf-8") as f:
            self.docs = [json.loads(line) for line in f if line.strip()]
        return self.docs

    def build_index(self, save: bool = False):
        self.load_docs()
        if not self.docs:
            self.index = None
            return None
        model = self._get_model()
        faiss = self._get_faiss()
        embeddings = model.encode(
            [doc_text(d) for d in self.docs], normalize_embeddings=True
        ).astype("float32")
        idx = faiss.IndexFlatIP(embeddings.shape[1])
        idx.add(embeddings)
        self.index = idx
        if save:
            self.index_path.parent.mkdir(parents=True, exist_ok=True)
            faiss.write_index(idx, str(self.index_path))
        return idx

    def ensure_loaded(self) -> None:
        if self.index is not None:
            return
        faiss = self._get_faiss()
        self.load_docs()
        if self.index_path.exists() and self.docs:
            self.index = faiss.read_index(str(self.index_path))
        else:
            self.build_index(save=False)

    def retrieve(self, ctx: dict[str, Any], k: int = 3) -> list[tuple[dict[str, Any], float]]:
        self.ensure_loaded()
        if self.index is None or not self.docs:
            return []
        q = self._get_model().encode(
            [query_text(ctx)], normalize_embeddings=True
        ).astype("float32")
        top_k = min(k, len(self.docs))
        scores, ids = self.index.search(q, top_k)
        return [
            (self.docs[int(i)], float(s))
            for i, s in zip(ids[0], scores[0])
            if 0 <= int(i) < len(self.docs)
        ]

    def add_verified(self, ctx: dict[str, Any], res) -> dict[str, Any]:
        """Append a newly verified incident diagnosis to kb.jsonl and rebuild the index."""
        self.load_docs()
        top = res.hypotheses[0]
        record = {
            "kb_id": f"KB-{len(self.docs) + 1:03d}",
            "title": f"Verified fix for {top.category} ({ctx['incident_id']})",
            "symptoms": [e["text"][:120] for e in ctx.get("evidence_lines", [])[:3]],
            "key_templates": [t["template"] for t in ctx.get("top_templates", [])[:3]],
            "root_cause_category": top.category,
            "root_cause": top.explanation,
            "fix_steps": [f"{a.action_id}:{a.target}" for a in res.fix_actions],
            "source": "verified_fix",
        }
        self.kb_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.kb_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        self.build_index(save=self.index_path.exists())
        return record


_DEFAULT_KB: KnowledgeBase | None = None


def retrieve(ctx: dict[str, Any], k: int = 3) -> list[tuple[dict[str, Any], float]]:
    """Retrieve top-k KB matches using the default KnowledgeBase."""
    global _DEFAULT_KB
    if _DEFAULT_KB is None:
        _DEFAULT_KB = KnowledgeBase()
    return _DEFAULT_KB.retrieve(ctx, k=k)
