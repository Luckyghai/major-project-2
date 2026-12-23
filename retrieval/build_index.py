"""CLI script to build and save the FAISS index from data/kb/kb.jsonl."""

from __future__ import annotations

from pipeline.config import load_config, set_seed
from retrieval.retrieve import KnowledgeBase


def main() -> None:
    cfg = load_config()
    set_seed(cfg["seed"])
    kb = KnowledgeBase(model_name=cfg["retrieval"]["model"])
    idx = kb.build_index(save=True)
    if idx is None:
        print("No records found in data/kb/kb.jsonl; add KB records before indexing.")
        return
    print(f"Built FAISS index with {len(kb.docs)} KB records -> {kb.index_path}")


if __name__ == "__main__":
    main()
