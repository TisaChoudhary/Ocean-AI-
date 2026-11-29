"""Knowledge Base Search Tool over approved policy/reference documents."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List

from config import SAMPLE_DATA_DIR
from tools.base import ToolDefinition


def _load_knowledge_chunks(sources: List[str]) -> List[Dict[str, str]]:
    chunks: List[Dict[str, str]] = []
    for src in sources:
        p = Path(src)
        if not p.is_absolute():
            candidate = SAMPLE_DATA_DIR / src
            if candidate.exists():
                p = candidate
        if p.exists() and p.is_file():
            text = p.read_text(encoding="utf-8", errors="ignore")
            label = p.name
        else:
            # Allow inline text knowledge snippets registered in spec
            if len(src) > 30 and "\n" in src or " " in src:
                text = src
                label = "inline_knowledge"
            else:
                continue

        sections = re.split(r"\n(?=##?\s)", text)
        for sec in sections:
            cleaned = sec.strip()
            if cleaned:
                chunks.append({"source": label, "content": cleaned})
    return chunks


def execute_knowledge_search(
    args: Dict[str, Any], context: Dict[str, Any]
) -> Dict[str, Any]:
    query = str(args.get("query", "")).strip()
    top_k = max(1, min(8, int(args.get("top_k", 3))))
    if not query:
        return {"ok": False, "error": "Missing required 'query' argument."}

    sources: List[str] = list(context.get("knowledge_sources", []))
    if not sources:
        return {
            "ok": False,
            "error": "No knowledge sources configured for this agent.",
            "matches": [],
        }

    chunks = _load_knowledge_chunks(sources)
    if not chunks:
        return {
            "ok": False,
            "error": "Configured knowledge sources could not be read or were empty.",
            "matches": [],
        }

    tokens = [t for t in re.findall(r"[a-z0-9]+", query.lower()) if len(t) > 2]
    scored = []
    for ch in chunks:
        c_lower = ch["content"].lower()
        hits = sum(c_lower.count(tok) for tok in tokens)
        if any(tok in c_lower for tok in tokens) or not tokens:
            scored.append((hits, ch))

    scored.sort(key=lambda x: x[0], reverse=True)
    matches = [
        {"source": item["source"], "relevance_hits": score, "snippet": item["content"]}
        for score, item in scored[:top_k]
        if score > 0
    ]

    if not matches:
        # Fallback: return first chunk summary so caller sees what docs exist
        return {
            "ok": True,
            "query": query,
            "matches": [],
            "note": "No exact keyword matches found in configured knowledge sources.",
        }

    return {"ok": True, "query": query, "matches": matches}


KNOWLEDGE_SEARCH_TOOL = ToolDefinition(
    name="knowledge_search",
    description="Searches approved knowledge documents, policies, and glossaries for relevant rules and definitions.",
    category="retrieval",
    requires_context=True,
    input_schema={
        "type": "object",
        "required": ["query"],
        "properties": {
            "query": {"type": "string", "description": "Search topic or keywords (e.g. 'return window refund limit')"},
            "top_k": {"type": "integer", "default": 3, "description": "Maximum matching snippets"},
        },
    },
    output_schema={
        "type": "object",
        "properties": {
            "ok": {"type": "boolean"},
            "query": {"type": "string"},
            "matches": {"type": "array"},
        },
    },
    execute_fn=execute_knowledge_search,
    sample_args={"query": "refund limit return window", "top_k": 2},
)
