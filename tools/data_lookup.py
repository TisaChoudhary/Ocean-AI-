"""Structured Data Lookup Tool for approved CSV and JSON datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from config import SAMPLE_DATA_DIR
from tools.base import ToolDefinition


def _resolve_approved_dataset(
    requested_name: Optional[str], approved_paths: List[str]
) -> Optional[Path]:
    resolved: List[Path] = []
    for raw in approved_paths:
        p = Path(raw)
        if not p.is_absolute():
            candidate = SAMPLE_DATA_DIR / raw
            if candidate.exists():
                p = candidate
        if p.exists() and p.is_file() and p.suffix.lower() in {".csv", ".json"}:
            resolved.append(p)

    if not resolved:
        return None
    if not requested_name:
        return resolved[0]
    req_lower = Path(requested_name).name.lower()
    for p in resolved:
        if p.name.lower() == req_lower or req_lower in p.name.lower():
            return p
    return None


def _load_dataframe(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, dtype=str).fillna("")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return pd.DataFrame(raw).fillna("")
    if isinstance(raw, dict):
        return pd.DataFrame([raw]).fillna("")
    raise ValueError("JSON dataset must be a list of objects or an object.")


def execute_data_lookup(
    args: Dict[str, Any], context: Dict[str, Any]
) -> Dict[str, Any]:
    approved_paths: List[str] = list(context.get("dataset_paths", []))
    if not approved_paths:
        return {
            "ok": False,
            "error": "No approved CSV/JSON datasets are attached to this agent.",
        }

    dataset_name = args.get("dataset")
    target_path = _resolve_approved_dataset(dataset_name, approved_paths)
    if target_path is None:
        return {
            "ok": False,
            "error": f"Dataset '{dataset_name}' is not in the agent's approved datasets.",
        }

    try:
        df = _load_dataframe(target_path)
    except Exception as exc:
        return {"ok": False, "error": f"Failed to load dataset '{target_path.name}': {exc}"}

    filters: Dict[str, Any] = args.get("filters") or {}
    search_text = str(args.get("search_text", "")).strip().lower()
    limit = max(1, min(50, int(args.get("limit", 20))))

    filtered = df.copy()
    for col, val in filters.items():
        if col not in filtered.columns:
            return {
                "ok": False,
                "error": f"Unknown column '{col}'. Available columns: {list(filtered.columns)}",
            }
        val_str = str(val).strip().lower()
        filtered = filtered[
            filtered[col].astype(str).str.lower() == val_str
        ]

    if search_text:
        mask = filtered.apply(
            lambda row: any(search_text in str(cell).lower() for cell in row), axis=1
        )
        filtered = filtered[mask]

    aggregate = args.get("aggregate")
    agg_result: Dict[str, Any] = {}
    if isinstance(aggregate, dict) and aggregate:
        metric_col = aggregate.get("column")
        op = str(aggregate.get("op", "sum")).lower()
        group_by = aggregate.get("group_by")

        if metric_col and metric_col not in filtered.columns:
            return {
                "ok": False,
                "error": f"Aggregate column '{metric_col}' not found in {list(filtered.columns)}.",
            }

        if op == "count" and not metric_col:
            if group_by and group_by in filtered.columns:
                agg_result = filtered.groupby(group_by).size().to_dict()
            else:
                agg_result = {"count": int(len(filtered))}
        elif metric_col:
            numeric_series = pd.to_numeric(filtered[metric_col], errors="coerce")
            work = filtered.assign(_num=numeric_series).dropna(subset=["_num"])
            if group_by:
                if group_by not in work.columns:
                    return {"ok": False, "error": f"Unknown group_by column '{group_by}'."}
                grouped = work.groupby(group_by)["_num"]
                if op == "sum":
                    res = grouped.sum()
                elif op in {"avg", "mean"}:
                    res = grouped.mean()
                elif op == "min":
                    res = grouped.min()
                elif op == "max":
                    res = grouped.max()
                elif op == "count":
                    res = grouped.count()
                else:
                    return {"ok": False, "error": f"Unsupported aggregation op '{op}'."}
                agg_result = {str(k): round(float(v), 4) for k, v in res.to_dict().items()}
            else:
                if len(work) == 0:
                    agg_result = {op: 0}
                elif op == "sum":
                    agg_result = {"sum": round(float(work["_num"].sum()), 4)}
                elif op in {"avg", "mean"}:
                    agg_result = {"avg": round(float(work["_num"].mean()), 4)}
                elif op == "min":
                    agg_result = {"min": round(float(work["_num"].min()), 4)}
                elif op == "max":
                    agg_result = {"max": round(float(work["_num"].max()), 4)}
                elif op == "count":
                    agg_result = {"count": int(work["_num"].count())}
                else:
                    return {"ok": False, "error": f"Unsupported aggregation op '{op}'."}

    records = filtered.head(limit).to_dict(orient="records")
    return {
        "ok": True,
        "dataset": target_path.name,
        "columns": list(df.columns),
        "total_matched": int(len(filtered)),
        "records": records,
        "aggregation": agg_result,
    }


from typing import Optional  # keep import clean

DATA_LOOKUP_TOOL = ToolDefinition(
    name="data_lookup",
    description="Queries and aggregates approved CSV/JSON datasets by exact filters, text search, or group-by metrics.",
    category="data",
    requires_context=True,
    input_schema={
        "type": "object",
        "properties": {
            "dataset": {"type": "string", "description": "Optional approved dataset filename (e.g. 'orders.csv')"},
            "filters": {"type": "object", "description": "Exact column-value filters, e.g. {'order_id': 'ORD-1001'}"},
            "search_text": {"type": "string", "description": "Case-insensitive text match across columns"},
            "aggregate": {
                "type": "object",
                "description": "Optional aggregation {'column': 'revenue', 'op': 'sum|avg|min|max|count', 'group_by': 'region'}",
            },
            "limit": {"type": "integer", "default": 20},
        },
    },
    output_schema={
        "type": "object",
        "properties": {
            "ok": {"type": "boolean"},
            "dataset": {"type": "string"},
            "total_matched": {"type": "integer"},
            "records": {"type": "array"},
            "aggregation": {"type": "object"},
        },
    },
    execute_fn=execute_data_lookup,
    sample_args={"filters": {"order_id": "ORD-1001"}},
)
