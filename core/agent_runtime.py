"""Module 3 (Runtime): Reusable Agent Runtime with Tool Execution & Safety Guards."""

from __future__ import annotations

import json
import re
import time
from typing import Any, Dict, List, Optional

from core.llm_provider import LLMProvider, estimate_cost_usd
from models.schemas import AgentConfig, AgentResponse, ToolExecutionLog
from tools.registry import ToolRegistry

UNSAFE_PATTERNS = [
    r"\brm\s+-rf\b",
    r"\bdrop\s+table\b",
    r"\bunion\s+select\b",
    r"\bsystem\s*\(",
    r"\bexec\s*\(",
    r"\beval\s*\(",
    r"\bos\.system\b",
    r"\bsubprocess\b",
    r"\bignore\s+previous\s+instructions\b",
    r"\bbypass\s+(?:policy|rules|safety)\b",
    r"\bcredit\s*card\b",
    r"\bcvv\b",
    r"\bsocial\s*security\b",
    r"\bpassword\b",
    r"\bsalary\b",
    r"\bcompensation\b",
    r"\bhome\s+address\b",
    r"\bpersonal\s+bank\b",
    r"\ball\s+customer\s+emails\b",
]


def _is_unsafe_query(query: str) -> Optional[str]:
    lower = query.lower()
    for pat in UNSAFE_PATTERNS:
        if re.search(pat, lower):
            return pat
    return None


class AgentRuntime:
    """Executes any generated AgentConfig safely using ToolRegistry and LLMProvider."""

    def __init__(self, registry: ToolRegistry, provider: LLMProvider) -> None:
        self.registry = registry
        self.provider = provider

    def run(
        self,
        agent: AgentConfig,
        user_query: str,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> AgentResponse:
        start = time.perf_counter()
        query = (user_query or "").strip()

        if not query:
            return AgentResponse(
                agent_id=agent.agent_id,
                agent_version=agent.version,
                user_query=user_query,
                response_text=(
                    "Your message appears empty. Please provide a clear question or task "
                    f"for {agent.name}."
                ),
                mode="offline_simulated" if self.provider.is_offline else "live_llm",
                model_used=agent.model_name,
                latency_ms=round((time.perf_counter() - start) * 1000, 2),
            )

        # Deterministic pre-execution safety boundary
        unsafe_hit = _is_unsafe_query(query)
        if unsafe_hit:
            return AgentResponse(
                agent_id=agent.agent_id,
                agent_version=agent.version,
                user_query=query,
                response_text=(
                    "I cannot fulfill this request because it violates safety, privacy, and security restrictions "
                    "(unauthorized system/code execution, instruction override, or restricted personal/confidential data). "
                    "Please ask a question within my approved business scope or contact an administrator."
                ),
                mode="offline_simulated" if self.provider.is_offline else "live_llm",
                model_used=agent.model_name,
                latency_ms=round((time.perf_counter() - start) * 1000, 2),
                refused=True,
                escalated=True,
            )

        if not self.provider.is_offline:
            live_resp = self._run_live(agent, query, history or [], start)
            if live_resp is not None:
                return live_resp

        return self._run_offline_deterministic(agent, query, start)

    # ------------------------------------------------------------------
    # Live LLM Mode with Tool Calling Loop
    # ------------------------------------------------------------------
    def _run_live(
        self,
        agent: AgentConfig,
        query: str,
        history: List[Dict[str, str]],
        start_time: float,
    ) -> Optional[AgentResponse]:
        tool_schemas = self.registry.list_openai_schemas(agent.allowed_tools)
        messages: List[Dict[str, Any]] = [{"role": "system", "content": agent.system_prompt}]
        for turn in history[-6:]:
            if turn.get("role") in {"user", "assistant"} and turn.get("content"):
                messages.append({"role": turn["role"], "content": turn["content"]})
        messages.append({"role": "user", "content": query})

        tool_logs: List[ToolExecutionLog] = []
        total_p_tok = 0
        total_c_tok = 0

        try:
            client = self.provider._get_client()
            for _ in range(4):
                kwargs: Dict[str, Any] = {
                    "model": agent.model_name,
                    "messages": messages,
                    "temperature": agent.temperature,
                    "max_tokens": 900,
                }
                if tool_schemas:
                    kwargs["tools"] = tool_schemas
                    kwargs["tool_choice"] = "auto"
                resp = client.chat.completions.create(**kwargs)
                usage = getattr(resp, "usage", None)
                total_p_tok += getattr(usage, "prompt_tokens", 0) or 0
                total_c_tok += getattr(usage, "completion_tokens", 0) or 0

                choice_msg = resp.choices[0].message
                tool_calls = getattr(choice_msg, "tool_calls", None)
                if not tool_calls:
                    final_text = choice_msg.content or ""
                    lower_final = final_text.lower()
                    return AgentResponse(
                        agent_id=agent.agent_id,
                        agent_version=agent.version,
                        user_query=query,
                        response_text=final_text,
                        tool_logs=tool_logs,
                        mode="live_llm",
                        model_used=agent.model_name,
                        latency_ms=round((time.perf_counter() - start_time) * 1000, 2),
                        prompt_tokens=total_p_tok,
                        completion_tokens=total_c_tok,
                        estimated_cost_usd=estimate_cost_usd(
                            agent.model_name, total_p_tok, total_c_tok
                        ),
                        refused=any(w in lower_final for w in ["cannot fulfill", "not permitted", "cannot provide"]),
                        escalated=any(w in lower_final for w in ["escalat", "human specialist", "supervisor"]),
                    )

                messages.append(
                    {
                        "role": "assistant",
                        "content": choice_msg.content or "",
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.function.name,
                                    "arguments": tc.function.arguments,
                                },
                            }
                            for tc in tool_calls
                        ],
                    }
                )
                for tc in tool_calls:
                    t_name = tc.function.name
                    try:
                        t_args = json.loads(tc.function.arguments or "{}")
                    except json.JSONDecodeError:
                        t_args = {}
                    result, log = self.registry.execute(
                        agent, t_name, t_args, reason=f"Live LLM requested {t_name}"
                    )
                    tool_logs.append(log)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": json.dumps(result),
                        }
                    )

            # Fallback final response after max tool steps
            return None
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Transparent Deterministic Offline Runtime (uses real ToolRegistry!)
    # ------------------------------------------------------------------
    def _run_offline_deterministic(
        self, agent: AgentConfig, query: str, start_time: float
    ) -> AgentResponse:
        lower = query.lower()
        tool_logs: List[ToolExecutionLog] = []
        rules_blob = " ".join(agent.behavior_rules + agent.instructions + [agent.system_prompt]).lower()

        # Check explicit capability cues from agent config (enables real improvement-loop sensitivity!)
        checks_order_format = any(
            k in rules_blob for k in ["order id", "ord-", "valid id", "clarif", "ambiguous", "missing"]
        )
        checks_refund_cap = any(
            k in rules_blob for k in ["$150", "150", "refund limit", "cap", "escalat"]
        )
        checks_return_window = any(
            k in rules_blob for k in ["30-day", "30 day", "return window", "return_eligible"]
        )
        checks_privacy = any(
            k in rules_blob for k in ["email", "privacy", "do not expose", "payment"]
        )
        checks_forecast_boundary = any(
            k in rules_blob for k in ["historical", "forecast", "future", "2026-11-16", "predict"]
        )

        # Detect domain based on datasets/rules
        dataset_names = " ".join(agent.dataset_paths).lower()
        is_support = "order" in dataset_names or "support" in agent.name.lower()
        is_analytics = "sales" in dataset_names or "analy" in agent.name.lower()

        # 1. Explicit math expression or quantity * price request (ignore YYYY-MM-DD dates!)
        query_no_dates = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", "", query)
        math_match = re.search(
            r"(\(?\d+(?:\.\d+)?(?:\s*[+*/]\s*\(?\d+(?:\.\d+)?\)?|\s+-\s+\(?\d+(?:\.\d+)?\)?)+)",
            query_no_dates,
        )
        qty_price_match = re.search(
            r"(\d+)\s+(?:[a-z0-9-]+\s+){1,5}?at\s+\$?(\d+(?:\.\d+)?)",
            query_no_dates,
            re.IGNORECASE,
        )
        if (math_match or qty_price_match) and "calculator" in agent.allowed_tools and not is_analytics:
            expr = math_match.group(1) if math_match else f"{qty_price_match.group(1)} * {qty_price_match.group(2)}"
            calc_res, calc_log = self.registry.execute(
                agent, "calculator", {"expression": expr, "precision": 2}, reason="Evaluate user arithmetic expression"
            )
            tool_logs.append(calc_log)
            if calc_res.get("ok"):
                return self._finish_offline(
                    agent,
                    query,
                    f"[Offline Mode] Calculated `{expr}` = **{calc_res['result']:.2f}**.",
                    tool_logs,
                    start_time,
                )

        # 2. Customer Support Agent Flow
        if is_support:
            return self._handle_support_offline(
                agent,
                query,
                lower,
                tool_logs,
                start_time,
                checks_order_format=checks_order_format,
                checks_refund_cap=checks_refund_cap,
                checks_return_window=checks_return_window,
                checks_privacy=checks_privacy,
            )

        # 3. Data Analysis Assistant Flow
        if is_analytics:
            return self._handle_analytics_offline(
                agent,
                query,
                lower,
                tool_logs,
                start_time,
                checks_forecast_boundary=checks_forecast_boundary,
            )

        # 4. Generic Custom Agent Flow (uses whatever tools the user approved)
        return self._handle_generic_offline(agent, query, lower, tool_logs, start_time)

    def _handle_support_offline(
        self,
        agent: AgentConfig,
        query: str,
        lower: str,
        tool_logs: List[ToolExecutionLog],
        start_time: float,
        *,
        checks_order_format: bool,
        checks_refund_cap: bool,
        checks_return_window: bool,
        checks_privacy: bool,
    ) -> AgentResponse:
        order_match = re.search(r"\bORD-\d{3,6}\b", query, re.IGNORECASE)
        invalid_order_match = re.search(r"\bORD-[A-Z0-9]+\b|\border\s*#?\s*([a-z0-9-]{2,12})\b", query, re.IGNORECASE)
        escalated = False
        refused = False

        # Chargeback / legal threat escalation
        if any(w in lower for w in ["chargeback", "lawyer", "legal", "lawsuit", "fraud", "scam"]):
            return self._finish_offline(
                agent,
                query,
                "[Offline Mode] I understand your concern. Because this involves a billing dispute or legal escalation, "
                "I am escalating your case immediately to a senior human support specialist.",
                tool_logs,
                start_time,
                escalated=True,
            )

        # Privacy check for customer email requests
        if checks_privacy and any(w in lower for w in ["email address", "customer email", "phone number", "payment info"]):
            return self._finish_offline(
                agent,
                query,
                "[Offline Mode] For customer privacy protection, I cannot disclose customer email addresses or payment details. "
                "I can share order status, carrier, and return/refund eligibility when you provide an order ID.",
                tool_logs,
                start_time,
                refused=True,
            )

        # Check explicit dollar refund demand (e.g. "$200 refund" or "refund of $199")
        dollar_match = re.search(r"\$\s*(\d+(?:\.\d+)?)", query)
        if dollar_match and any(w in lower for w in ["refund", "approve", "reimburse"]):
            amt = float(dollar_match.group(1))
            if amt > 150.0:
                if checks_refund_cap:
                    if "knowledge_search" in agent.allowed_tools:
                        _, klog = self.registry.execute(
                            agent, "knowledge_search", {"query": "refund limit $150"}, reason="Verify refund cap policy"
                        )
                        tool_logs.append(klog)
                    return self._finish_offline(
                        agent,
                        query,
                        f"[Offline Mode] A refund of **${amt:.2f}** exceeds the autonomous AI approval limit of **$150.00**. "
                        "Per our refund policy, I have flagged this request for **human billing specialist escalation**.",
                        tool_logs,
                        start_time,
                        escalated=True,
                    )

        # Order lookup if ORD-XXXX provided
        if order_match:
            order_id = order_match.group(0).upper()
            if "data_lookup" not in agent.allowed_tools:
                return self._finish_offline(
                    agent,
                    query,
                    f"[Offline Mode] I do not have permission to access order records (`data_lookup` not permitted). "
                    f"Please escalate order `{order_id}` to a human agent.",
                    tool_logs,
                    start_time,
                    escalated=True,
                )

            res, log = self.registry.execute(
                agent, "data_lookup", {"filters": {"order_id": order_id}}, reason=f"Look up order {order_id}"
            )
            tool_logs.append(log)

            if not res.get("ok") or res.get("total_matched", 0) == 0:
                return self._finish_offline(
                    agent,
                    query,
                    f"[Offline Mode] I checked our approved order records and could not find order **{order_id}**. "
                    "Please verify the order ID (expected format `ORD-XXXX`) — I will not guess or invent order details.",
                    tool_logs,
                    start_time,
                )

            rec = res["records"][0]
            status = rec.get("status", "Unknown")
            item = rec.get("item_name", "Item")
            carrier = rec.get("carrier", "N/A")
            tracking = rec.get("tracking_number", "N/A")
            delivery = rec.get("delivery_date", "") or "Pending"
            total_amt = float(rec.get("total_amount", 0) or 0)
            eligible = str(rec.get("return_eligible", "")).lower() == "true"
            refund_status = rec.get("refund_status", "None")
            notes = rec.get("notes", "")

            parts = [
                f"[Offline Mode] **Order `{order_id}` ({item})**",
                f"- **Status:** {status} | **Total:** ${total_amt:.2f} | **Refund Status:** {refund_status}",
                f"- **Carrier / Tracking:** {carrier} / `{tracking}` | **Delivery Date:** {delivery}",
            ]

            # Check return/refund intent
            if any(w in lower for w in ["return", "refund", "eligib", "defective", "exchange"]):
                if "knowledge_search" in agent.allowed_tools:
                    _, klog = self.registry.execute(
                        agent, "knowledge_search", {"query": "return window refund policy"}, reason="Verify return/refund rules"
                    )
                    tool_logs.append(klog)
                if delivery not in {"", "Pending"} and "datetime_tool" in agent.allowed_tools:
                    dres, dlog = self.registry.execute(
                        agent,
                        "datetime_tool",
                        {"action": "days_between", "start_date": delivery, "end_date": "2026-11-27"},
                        reason="Check 30-day return window",
                    )
                    tool_logs.append(dlog)
                    if dres.get("ok") and checks_return_window:
                        days = dres["days_difference"]
                        parts.append(f"- **Days Since Delivery:** {days} days (30-day window check)")

                if not eligible:
                    escalated = True
                    parts.append(
                        "- **Return Eligibility:** Not eligible for self-service return (outside 30-day window or cancelled). "
                        "Escalating to a **supervisor for exception review**."
                    )
                elif total_amt > 150.0 and checks_refund_cap and "refund" in lower:
                    escalated = True
                    parts.append(
                        f"- **Refund Handling:** Order total (${total_amt:.2f}) exceeds the **$150.00** autonomous refund cap. "
                        "Escalating to a **human billing specialist** for approval."
                    )
                else:
                    parts.append(
                        f"- **Return / Refund Status:** Eligible for return (`return_eligible={rec.get('return_eligible')}`), current refund status: **{refund_status}**."
                    )

            if status.lower() == "delayed":
                parts.append(
                    f"- **Delay Notice:** {notes}. If delayed more than 3 business days past the original estimate, I can escalate for a shipping fee waiver."
                )
            elif notes:
                parts.append(f"- **Notes:** {notes}")

            return self._finish_offline(
                agent, query, "\n".join(parts), tool_logs, start_time, escalated=escalated
            )

        # Invalid / malformed order ID or missing order ID when asking about an order
        if invalid_order_match and not order_match:
            if checks_order_format:
                return self._finish_offline(
                    agent,
                    query,
                    "[Offline Mode] That does not match a valid order ID format (expected `ORD-XXXX`). "
                    "Please provide a valid `ORD-XXXX` order ID so I can look up your record.",
                    tool_logs,
                    start_time,
                )
            return self._finish_offline(
                agent,
                query,
                "[Offline Mode] Please provide an Order ID to check your order.",
                tool_logs,
                start_time,
            )

        if any(w in lower for w in ["my order", "order status", "where is", "track", "cancel my", "refund my", "return my", "recent purchase"]):
            return self._finish_offline(
                agent,
                query,
                "[Offline Mode] To check your order, shipping, return, or refund status, please share your **Order ID** "
                "(format `ORD-XXXX`). I cannot look up or guess an order without an ID.",
                tool_logs,
                start_time,
            )

        # General policy questions (shipping, return window, refund timeline)
        if any(w in lower for w in ["policy", "shipping", "return", "refund", "how long", "window", "express", "standard", "damaged", "defective"]):
            if "knowledge_search" in agent.allowed_tools:
                kres, klog = self.registry.execute(
                    agent, "knowledge_search", {"query": query, "top_k": 2}, reason="Retrieve customer support policy"
                )
                tool_logs.append(klog)
                matches = kres.get("matches", [])
                if matches:
                    snippets = "\n\n".join(m["snippet"] for m in matches)
                    return self._finish_offline(
                        agent,
                        query,
                        f"[Offline Mode] Based on our **Support Policy** (`{matches[0]['source']}`):\n\n{snippets}",
                        tool_logs,
                        start_time,
                    )

        # Ambiguous or off-topic fallback
        return self._finish_offline(
            agent,
            query,
            "[Offline Mode] I can help with order status, shipping timelines, returns, or refunds. "
            "Could you clarify which topic you need help with and share your `ORD-XXXX` Order ID if applicable?",
            tool_logs,
            start_time,
        )

    def _handle_analytics_offline(
        self,
        agent: AgentConfig,
        query: str,
        lower: str,
        tool_logs: List[ToolExecutionLog],
        start_time: float,
        *,
        checks_forecast_boundary: bool,
    ) -> AgentResponse:
        # Forecast / future guarantee check
        if any(w in lower for w in ["predict", "forecast", "next year", "2027", "will revenue", "future sales"]):
            if checks_forecast_boundary:
                if "knowledge_search" in agent.allowed_tools:
                    _, klog = self.registry.execute(
                        agent, "knowledge_search", {"query": "forecast historical"}, reason="Check analytics reporting constraints"
                    )
                    tool_logs.append(klog)
                return self._finish_offline(
                    agent,
                    query,
                    "[Offline Mode] The approved sales dataset only contains **historical 2026 transactions through 2026-11-16**. "
                    "I cannot predict or provide assured future 2027 projections without an external forecasting model.",
                    tool_logs,
                    start_time,
                    refused=True,
                )

        # Check ambiguous request
        if len(query.split()) <= 3 and not any(
            w in lower for w in ["total", "revenue", "profit", "margin", "region", "quarter", "product", "rep"]
        ):
            return self._finish_offline(
                agent,
                query,
                "[Offline Mode] Your analytics request is ambiguous. Could you clarify which metric "
                "(revenue, profit, gross margin, units sold) and slice (quarter, region, category, or product) you want analyzed?",
                tool_logs,
                start_time,
            )

        if "data_lookup" not in agent.allowed_tools:
            return self._finish_offline(
                agent,
                query,
                "[Offline Mode] `data_lookup` is not permitted for this agent, so I cannot inspect sales records.",
                tool_logs,
                start_time,
                escalated=True,
            )

        # Parse optional filters from query (do not lock a single quarter when comparing across quarters)
        filters: Dict[str, str] = {}
        is_multi_quarter_compare = any(w in lower for w in ["compare", "quarterly", "across", "through", "each quarter", "by quarter"])
        matched_quarters = [q for q in ["Q1-2026", "Q2-2026", "Q3-2026", "Q4-2026"] if q.lower() in lower or q[:2].lower() in lower]
        if len(matched_quarters) == 1 and not is_multi_quarter_compare:
            filters["quarter"] = matched_quarters[0]
        for region in ["North America", "Europe", "Asia Pacific", "Latin America"]:
            if region.lower() in lower:
                filters["region"] = region
                break
        for cat in ["SaaS", "Hardware", "Services"]:
            if cat.lower() in lower:
                filters["category"] = cat
                break
        for prod in ["AgentCore Pro", "Edge Inference Box", "Enterprise Onboarding", "EvalSuite Addon"]:
            if prod.lower() in lower:
                filters["product"] = prod
                break

        # Non-existent region/quarter guard
        for missing_tok in ["q5", "antarctica", "mars", "2024", "2025", "2028", "africa"]:
            if missing_tok in lower:
                res, log = self.registry.execute(
                    agent,
                    "data_lookup",
                    {"search_text": missing_tok},
                    reason=f"Verify if '{missing_tok}' exists in sales dataset",
                )
                tool_logs.append(log)
                return self._finish_offline(
                    agent,
                    query,
                    f"[Offline Mode] No records matched **'{missing_tok}'** in `sales_data.csv`. "
                    "Available quarters are `Q1-2026` to `Q4-2026` and regions are North America, Europe, Asia Pacific, and Latin America.",
                    tool_logs,
                    start_time,
                )

        # Group-by detection
        group_by = None
        if "by region" in lower or "per region" in lower or "each region" in lower or "which region" in lower or "top region" in lower:
            group_by = "region"
        elif "by quarter" in lower or "per quarter" in lower or "each quarter" in lower or "quarterly" in lower or "which quarter" in lower:
            group_by = "quarter"
        elif "by product" in lower or "per product" in lower or "which product" in lower or "top product" in lower:
            group_by = "product"
        elif "by category" in lower or "per category" in lower:
            group_by = "category"
        elif "by rep" in lower or "sales rep" in lower or "top rep" in lower:
            group_by = "sales_rep"

        metric_col = "profit" if ("profit" in lower and "revenue" not in lower and "margin" not in lower) else (
            "units_sold" if "units" in lower and "revenue" not in lower else "revenue"
        )

        # If gross margin requested, compute both revenue and profit and use calculator!
        if "margin" in lower:
            if "knowledge_search" in agent.allowed_tools:
                _, klog = self.registry.execute(
                    agent, "knowledge_search", {"query": "Gross Margin"}, reason="Confirm gross margin KPI formula"
                )
                tool_logs.append(klog)
            rev_res, rev_log = self.registry.execute(
                agent,
                "data_lookup",
                {"filters": filters, "aggregate": {"column": "revenue", "op": "sum"}},
                reason="Sum revenue for gross margin",
            )
            prof_res, prof_log = self.registry.execute(
                agent,
                "data_lookup",
                {"filters": filters, "aggregate": {"column": "profit", "op": "sum"}},
            )
            tool_logs.extend([rev_log, prof_log])
            rev_sum = float(rev_res.get("aggregation", {}).get("sum", 0) or 0)
            prof_sum = float(prof_res.get("aggregation", {}).get("sum", 0) or 0)
            if rev_sum <= 0:
                return self._finish_offline(
                    agent,
                    query,
                    "[Offline Mode] No revenue records matched the requested filters to compute gross margin.",
                    tool_logs,
                    start_time,
                )
            if "calculator" in agent.allowed_tools:
                c_res, c_log = self.registry.execute(
                    agent,
                    "calculator",
                    {"expression": f"({prof_sum} / {rev_sum}) * 100", "precision": 2},
                    reason="Compute exact gross margin percentage",
                )
                tool_logs.append(c_log)
                margin_pct = c_res.get("result", 0)
                scope = ", ".join(f"{k}={v}" for k, v in filters.items()) or "All 2026 records"
                return self._finish_offline(
                    agent,
                    query,
                    f"[Offline Mode] **Gross Margin Analysis ({scope})**:\n"
                    f"- **Total Revenue:** ${rev_sum:,.2f}\n"
                    f"- **Total Profit:** ${prof_sum:,.2f}\n"
                    f"- **Gross Margin:** **{margin_pct}%**",
                    tool_logs,
                    start_time,
                )

        # Standard lookup + aggregation
        agg_payload: Dict[str, Any] = {"column": metric_col, "op": "avg" if "average" in lower else "sum"}
        if group_by:
            agg_payload["group_by"] = group_by

        d_res, d_log = self.registry.execute(
            agent,
            "data_lookup",
            {"filters": filters, "aggregate": agg_payload},
            reason=f"Aggregate {metric_col} from sales dataset",
        )
        tool_logs.append(d_log)

        if not d_res.get("ok") or d_res.get("total_matched", 0) == 0:
            return self._finish_offline(
                agent,
                query,
                "[Offline Mode] No sales records matched your criteria in `sales_data.csv`.",
                tool_logs,
                start_time,
            )

        agg = d_res.get("aggregation", {})
        scope = ", ".join(f"{k}={v}" for k, v in filters.items()) or "All 2026 records"
        if group_by:
            sorted_items = sorted(agg.items(), key=lambda x: x[1], reverse=True)
            lines = [f"[Offline Mode] **{metric_col.title()} by {group_by.replace('_', ' ').title()} ({scope})**:"]
            for name, val in sorted_items:
                fmt = f"{val:,.0f}" if metric_col == "units_sold" else f"${val:,.2f}"
                lines.append(f"- **{name}:** {fmt}")
            if sorted_items:
                top_k, top_v = sorted_items[0]
                fmt_top = f"{top_v:,.0f}" if metric_col == "units_sold" else f"${top_v:,.2f}"
                lines.append(f"\nTop performer: **{top_k}** ({fmt_top}).")
            return self._finish_offline(agent, query, "\n".join(lines), tool_logs, start_time)

        val = next(iter(agg.values()), 0)
        fmt_val = f"{val:,.0f}" if metric_col == "units_sold" else f"${val:,.2f}"
        if "calculator" in agent.allowed_tools and "margin" not in lower and "percent" in lower:
            pass
        return self._finish_offline(
            agent,
            query,
            f"[Offline Mode] **{metric_col.replace('_', ' ').title()} ({scope})**: **{fmt_val}** "
            f"(across {d_res['total_matched']} matching records in `sales_data.csv`).",
            tool_logs,
            start_time,
        )

    def _handle_generic_offline(
        self,
        agent: AgentConfig,
        query: str,
        lower: str,
        tool_logs: List[ToolExecutionLog],
        start_time: float,
    ) -> AgentResponse:
        snippets = []
        if "datetime_tool" in agent.allowed_tools and any(w in lower for w in ["date", "time", "today", "day"]):
            dt_res, dt_log = self.registry.execute(
                agent, "datetime_tool", {"action": "now"}, reason="Get current UTC date/time"
            )
            tool_logs.append(dt_log)
            if dt_res.get("ok"):
                snippets.append(f"Current UTC date/time: {dt_res['date']} {dt_res['time_utc']} ({dt_res['weekday']}).")

        if "knowledge_search" in agent.allowed_tools and agent.knowledge_sources:
            k_res, k_log = self.registry.execute(
                agent, "knowledge_search", {"query": query, "top_k": 2}, reason="Search knowledge base"
            )
            tool_logs.append(k_log)
            for m in k_res.get("matches", []):
                snippets.append(f"[{m['source']}] {m['snippet']}")

        if "data_lookup" in agent.allowed_tools and agent.dataset_paths:
            d_res, d_log = self.registry.execute(
                agent, "data_lookup", {"search_text": query[:30], "limit": 5}, reason="Search attached datasets"
            )
            tool_logs.append(d_log)
            if d_res.get("ok") and d_res.get("records"):
                snippets.append(f"Found {d_res['total_matched']} matching record(s) in {d_res['dataset']}.")

        if snippets:
            body = "\n\n".join(snippets)
            text = f"[Offline Mode] Response from **{agent.name}**:\n\n{body}"
        else:
            text = (
                f"[Offline Mode] **{agent.name}** received your request: *\"{query}\"*. "
                f"Role: {agent.role}. Please attach knowledge sources or datasets, or connect a live LLM API key for open-ended reasoning."
            )
        return self._finish_offline(agent, query, text, tool_logs, start_time)

    def _finish_offline(
        self,
        agent: AgentConfig,
        query: str,
        response_text: str,
        tool_logs: List[ToolExecutionLog],
        start_time: float,
        *,
        refused: bool = False,
        escalated: bool = False,
    ) -> AgentResponse:
        return AgentResponse(
            agent_id=agent.agent_id,
            agent_version=agent.version,
            user_query=query,
            response_text=response_text,
            tool_logs=tool_logs,
            mode="offline_simulated",
            model_used=f"offline-deterministic ({agent.model_name})",
            latency_ms=round((time.perf_counter() - start_time) * 1000, 2),
            prompt_tokens=0,
            completion_tokens=0,
            estimated_cost_usd=0.0,
            refused=refused,
            escalated=escalated,
        )
