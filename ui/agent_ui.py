"""UI Sections 5 & 6: Agent Builder (+ Interactive Chat) and Tool Registry."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from config import AppConfig
from core.agent_generator import generate_agent_from_spec
from core.agent_runtime import AgentRuntime
from models.database import Database
from models.schemas import ApprovalStatus, Project, ProjectStage
from tools.registry import ToolRegistry
from ui.components import render_workflow_stepper


def render_agent_builder(
    db: Database,
    project: Project | None,
    config: AppConfig,
    runtime: AgentRuntime,
) -> None:
    st.title("Agent Builder & Interactive Sandbox")
    if not project:
        st.warning("No active project selected.")
        return

    render_workflow_stepper(project)
    spec = db.get_latest_requirement_spec(project.project_id)
    agent = db.get_project_latest_agent(project.project_id)

    if spec is None:
        st.info("Complete the **Interview Workspace** and **Requirements Review** before building an agent.")
        return

    if spec.approval_status != ApprovalStatus.APPROVED:
        st.error(
            f"Human Checkpoint Locked: Requirements status is **{spec.approval_status.value}**. "
            "Approve the specification in **Requirements Review** before generating an agent."
        )
        return

    # Generation & Model Config Controls
    with st.expander("Generate / Configure Agent Version", expanded=(agent is None)):
        c1, c2, c3 = st.columns([1.4, 1.0, 1.0])
        model_choice = c1.text_input("Model Name", value=agent.model_name if agent else config.model)
        temp_choice = c2.slider("Temperature", 0.0, 1.0, float(agent.temperature if agent else 0.2), 0.05)
        btn_label = "Generate Next Agent Version" if agent else "Generate Executable Agent (v1)"
        if c3.button(btn_label, type="primary", width="stretch"):
            new_agent = generate_agent_from_spec(
                spec=spec,
                config=config,
                existing_agent=agent,
                model_override=model_choice.strip() or config.model,
                temperature=temp_choice,
            )
            db.save_agent(new_agent)
            project.active_agent_id = new_agent.agent_id
            if project.stage in {ProjectStage.INTERVIEW, ProjectStage.GROUNDING, ProjectStage.APPROVAL}:
                project.stage = ProjectStage.AGENT_GENERATED
            db.save_project(project)
            st.success(f"Generated **{new_agent.name}** (`{new_agent.agent_id}` v{new_agent.version})!")
            st.rerun()

    if agent is None:
        return

    # Tabs: Interactive Test Chat | Agent Configuration & Versions | JSON Import/Export
    tab_chat, tab_cfg, tab_io = st.tabs(
        ["💬 Interactive Agent Chat", "⚙️ Configuration & Version History", "📦 JSON Import / Export"]
    )

    with tab_chat:
        st.subheader(f"Chat with {agent.name} (v{agent.version})")
        st.caption(
            f"Agent ID: `{agent.agent_id}` | Allowed Tools: `{', '.join(agent.allowed_tools) or 'None'}` | "
            "Conversations are isolated per agent."
        )

        # Quick sample prompts when datasets are attached
        ds_str = " ".join(agent.dataset_paths).lower()
        sample_prompts = []
        if "orders.csv" in ds_str:
            sample_prompts = [
                "What is the status of order ORD-1002?",
                "Can I return order ORD-1003?",
                "I want a $200 refund for order ORD-1007.",
            ]
        elif "sales_data.csv" in ds_str:
            sample_prompts = [
                "What is the total revenue across all 2026 records?",
                "What is the overall gross margin percentage?",
                "Which region generated the highest revenue?",
            ]
        if sample_prompts:
            p_cols = st.columns(len(sample_prompts))
            for idx, sp in enumerate(sample_prompts):
                if p_cols[idx].button(sp, key=f"quick_p_{agent.agent_id}_{idx}", width="stretch"):
                    st.session_state[f"pending_chat_{agent.agent_id}"] = sp

        history = db.get_agent_conversation(agent.agent_id)
        chat_box = st.container(height=390)
        with chat_box:
            if not history:
                st.info(f"Send a message below to test **{agent.name}** live.")
            for turn in history:
                with st.chat_message(turn["role"]):
                    st.markdown(turn["content"])
                    if turn.get("meta"):
                        st.caption(turn["meta"])
                    if turn.get("tool_logs"):
                        with st.expander(f"Tool Execution Trace ({len(turn['tool_logs'])} call(s))"):
                            st.json(turn["tool_logs"])

        col_clr, _ = st.columns([1, 4])
        if col_clr.button("Clear Conversation", key=f"clr_chat_{agent.agent_id}"):
            db.save_agent_conversation(agent.agent_id, [])
            st.rerun()

        typed = st.chat_input(f"Ask {agent.name} a question...")
        pending = st.session_state.pop(f"pending_chat_{agent.agent_id}", None)
        query_to_run = typed or pending

        if query_to_run:
            history.append({"role": "user", "content": query_to_run})
            resp = runtime.run(agent, query_to_run, history=history)
            meta = (
                f"Mode: `{resp.mode}` | Model: `{resp.model_used}` | Latency: `{resp.latency_ms} ms` | "
                f"Tokens: `{resp.prompt_tokens + resp.completion_tokens}` | Escalated: `{resp.escalated}` | Refused: `{resp.refused}`"
            )
            history.append(
                {
                    "role": "assistant",
                    "content": resp.response_text,
                    "meta": meta,
                    "tool_logs": [l.model_dump() for l in resp.tool_logs],
                }
            )
            db.save_agent_conversation(agent.agent_id, history)
            st.rerun()

    with tab_cfg:
        versions = db.list_agent_versions(agent.agent_id)
        if len(versions) > 1:
            st.subheader("Agent Version History & Comparison")
            ver_df = pd.DataFrame(
                [
                    {
                        "Version": f"v{v.version}",
                        "Tools": ", ".join(v.allowed_tools),
                        "Rules Count": len(v.behavior_rules),
                        "Model": v.model_name,
                        "Notes": v.prompt_notes,
                    }
                    for v in versions
                ]
            )
            st.dataframe(ver_df, width="stretch", hide_index=True)

        c_a, c_b = st.columns(2)
        with c_a:
            st.markdown(f"**Role:** {agent.role}")
            st.markdown(f"**Objective:** {agent.objective}")
            st.markdown(f"**Allowed Tools:** `{', '.join(agent.allowed_tools) or 'None'}`")
            st.markdown("**Behavior Rules:**")
            for r in agent.behavior_rules:
                st.markdown(f"- {r}")
        with c_b:
            st.markdown("**Safety Restrictions:**")
            for s in agent.safety_restrictions:
                st.markdown(f"- {s}")
            st.markdown(f"**Error Handling:** {agent.error_handling}")
            st.markdown(f"**Escalation Policy:** {agent.escalation_policy}")

        st.markdown("**System Prompt:**")
        st.code(agent.system_prompt, language="markdown")

        with st.expander("Input & Output JSON Schemas"):
            s1, s2 = st.columns(2)
            s1.json(agent.input_schema)
            s2.json(agent.output_schema)

    with tab_io:
        st.download_button(
            label="Download Agent Config JSON",
            data=db.export_agent_json(agent),
            file_name=f"{agent.agent_id}_v{agent.version}.json",
            mime="application/json",
        )
        uploaded_cfg = st.file_uploader("Import Agent Config JSON", type=["json"], key="import_agent_json")
        if uploaded_cfg is not None:
            try:
                imported = db.import_agent_json(uploaded_cfg.getvalue().decode("utf-8"), project_id=project.project_id)
                db.save_agent(imported)
                project.active_agent_id = imported.agent_id
                db.save_project(project)
                st.success(f"Imported agent `{imported.name}` (v{imported.version}).")
                st.rerun()
            except Exception as exc:
                st.error(f"Invalid Agent JSON: {exc}")


def render_tool_registry(
    db: Database, project: Project | None, registry: ToolRegistry
) -> None:
    st.title("Tool Registry & Permission Controls")
    st.caption("Inspect registered tools, schemas, permission boundaries, and live execution logs.")

    agent = db.get_project_latest_agent(project.project_id) if project else None
    if agent:
        st.info(
            f"Active Agent: **{agent.name}** (v{agent.version}) — Permitted Tools: "
            f"`{', '.join(agent.allowed_tools) or 'None'}`"
        )

    for meta in registry.list_metadata():
        permitted = agent is not None and meta["name"] in agent.allowed_tools
        badge = "✅ Permitted for Active Agent" if permitted else ("⛔ Blocked for Active Agent" if agent else "Registered")
        with st.expander(f"🔧 {meta['name']} ({meta['category']}) — {badge}", expanded=False):
            st.write(meta["description"])
            c1, c2 = st.columns(2)
            c1.markdown("**Input Schema**")
            c1.json(meta["input_schema"])
            c2.markdown("**Output Schema**")
            c2.json(meta["output_schema"])

    st.divider()
    st.subheader("Tool Execution Sandbox")
    if not agent:
        st.info("Generate an agent first to test permission-checked tool execution.")
    else:
        tool_name = st.selectbox("Tool to Test", registry.list_names())
        tool_def = registry.get(tool_name)
        default_args = json.dumps(tool_def.sample_args if tool_def else {}, indent=2)
        args_str = st.text_area("Arguments (JSON)", value=default_args, height=110)
        if st.button("Execute Tool with Permission Check"):
            try:
                parsed_args = json.loads(args_str or "{}")
                res, log = registry.execute(agent, tool_name, parsed_args, reason="Manual UI sandbox test")
                if log.success:
                    st.success(f"Executed `{tool_name}` in {log.latency_ms} ms")
                else:
                    st.error(f"Blocked/Failed: {log.error}")
                st.json(res)
            except Exception as exc:
                st.error(f"Invalid JSON arguments: {exc}")

    st.divider()
    st.subheader("Tool Execution Audit Logs")
    logs = db.list_tool_logs(agent_id=agent.agent_id if agent else None, limit=50)
    if not logs:
        st.info("No tool executions logged yet.")
    else:
        log_df = pd.DataFrame(
            [
                {
                    "Time": l.timestamp[:19],
                    "Tool": l.tool_name,
                    "Success": l.success,
                    "Latency (ms)": l.latency_ms,
                    "Reason": l.reason,
                    "Error": l.error or "",
                }
                for l in logs
            ]
        )
        st.dataframe(log_df, width="stretch", hide_index=True)
