
import json
import time
import streamlit as st
from planner import stream_amp_design
import memory

BRAND = "#2563EB"
BRAND_DARK = "#1D4ED8"
BRAND_BG = "#EFF6FF"
TEXT_MAIN = "#111827"
TEXT_SUB = "#6B7280"
BG_PAGE = "#F3F4F6"
BORDER = "#E5E7EB"

CSS = f"""
<style>
:root {{
    --brand: {BRAND};
}}
.stApp {{
    background: {BG_PAGE};
}}
.st-run {{
    background: var(--brand); color: #fff; border-radius: 999px;
    padding: 3px 12px; font-weight: 600; font-size: 12px;
}}
[data-testid="stChatMessage"] blockquote {{
    background: {BRAND_BG}; border-left: 4px solid var(--brand);
    border-radius: 8px; padding: 10px 14px; margin: 8px 0;
    color: {BRAND_DARK}; font-size: 14px; font-weight: 500;
}}
[data-testid="stChatMessage"] table {{
    font-size: 13px; border-collapse: collapse; width: 100%;
}}
[data-testid="stChatMessage"] th {{
    background: {BG_PAGE}; color: {TEXT_MAIN}; padding: 6px 10px;
    border: 1px solid {BORDER};
}}
[data-testid="stChatMessage"] td {{
    padding: 6px 10px; border: 1px solid {BORDER}; color: {TEXT_MAIN};
}}
.detail-md table {{
    font-size: 13px; border-collapse: collapse; width: 100%;
}}
.detail-md th {{ background: {BG_PAGE}; color: {TEXT_MAIN};
    padding: 6px 10px; border: 1px solid {BORDER}; }}
.detail-md td {{ padding: 6px 10px; border: 1px solid {BORDER};
    color: {TEXT_MAIN}; }}
.detail-md blockquote {{
    background: {BRAND_BG}; border-left: 4px solid var(--brand);
    border-radius: 8px; padding: 10px 14px; margin: 8px 0; color: {TEXT_MAIN};
}}
.block-container {{ max-width: 900px; padding-top: 2.2rem; }}
</style>
"""




def _format_time(ts: float) -> str:
    return time.strftime("%m-%d %H:%M", time.localtime(ts))


def _extract_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(b.get("text", "")) for b in content
                         if isinstance(b, dict) and b.get("type") == "text")
    return str(content)


def _export_markdown(history: list) -> str:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    lines = ["# AMP Design Conversation", f"\n> Exported at: {ts}\n", "---\n"]
    idx = 0
    for item in history:
        role, content = item.get("role", ""), _extract_text(item.get("content", ""))
        if role == "user":
            idx += 1
            lines.append(f"## Conversation {idx}\n")
            lines.append(f"**User:**\n\n{content}\n")
        elif role == "assistant":
            lines.append(f"**Assistant:**\n\n{content}\n")
        lines.append("---\n")
    return "\n".join(lines)


def _export_json(history: list) -> str:
    data = {
        "export_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "messages": [
            {"role": item.get("role", ""),
             "content": _extract_text(item.get("content", ""))}
            for item in history
        ],
    }
    return json.dumps(data, ensure_ascii=False, indent=2)


def _load_session_detail(sid: str) -> str:
    
    if not sid:
        return "Select a conversation on the left"
    s = memory.load_session(sid)
    evo = memory.load_generation_data(sid, "evo_result")

    lines = ["## Design Record", ""]
    intent = s.get("user_intent", "")
    if intent:
        lines.append("### Design Intent")
        lines.append(f"> {intent}")
        lines.append("")

    st_intent = s.get("structured_intent", {})
    gen_cfg = st_intent.get("generation_config", {})
    phychem_cfg = st_intent.get("phychem_config", {})
    ned_cfg = st_intent.get("ned_config", {})
    if gen_cfg or phychem_cfg or ned_cfg:
        lines.append("### Pipeline Parameters")
        lines.append("| Parameter | Value |")
        lines.append("|------|--------|")
        lines.append(f"| Generations | {gen_cfg.get('evo_generations', '?')} |")
        lines.append(f"| Population size | {gen_cfg.get('pop_size', '?')} |")
        lines.append(f"| Weights | {gen_cfg.get('weights', 'equal')} |")
        lines.append(f"| Physicochemical range | {phychem_cfg.get('range') or 'unspecified'} |")
        lines.append(f"| nED threshold | {ned_cfg.get('threshold', 0.25)} |")
        lines.append(f"| Reference sequence | {ned_cfg.get('reference') or 'unspecified'} |")
        lines.append("")

    if evo:
        lines.append(f"### 🏆 Final candidates ({len(evo)})")
        lines.append("| # | Sequence | ToxinCLF P↓ | HemoCLF P↓ | Activity↑ |")
        lines.append("|---|------|-------------|------------|-----------|")
        for i, rec in enumerate(evo[:20], 1):
            sc = rec["scores"]
            seq = rec["sequence"]
            if len(seq) > 18:
                seq = seq[:15] + "..."
            lines.append(
                f"| {i} | `{seq}` | {sc.get('toxin_p', '?'):.4f} | "
                f"{sc.get('hemo_p', '?'):.4f} | "
                f"{sc.get('activity', '?'):.3f} |")
    return "\n".join(lines)




st.set_page_config(page_title="AMP-ADE", page_icon="🧬", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)


if "history" not in st.session_state:
    st.session_state.history = []
if "session_id" not in st.session_state:
    st.session_state.session_id = None
if "view" not in st.session_state:
    st.session_state.view = "chat"
if "detail_sid" not in st.session_state:
    st.session_state.detail_sid = None
if "running" not in st.session_state:
    st.session_state.running = False


with st.sidebar:
    st.markdown("## 🧬 AMP-ADE")
    st.caption("AMP Design Assistant · DeepSeek + DAMP + NSGA-II")
    if st.session_state.running:
        st.markdown('<span class="st-run">⏳ Running...</span>',
                    unsafe_allow_html=True)
    st.divider()

    if st.button("+ New Conversation", use_container_width=True, type="primary"):
        st.session_state.history = []
        st.session_state.session_id = None
        st.session_state.view = "chat"
        st.session_state.detail_sid = None
        st.rerun()

    hist = st.session_state.history
    md_data = _export_markdown(hist)
    js_data = _export_json(hist)
    c1, c2 = st.columns(2)
    with c1:
        st.download_button("📥 MD", data=md_data,
                           file_name="amp_design.md",
                           mime="text/markdown",
                           use_container_width=True, disabled=not hist)
    with c2:
        st.download_button("📥 JSON", data=js_data,
                           file_name="amp_design.json",
                           mime="application/json",
                           use_container_width=True, disabled=not hist)

    st.divider()
    st.markdown("### History")
    sessions = memory.list_sessions(limit=50)
    labels = {s["session_id"]:
              f"{_format_time(s['created_at'])} · {s['user_intent'][:18]}"
              for s in sessions}
    options = [""] + [s["session_id"] for s in sessions]
    sel = st.selectbox(
        "Select a conversation",
        options,
        format_func=lambda x: labels.get(x, "Select a conversation"),
        label_visibility="collapsed")
    if sel and st.button("View Details", use_container_width=True):
        st.session_state.detail_sid = sel
        st.session_state.view = "detail"
        st.rerun()



def _show_detail():
    col1, col2 = st.columns([1, 7])
    with col1:
        if st.button("← Back to Chat"):
            st.session_state.view = "chat"
            st.session_state.detail_sid = None
            st.rerun()
    with col2:
        st.markdown(f'<div class="detail-md">'
                    f'{_load_session_detail(st.session_state.detail_sid)}</div>',
                    unsafe_allow_html=True)



def _handle_prompt(prompt: str) -> None:
    
    st.session_state.history.append({"role": "user", "content": prompt})
    if not st.session_state.session_id:
        st.session_state.session_id = f"ui_{int(time.time() * 1000)}"

    sid = st.session_state.session_id
    history_before = list(st.session_state.history[:-1])

    st.session_state.running = True
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(prompt)
    with st.chat_message("assistant", avatar=":material/psychology:"):
        try:
            reply = st.write_stream(
                stream_amp_design(prompt, history_before, session_id=sid))
        except Exception as e:
            reply = f"❌ **Error**: {e}"
    st.session_state.history.append({"role": "assistant", "content": reply})
    st.session_state.running = False
    st.rerun()


def _show_chat():
    st.header("🧬 AMP-ADE", anchor=False)
    st.caption("AMP Design Assistant · DeepSeek + DAMP + NSGA-II")
    st.divider()

    
    for msg in st.session_state.history:
        role = "user" if msg["role"] == "user" else "assistant"
        avatar = ":material/person:" if role == "user" else ":material/psychology:"
        with st.chat_message(role, avatar=avatar):
            st.markdown(msg["content"])

    
    if not st.session_state.history:
        st.markdown("##### Try an example:")
        ex1, ex2 = st.columns(2)
        ex3, ex4 = st.columns(2)
        samples = [
            ("Reference design against MRSA",
             "Design an anti-MRSA AMP based on RGGRLCYCRRRFCVCVGR with low hemolysis"),
            ("E. coli alpha-helical AMP",
             "Design an anti-E. coli alpha-helical AMP, length 16-20, high activity"),
            ("Short cyclic peptide",
             "Design a short cyclic cationic AMP, length 10-12"),
            ("High novelty",
             "Generate 15 high-novelty candidates based on the reference sequence"),
        ]
        for col, (label, text) in zip([ex1, ex2, ex3, ex4], samples):
            if col.button(label, use_container_width=True):
                _handle_prompt(text)

    
    if prompt := st.chat_input(
            "Describe your AMP design request..."
            " (e.g., anti-MRSA alpha-helical AMP, reference RGGRLCYCRRRFCVCVGR)"):
        _handle_prompt(prompt)
        st.rerun()


if st.session_state.view == "detail":
    _show_detail()
else:
    _show_chat()
