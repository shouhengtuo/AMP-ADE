


import queue
import threading
import time
from typing import Generator, List, Optional

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage

from agents import consultation
import memory
from pipeline import run_design_pipeline
from reports import format_pipeline_report

_STAGE_ICONS = {"damp": "⏳", "filter": "🔍", "ea": "🧬", "done": "✅"}


def _extract_text(content) -> str:
    
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(parts)
    return str(content)


def _convert_history(history: Optional[List]) -> List[BaseMessage]:
    
    if not history:
        return []
    messages = []
    for item in history:
        if not isinstance(item, dict):
            continue
        role, content = item.get("role", ""), item.get("content", "")
        text = _extract_text(content)
        if not text:
            continue
        if role == "user":
            messages.append(HumanMessage(content=text))
        elif role == "assistant":
            messages.append(AIMessage(content=text))
    return messages


def _new_session_id(thread_id: str) -> str:
    return f"{thread_id}_{int(time.time() * 1000)}"


def _progress_block(stage: str, text: str) -> str:
    
    icon = _STAGE_ICONS.get(stage, "•")
    return f"\n\n> {icon} **{text}**\n\n"


def _chunk_report(report: str, lines_per_chunk: int = 12) -> List[str]:
    
    lines = report.split("\n")
    chunks = []
    for i in range(0, len(lines), lines_per_chunk):
        chunks.append("\n".join(lines[i:i + lines_per_chunk]))
    return chunks


def _run_pipeline_threaded(structured, requirements, session_id, intent,
                           progress_cb, result_queue):
    
    try:
        result = run_design_pipeline(
            structured, requirements,
            session_id=session_id, user_intent=intent,
            progress_cb=progress_cb)
        result_queue.put(("done", result))
    except Exception as e:
        print(f"[WARN] Pipeline error: {e}")
        result_queue.put(("error", e))


def stream_amp_design(
    user_input: str,
    chat_history: Optional[List] = None,
    session_id: Optional[str] = None,
    thread_id: str = "default",
) -> Generator[str, None, None]:
    
    lc_history = _convert_history(chat_history)

    
    yield _progress_block("damp", "Analyzing your design requirements...")
    reply, requirements = consultation.clarify(user_input, lc_history)

    if requirements is not None and not isinstance(requirements, dict):
        if isinstance(requirements, list) and requirements and isinstance(requirements[0], dict):
            requirements = requirements[0]
        else:
            requirements = None

    if requirements is None:
        yield reply
        return

    
    yield _progress_block("damp", "Preparing design intent...")
    intent = consultation.generate_user_intent(
        requirements, lc_history, user_input)

    if not session_id:
        session_id = _new_session_id(thread_id)
    memory.create_session(session_id)
    memory.save_user_intent(session_id, intent)

    yield _progress_block("filter", "Intent confirmed; planning generation conditions...")
    structured = consultation.plan_conditions(requirements)
    memory.save_structured_intent(session_id, structured)

    
    result_queue: "queue.Queue" = queue.Queue()
    t0 = time.time()

    def _on_progress(stage: str, detail: str) -> None:
        result_queue.put(("progress", stage, detail))

    worker = threading.Thread(
        target=_run_pipeline_threaded,
        args=(structured, requirements, session_id, intent,
              _on_progress, result_queue),
        daemon=True)
    worker.start()

    result = None
    last_progress_ts = time.time()
    while True:
        try:
            kind = result_queue.get(timeout=30)
        except queue.Empty:
            
            if time.time() - last_progress_ts > 90:
                elapsed = int(time.time() - t0)
                yield _progress_block("ea",
                                      f"Still running ({elapsed // 60} min "
                                      f"{elapsed % 60} s)...")
                last_progress_ts = time.time()
            continue
        if kind[0] == "progress":
            last_progress_ts = time.time()
            yield _progress_block(kind[1], kind[2])
        elif kind[0] == "error":
            err = kind[1]
            yield f"\n\nPipeline failed\n\n{err}\n\nCheck logs and retry."
            return
        else:
            result = kind[1]
            break

    
    report = format_pipeline_report(structured, result)
    for chunk in _chunk_report(report):
        yield chunk
