


import os
from typing import Any, Dict, Optional

from langchain_openai import ChatOpenAI

import config


def create_llm(temperature: float = 0, timeout: int = 300) -> ChatOpenAI:
    
    for ev in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY",
               "all_proxy", "ALL_PROXY", "socks_proxy", "SOCKS_PROXY"]:
        os.environ.pop(ev, None)
    return ChatOpenAI(
        api_key=config.load_api_key(),
        base_url=config.DEEPSEEK_BASE_URL,
        model=config.DEEPSEEK_MODEL,
        temperature=temperature,
        streaming=False,
        timeout=timeout,
        max_retries=2,
    )


def extract_json(text: str) -> Any:
    
    import json as _json
    stripped = text.strip()
    if "```json" in stripped:
        start = stripped.index("```json") + len("```json")
        end = stripped.index("```", start) if "```" in stripped[start:] else len(stripped)
        stripped = stripped[start:end].strip()
    elif "```" in stripped:
        start = stripped.index("```") + 3
        end = stripped.index("```", start) if "```" in stripped[start:] else len(stripped)
        stripped = stripped[start:end].strip()

    try:
        return _json.loads(stripped)
    except _json.JSONDecodeError:
        pass

    
    s, e = stripped.find("["), stripped.rfind("]")
    if s >= 0 and e > s:
        try:
            return _json.loads(stripped[s:e + 1])
        except _json.JSONDecodeError:
            pass

    
    s, e = stripped.find("{"), stripped.rfind("}")
    if s >= 0 and e > s:
        candidate = stripped[s:e + 1]
        try:
            return _json.loads(candidate)
        except _json.JSONDecodeError:
            pass
        
        try:
            return _json.loads("[" + candidate + "]")
        except _json.JSONDecodeError:
            pass

    raise _json.JSONDecodeError(f"Could not extract JSON from LLM output: {text[:200]}", text, 0)
