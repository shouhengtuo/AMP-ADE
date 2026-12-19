


import json
from typing import Dict, List, Optional, Tuple

from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser

import config
from agents.base import create_llm, extract_json


def _deep_merge(defaults: Dict, override: Dict) -> Dict:
    
    merged = {}
    for key, val in defaults.items():
        if isinstance(val, dict):
            merged[key] = _deep_merge(
                val, override.get(key, {}) if isinstance(override.get(key), dict) else {})
        else:
            merged[key] = override.get(key, val)
    for key, val in override.items():
        if key not in merged:
            merged[key] = val
    return merged




_REQ_OVERRIDES = {
    "evo_generations": ("generation_config", "evo_generations"),
    "pop_size": ("generation_config", "pop_size"),
    "mutation_prob": ("generation_config", "mutation_prob"),
    "n_per_operator": ("generation_config", "n_per_operator"),
    "diffusion_offspring": ("generation_config", "diffusion_offspring"),
    "replenish_max_iter": ("generation_config", "replenish_max_iter"),
    "weight_toxin": ("generation_config", "weights", "toxin"),
    "weight_hemo": ("generation_config", "weights", "hemo"),
    "weight_activity": ("generation_config", "weights", "activity"),
    "phychem_range": ("phychem_config", "range"),
    "ned_threshold": ("ned_config", "threshold"),
    "stage_detail": ("generation_config", "stage_detail"),
}


def merge_structured_intent(llm_output: Dict, requirements: Dict) -> Dict:
    
    merged = _deep_merge(config.DEFAULT_PIPELINE_CONFIG, llm_output)

    for req_key, path in _REQ_OVERRIDES.items():
        if req_key not in requirements or requirements[req_key] is None:
            continue
        if len(path) == 2:
            section, field = path
            merged.setdefault(section, {})[field] = requirements[req_key]
        else:
            section, sub, field = path
            merged.setdefault(section, {}).setdefault(sub, {})[field] = \
                requirements[req_key]

    return merged


def plan_conditions(requirements: Dict) -> Dict:
    
    llm = create_llm(timeout=90)
    prompt = ChatPromptTemplate.from_messages([
        SystemMessage(content=config.load_prompt("condition_planner")),
        ("human", """
Generate conditions and pipeline configuration for the requirements below:

Requirements:
{requirements}

Return strict JSON.
"""),
    ])
    chain = prompt | llm | JsonOutputParser()
    try:
        result = chain.invoke({
            "requirements": json.dumps(requirements, ensure_ascii=False),
        })
        if not isinstance(result, dict):
            raise ValueError("LLM output is not a JSON object")
    except Exception as e:
        print(f"[WARN] Structured Intent generation failed; using defaults: {e}")
        result = {}
    merged = merge_structured_intent(result, requirements)
    print("[Design Consultation] Structured Intent:",
          json.dumps(merged, ensure_ascii=False)[:400])
    return merged

_TRIGGER_WORDS = ["confirm", "design", "start", "generate", "go"]


def is_confirm(input_text: str) -> bool:
    
    return any(w in input_text.lower() for w in _TRIGGER_WORDS)


def clarify(message: str, chat_history: Optional[List[BaseMessage]] = None
            ) -> Tuple[str, Optional[Dict]]:
    
    llm = create_llm(temperature=0.3)
    prompt = ChatPromptTemplate.from_messages([
        SystemMessage(content=config.load_prompt("interface")),
        MessagesPlaceholder(variable_name="chat_history", optional=True),
        ("human", "User input: {input}"),
    ])
    chain = prompt | llm | StrOutputParser()

    raw = chain.invoke({
        "input": message,
        "chat_history": chat_history or [],
    })

    if not is_confirm(message):
        return raw, None

    try:
        parsed = extract_json(raw)
        return raw, parsed
    except Exception as e:
        print(f"[WARN] Failed to parse requirements JSON; treating as follow-up: {e}")
        return raw, None


def generate_user_intent(requirements: Dict,
                         chat_history: Optional[List[BaseMessage]] = None,
                         user_message: str = "") -> str:
    
    llm = create_llm(temperature=0.2, timeout=90)
    prompt = ChatPromptTemplate.from_messages([
        SystemMessage(content=config.load_prompt("user_intent")),
        ("human", "Conversation history:\n{history}\n\nRequirements JSON:\n{requirements}"),
    ])
    chain = prompt | llm | StrOutputParser()

    history_lines = []
    for m in chat_history or []:
        role = "user" if isinstance(m, HumanMessage) else "assistant"
        history_lines.append(f"{role}: {m.content}")
    if user_message:
        history_lines.append(f"user: {user_message}")

    try:
        intent = chain.invoke({
            "history": "\n".join(history_lines),
            "requirements": json.dumps(requirements, ensure_ascii=False),
        }).strip()
        print("[Design Consultation] User Intent generated")
        return intent
    except Exception as e:
        print(f"[WARN] User Intent generation failed; falling back to requirements JSON: {e}")
        return json.dumps(requirements, ensure_ascii=False)
