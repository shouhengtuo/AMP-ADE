

from __future__ import annotations

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple

_BASE_URL = "https://api.deepseek.com"
_MODEL = "deepseek-v4-flash"

def _load_prompt() -> str:
    path = os.environ.get("EA2_AGENT_PROMPT_FILE")
    if not path:
        raise FileNotFoundError("EA2_AGENT_PROMPT_FILE is not set")
    with open(path, encoding="utf-8") as f:
        return f.read()


_DEFAULT_PASS = True

_NEUTRAL_SCORE = 50.0


def _default_key_path() -> str:
    root = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))
    return os.path.join(root, "API.key")


def _load_key(path: Optional[str]) -> str:
    path = path or _default_key_path()
    if not os.path.exists(path):
        raise FileNotFoundError(f"API key not found: {path}")
    key = open(path).read().strip()
    if not key:
        raise ValueError(f"API key is empty: {path}")
    return key


def _extract_json(text: str):
    s = text.strip()
    if "```" in s:
        start = s.find("```")
        start = s.find("\n", start) + 1
        end = s.rfind("```")
        if end > start:
            s = s[start:end].strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    lo, hi = s.find("["), s.rfind("]")
    if lo >= 0 and hi > lo:
        return json.loads(s[lo:hi + 1])
    raise ValueError(f"Could not parse LLM output: {text[:200]}")


def _parse_score(value) -> Optional[float]:
    
    if value is None:
        return None
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    if x <= 1.0:
        x *= 100.0
    return max(0.0, min(100.0, x))


def _build_chain(api_key: str, effort: str):
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_openai import ChatOpenAI

    for env in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY",
                "all_proxy", "ALL_PROXY"):
        os.environ.pop(env, None)

    llm = ChatOpenAI(api_key=api_key, base_url=_BASE_URL, model=_MODEL,
                     temperature=0, timeout=300, max_retries=2,
                     reasoning_effort=effort)
    prompt = ChatPromptTemplate.from_messages([
        ("system", _load_prompt()),
        ("human", "{payload}"),
    ])
    return prompt | llm | StrOutputParser()


def _invoke_batch(chain, batch: List[str], intent: str) -> str:
    
    payload = json.dumps(
        [{"index": i, "sequence": s} for i, s in enumerate(batch)],
        ensure_ascii=False)
    return chain.invoke({"user_intent": intent, "payload": payload})


def _parse_batch(raw: str, batch: List[str]):
    
    verdicts = _extract_json(raw)
    if not isinstance(verdicts, list):
        raise ValueError("LLM output is not a list")

    passed: List[str] = []
    records: List[Dict] = []
    seen = set()
    for item in verdicts:
        if not isinstance(item, dict):
            continue
        try:
            idx = int(item["index"])
            seq = batch[idx]
        except (KeyError, ValueError, IndexError, TypeError):
            continue
        if idx in seen:
            continue
        seen.add(idx)
        ok = bool(item.get("pass", _DEFAULT_PASS))
        records.append({
            "seq": seq,
            "pass": ok,
            "score": _parse_score(item.get("score")),
            "rule": str(item.get("rule", ""))[:16],
            "evidence": str(item.get("evidence", ""))[:200],
        })
        if ok:
            passed.append(seq)
    return passed, records


def _recover_objects(raw: str) -> List[Dict]:
    
    out: List[Dict] = []
    for match in re.finditer(r"\{[^{}]*\}", raw):
        try:
            obj = json.loads(match.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            out.append(obj)
    return out


def _parse_lenient(raw: str, batch: List[str]):
    
    verdicts: List[Dict] = []
    mode = "strict"
    try:
        data = _extract_json(raw)
        if not isinstance(data, list):
            raise ValueError("LLM output is not a list")
        verdicts = [d for d in data if isinstance(d, dict)]
    except Exception:                            
        verdicts = _recover_objects(raw)
        mode = "regex"
        if not verdicts:
            raise

    passed: List[str] = []
    records: List[Dict] = []
    seen = set()
    for item in verdicts:
        try:
            idx = int(item["index"])
            seq = batch[idx]
        except (KeyError, ValueError, IndexError, TypeError):
            continue
        if idx in seen:
            continue
        seen.add(idx)
        ok = bool(item.get("pass", _DEFAULT_PASS))
        records.append({
            "seq": seq,
            "pass": ok,
            "score": _parse_score(item.get("score")),
            "rule": str(item.get("rule", ""))[:16],
            "evidence": str(item.get("evidence", ""))[:200],
        })
        if ok:
            passed.append(seq)
    missing = [i for i in range(len(batch)) if i not in seen]
    return passed, records, missing, mode


def _parse_batch(raw: str, batch: List[str]):
    
    passed, records, missing, _ = _parse_lenient(raw, batch)
    if missing:
        raise ValueError(f"{len(missing)} items have no parsed result")
    return passed, records


def _filter_batch(chain, batch: List[str], intent: str):
    
    raw = _invoke_batch(chain, batch, intent)
    passed, records, _, _ = _parse_lenient(raw, batch)
    return passed, records, raw


def _safe(chain, batch, intent, retry_missing: bool = True) -> Dict:
    
    result = {
        "batch": batch, "passed": [], "records": [], "raw": None,
        "raw_retry": None, "err": None, "missing": [], "mode": "strict",
    }
    try:
        raw = _invoke_batch(chain, batch, intent)
    except Exception as exc:                     
        result["err"] = f"{type(exc).__name__}: {exc}"
        return result
    result["raw"] = raw

    try:
        passed, records, missing, mode = _parse_lenient(raw, batch)
    except Exception as exc:                     
        result["err"] = f"{type(exc).__name__}: {exc}"
        return result
    result["mode"] = mode

    if missing and retry_missing:
        sub = [batch[i] for i in missing]
        try:
            raw2 = _invoke_batch(chain, sub, intent)
        except Exception:                        
            raw2 = None
        if raw2 is not None:
            result["raw_retry"] = raw2
            try:
                p2, r2, miss2, mode2 = _parse_lenient(raw2, sub)
                passed = passed + p2
                records = records + r2
                missing = [missing[j] for j in miss2]
                result["mode"] = f"{mode}+retry{mode2}"
            except Exception:                    
                pass

    
    done = {r["seq"] for r in records}
    for i in missing:
        seq = batch[i]
        if seq in done:
            continue
        passed.append(seq)
        records.append({
            "seq": seq, "pass": True, "score": None,
            "rule": "FAIL_OPEN", "evidence": "parse failed (retried once)",
        })

    result["passed"] = list(dict.fromkeys(passed))
    result["records"] = records
    result["missing"] = missing
    return result


_REPLAY: Optional[Dict[Tuple[str, int, str], Dict]] = None
_REPLAY_STATS = {"hits": 0, "misses": 0}


def load_agent_replay(path: str) -> int:
    
    global _REPLAY
    cache: Dict[Tuple[str, int, str], Dict] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                block = json.loads(line)
            except json.JSONDecodeError:
                continue
            stage = str(block.get("stage"))
            gen = int(block.get("gen") or 0)
            for item in block.get("items") or []:
                seq = (item.get("seq") or "").strip().upper()
                if not seq:
                    continue
                cache[(stage, gen, seq)] = item
    _REPLAY = cache
    _REPLAY_STATS["hits"] = 0
    _REPLAY_STATS["misses"] = 0
    return len(cache)


def replay_stats() -> Dict[str, int]:
    return dict(_REPLAY_STATS)


def filter_semantic(sequences: List[str], user_intent: Optional[str],
                    batch_size: int = 100,
                    api_key_file: Optional[str] = None,
                    max_workers: int = 4,
                    reasoning_effort: str = "high",
                    stage: Optional[str] = None,
                    gen: Optional[int] = None
                    ) -> Tuple[List[str], Dict, List[Dict], List[Dict]]:
    
    seqs = list(dict.fromkeys(sequences))
    stats = {"enabled": bool(user_intent), "input": len(seqs),
             "passed": len(seqs), "rejected": 0,
             "llm_calls": 0, "err_batches": 0, "scored": 0,
             "recovered_batches": 0, "retried_batches": 0,
             "unparsed_items": 0}
    if not seqs or not user_intent or not user_intent.strip():
        return seqs, stats, [], []

    
    replay_records: List[Dict] = []
    todo: List[str] = list(seqs)
    if _REPLAY is not None and stage is not None:
        todo = []
        for s in seqs:
            hit = _REPLAY.get((stage, gen, s))
            if hit is None:
                todo.append(s)
                continue
            replay_records.append({
                "seq": s,
                "pass": bool(hit.get("pass", True)),
                "score": hit.get("score"),
                "rule": hit.get("rule", ""),
                "evidence": hit.get("evidence", ""),
                "replay": True,
            })
        _REPLAY_STATS["hits"] += len(replay_records)
        _REPLAY_STATS["misses"] += len(todo)
    stats["replay_hits"] = len(replay_records)
    stats["replay_misses"] = len(todo)

    if not todo:
        passed = [r["seq"] for r in replay_records if r["pass"]]
        stats["passed"] = len(passed)
        stats["rejected"] = len(seqs) - len(passed)
        stats["scored"] = sum(1 for r in replay_records
                              if r["score"] is not None)
        return passed, stats, replay_records, []

    chain = _build_chain(_load_key(api_key_file), reasoning_effort)
    batches = [todo[i:i + batch_size] for i in range(0, len(todo), batch_size)]
    workers = max(1, min(int(max_workers), len(batches)))
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_safe, chain, b, user_intent)
                       for b in batches]
            results = [f.result() for f in futures]
    else:
        results = [_safe(chain, b, user_intent) for b in batches]

    passed: List[str] = []
    records: List[Dict] = []
    responses: List[Dict] = []
    for idx, res in enumerate(results):
        stats["llm_calls"] += 1
        mode = str(res.get("mode") or "")
        if "regex" in mode or "retry" in mode:
            stats["recovered_batches"] += 1
        if res.get("raw_retry"):
            stats["retried_batches"] += 1
        missing = res.get("missing") or []
        responses.append({
            "batch": idx,
            "n": len(res["batch"]),
            "err": res.get("err"),
            "mode": mode,
            "missing": len(missing),
            "raw": res.get("raw"),
            "raw_retry": res.get("raw_retry"),
        })
        if res.get("err"):
            stats["err_batches"] += 1
            stats["unparsed_items"] += len(res["batch"])
            passed.extend(res["batch"])
            records.extend({
                "seq": s, "pass": True, "score": None,
                "rule": "FAIL_OPEN", "evidence": str(res["err"])[:200],
            } for s in res["batch"])
        else:
            stats["unparsed_items"] += len(missing)
            passed.extend(res["passed"])
            records.extend(res["records"])
    stats["passed"] = len(passed)
    stats["rejected"] = len(seqs) - len(passed)
    stats["scored"] = sum(1 for r in records if r["score"] is not None)
    if replay_records:
        passed = [r["seq"] for r in replay_records
                  if r.get("pass")] + passed
        records = list(replay_records) + records
        stats["passed"] = len(passed)
        stats["rejected"] = len(seqs) - len(passed)
        stats["scored"] = sum(1 for r in records if r["score"] is not None)
    return passed, stats, records, responses