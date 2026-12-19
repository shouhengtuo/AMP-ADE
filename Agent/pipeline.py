


import logging as _logging
import os
import shutil
import subprocess
import tempfile
import threading
from typing import Callable, Dict, List, Optional

_logging.disable(_logging.ERROR)

import config
import memory

ProgressCB = Callable[[str, str], None]


def _noop(stage: str, detail: str) -> None:
    pass


def _shq(s: str) -> str:
    
    return "'" + str(s).replace("'", "'\\''") + "'"


def _ea_main_path() -> str:
    
    return os.path.abspath(os.path.join(
        os.path.dirname(__file__), "..", "evolution", "main.py"))


def _build_ea_command(output_dir: str,
                      gen_cfg: Dict,
                      structured: Optional[Dict] = None,
                      init_reference: str = "",
                      user_intent: str = "") -> str:
    
    structured = structured or {}
    ned_cfg = structured.get("ned_config", {}) or {}
    phychem_cfg = structured.get("phychem_config", {}) or {}
    weights = gen_cfg.get("weights") or {}

    evo_cmd = (
        f"{config.CONDA_BASE}/envs/{config.EA_ENV}/bin/python -u "
        f"{_ea_main_path()} -o {output_dir} "
        f"--pop-size {gen_cfg['pop_size']} "
        f"--generations {gen_cfg['evo_generations']} "
        f"--weight-toxin {weights.get('toxin', 1.0)} "
        f"--weight-hemo {weights.get('hemo', 1.0)} "
        f"--weight-activity {weights.get('activity', 1.0)} "
        f"--replenish-max-iter {gen_cfg.get('replenish_max_iter', 2)} "
        f"--llm-batch-size {gen_cfg.get('llm_batch_size', 25)}"
    )
    if gen_cfg.get("diffusion_offspring"):
        evo_cmd += f" --children-per-species {gen_cfg['diffusion_offspring']}"
    if phychem_cfg.get("range"):
        evo_cmd += f" --phychem-range {_shq(phychem_cfg['range'])}"
    if ned_cfg.get("threshold") is not None:
        evo_cmd += f" --ned-threshold {ned_cfg['threshold']}"
    if init_reference:
        evo_cmd += f" --init-reference {_shq(init_reference)}"
    if user_intent:
        evo_cmd += f" --user-intent {_shq(user_intent)}"
    evo_cmd += f" --detail {gen_cfg.get('stage_detail', 'sample')}"
    return evo_cmd


def _run_ea_subprocess(output_dir: str,
                       gen_cfg: Dict,
                       progress_cb: ProgressCB, timeout: int = 1200,
                       init_reference: str = "",
                       user_intent: str = "",
                       structured: Optional[Dict] = None) -> str:
    
    evo_main = _ea_main_path()
    evo_cmd = _build_ea_command(output_dir, gen_cfg, structured,
                                init_reference, user_intent)
    progress_cb("ea", evo_cmd[:160])

    ea_stdout_lines = []

    def _read_pipe(pipe, lines):
        for line in iter(pipe.readline, ""):
            print(line, end="", flush=True)
            lines.append(line)
            stripped = line.strip()
            if stripped.startswith("[STAGE:"):
                
                try:
                    inner = stripped[len("[STAGE:"):]
                    if "]" in inner:
                        name, detail = inner.split("]", 1)
                        progress_cb("ea", f"{name}: {detail.strip()}")
                    else:
                        progress_cb("ea", inner.strip())
                except Exception:
                    pass
            elif stripped.startswith(("[S0]", "[Gen ", "[Done]")):
                
                progress_cb("ea", stripped)
        pipe.close()

    env = {**os.environ, "TRANSFORMERS_VERBOSITY": "error",
           "PYTHONUNBUFFERED": "1"}
    proc = subprocess.Popen(
        evo_cmd, shell=True, executable="/bin/bash",
        cwd=os.path.dirname(evo_main),
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, env=env,
    )
    reader = threading.Thread(target=_read_pipe,
                              args=(proc.stdout, ea_stdout_lines))
    reader.start()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        reader.join()
        raise RuntimeError(f"Evolution timed out after {timeout}s")
    reader.join(timeout=5)
    ea_stdout = "".join(ea_stdout_lines)
    if proc.returncode != 0:
        raise RuntimeError(f"Evolution failed: {ea_stdout[-500:]}")
    return ea_stdout


def _parse_ea_results(output_dir: str) -> List[Dict]:
    
    import csv as _csv
    
    result_csv = os.path.join(output_dir, "artifacts", "run", "final",
                              "solutions.csv")
    pareto_front = []
    if not os.path.exists(result_csv):
        return pareto_front

    with open(result_csv, "r") as f:
        for row in _csv.DictReader(f):
            
            
            
            if row.get("Qualified", "Y") != "Y":
                continue
            pareto_front.append({
                "sequence": row["Sequence"],
                "toxin_p": float(row.get("ToxinCLF_P", row.get("ToxinPred", "nan"))),
                "hemo_p": float(row.get("HemoCLF_P", row.get("HemoPI2_HC50", "nan"))),
                "activity": float(row.get("Activity") or 0.5),
            })
    pareto_front.sort(key=lambda x: (-x["activity"], x["toxin_p"], x["hemo_p"]))
    return pareto_front


def run_design_pipeline(structured: Dict, requirements: Dict,
                        session_id: str = "", user_intent: str = "",
                        progress_cb: Optional[ProgressCB] = None) -> Dict:
    
    progress_cb = progress_cb or _noop
    gen_cfg = structured.get("generation_config", {})
    evo_gen = gen_cfg.get("evo_generations", 3)
    pop_size = gen_cfg.get("pop_size", 20)
    ea_timeout = gen_cfg.get("ea_timeout", 1200)

    print(f"[Pipeline] Parameters resolved; launching EA evolution (gen={evo_gen}, "
          f"pop={pop_size})...")
    progress_cb("ea", f"Parameters resolved -> starting EA (gen={evo_gen}, pop={pop_size})...")

    tmpdir = tempfile.mkdtemp(prefix="amp_pipeline_")
    try:
        output_evo = os.path.join(tmpdir, "evo_out")

        
        
        ref_seq = (requirements.get("reference_sequence") or "").strip()
        ned_ref = (structured.get("ned_config", {}) or {}).get("reference", "")
        init_reference = (ref_seq or ned_ref).strip()

        ea_stdout = _run_ea_subprocess(
            output_evo, gen_cfg, progress_cb,
            timeout=ea_timeout,
            init_reference=init_reference,
            user_intent=user_intent,
            structured=structured,
        )

        pareto_front = _parse_ea_results(output_evo)

        summary = {
            "pareto_front_size": len(pareto_front),
            "evo_generations": evo_gen,
            "population_size": pop_size,
            "structured": structured,
            "ea_output": ea_stdout,
        }

        if session_id:
            scores = {r["sequence"]: {
                "toxin_p": r["toxin_p"],
                "hemo_p": r["hemo_p"],
                "activity": r.get("activity", 0.5),
            } for r in pareto_front}
            memory.save_generation_data(
                session_id, "evo_result",
                [r["sequence"] for r in pareto_front], scores)

        progress_cb("done", f"Done! Pareto front: {len(pareto_front)} solutions")
        return {"pareto_front": pareto_front, "summary": summary}
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
