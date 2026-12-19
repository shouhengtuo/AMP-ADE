


from typing import Dict


def format_pipeline_report(conditions: Dict, result: Dict) -> str:
    
    summary = result.get("summary", {})
    pf = result.get("pareto_front", [])
    explanation = conditions.get("explanation", "")
    gen_cfg = conditions.get("generation_config", {})
    phychem_cfg = conditions.get("phychem_config", {})
    ned_cfg = conditions.get("ned_config", {})

    lines = [
        "## AMP Design Pipeline Complete",
        "",
        "### Pipeline Parameters",
        "| Parameter | Value |",
        "|------|--------|",
    ]
    lines.append(f"| Generations | {gen_cfg.get('evo_generations', '?')} |")
    lines.append(f"| Population size | {gen_cfg.get('pop_size', '?')} |")
    lines.append(f"| Weights | {gen_cfg.get('weights', 'equal')} |")
    lines.append(f"| Physicochemical range | {phychem_cfg.get('range') or 'unspecified'} |")
    lines.append(f"| nED threshold | {ned_cfg.get('threshold', 0.25)} |")
    lines.append(f"| Reference sequence | {ned_cfg.get('reference') or 'unspecified'} |")

    if explanation:
        lines.extend(["", f"> {explanation}"])

    lines.extend([
        "",
        "### Pipeline Statistics",
        f"- DAMP generated: {summary.get('damp_generated', '?')}",
        f"- Pareto front: {summary.get('pareto_front_size', '?')} solutions",
        f"- Generations: {summary.get('evo_generations', '?')}",
        "",
    ])

    ea_out = summary.get("ea_output", "")
    if ea_out:
        lines.extend([
            "### EA Log",
            "```",
            ea_out.strip()[-3000:],
            "```",
            "",
        ])

    if pf:
        lines.extend([
            "### Pareto Front (Top 10)",
            "",
            "| # | Sequence | ToxinCLF P ↓ | HemoCLF P ↓ | Activity ↑ |",
            "|---|------|--------------|-------------|------------|",
        ])
        for i, r in enumerate(pf[:10], 1):
            seq = r["sequence"]
            if len(seq) > 20:
                seq = seq[:17] + "..."
            lines.append(
                f"| {i} | `{seq}` | {r['toxin_p']:.4f} | "
                f"{r['hemo_p']:.4f} | {r.get('activity', 0):.4f} |"
            )
        lines.extend([
            "",
            "**Score notes**: ToxinCLF P(toxic, lower is better) | "
            "HemoCLF P(hemolytic, lower is better) | Activity(higher is better)",
        ])
    else:
        err = result.get("error", "")
        lines.extend(["", f"Pipeline error: {err}", "Check logs and retry."])

    return "\n".join(lines)
