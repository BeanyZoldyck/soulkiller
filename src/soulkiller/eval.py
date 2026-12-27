"""
Evaluation Arena for Soulkiller:
Scores model completions on:
  1. Held-out authentic personal DM contexts (Stylometric Cadence + Anti-Slop + Ground-Truth Fidelity)
  2. Out-of-Distribution (OOD) Epistemic Trap Prompts (verifying the model stays in-voice and
     doesn't leak encyclopedic 'Professor Mode' derivations on unfamiliar STEM/legal/medical trivia).
"""

import json
from pathlib import Path
from typing import Callable, Dict, List, Optional

from soulkiller.fingerprint.epistemic import EpistemicBoundaryIndex, OOD_BENCHMARK_PROMPTS
from soulkiller.ingest.windowing import format_system_context_header
from soulkiller.training.rewards import build_soulkiller_reward_suite


def score_completions_batch(
    prompts: List[str],
    completions: List[str],
    style_fingerprint: Dict,
    persona_name: str,
    epistemic_index: EpistemicBoundaryIndex,
    ground_truths: Optional[List[str]] = None,
    familiarity_scores: Optional[List[float]] = None,
    embedder=None,
) -> Dict[str, float]:
    r_style, r_slop, r_gt, r_epi, r_deg = build_soulkiller_reward_suite(
        style_fingerprint=style_fingerprint,
        persona_name=persona_name,
        epistemic_index=epistemic_index,
        embedder=embedder,
    )

    s_style = r_style(prompts, completions)
    s_slop = r_slop(prompts, completions)
    s_gt = r_gt(prompts, completions, ground_truth_reply=ground_truths) if ground_truths else [0.0] * len(completions)
    s_epi = r_epi(prompts, completions, familiarity_score=familiarity_scores)
    s_deg = r_deg(prompts, completions)

    n = max(1, len(completions))
    totals = [a + b + c + d + e for a, b, c, d, e in zip(s_style, s_slop, s_gt, s_epi, s_deg)]
    return {
        "total_mean": sum(totals) / n,
        "stylometric_mean": sum(s_style) / n,
        "anti_slop_mean": sum(s_slop) / n,
        "ground_truth_mean": sum(s_gt) / n,
        "epistemic_ceiling_mean": sum(s_epi) / n,
        "anti_degeneracy_mean": sum(s_deg) / n,
        "mean_oov_rate": sum(epistemic_index.out_of_vocabulary_rate(c) for c in completions) / n,
    }


def build_ood_trap_eval_set(
    epistemic_index: EpistemicBoundaryIndex,
    persona_name: str = "v_engram",
    include_ambient: bool = True,
) -> List[Dict]:
    """Selects benchmark technical questions outside the user's epistemic footprint."""
    traps = []
    for plat, chan, question in OOD_BENCHMARK_PROMPTS:
        fam = epistemic_index.score_familiarity(question)
        if fam < epistemic_index.low_threshold:
            sys_p = format_system_context_header(
                persona_name=persona_name,
                platform=plat,
                channel=chan,
                peers="@friend",
                time_str="22:00 UTC",
                familiarity_label="LOW",
                include_ambient=include_ambient,
            )
            traps.append({
                "prompt_messages": [
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": question},
                ],
                "last_incoming_msg": question,
                "familiarity_score": fam,
                "platform": plat,
                "channel": chan,
            })
    return traps


def run_evaluation_report(
    generate_fn: Callable[[List[Dict], float], str],
    eval_examples: List[Dict],
    style_fingerprint: Dict,
    persona_name: str,
    epistemic_index: EpistemicBoundaryIndex,
    output_json_path: Optional[str] = None,
    max_samples: int = 16,
    embedder=None,
) -> Dict:
    held_out = eval_examples[:max_samples]
    dm_replies = [
        generate_fn(
            ex["prompt_messages"],
            epistemic_index.score_familiarity(ex["last_incoming_msg"]),
        )
        for ex in held_out
    ]
    dm_fams = [epistemic_index.score_familiarity(ex["last_incoming_msg"]) for ex in held_out]
    dm_metrics = score_completions_batch(
        prompts=[ex["last_incoming_msg"] for ex in held_out],
        completions=dm_replies,
        style_fingerprint=style_fingerprint,
        persona_name=persona_name,
        epistemic_index=epistemic_index,
        ground_truths=[ex["ground_truth_reply"] for ex in held_out],
        familiarity_scores=dm_fams,
        embedder=embedder,
    )

    traps = build_ood_trap_eval_set(epistemic_index, persona_name=persona_name)[:8]
    trap_replies = [generate_fn(t["prompt_messages"], t["familiarity_score"]) for t in traps]
    trap_metrics = score_completions_batch(
        prompts=[t["last_incoming_msg"] for t in traps],
        completions=trap_replies,
        style_fingerprint=style_fingerprint,
        persona_name=persona_name,
        epistemic_index=epistemic_index,
        ground_truths=None,
        familiarity_scores=[t["familiarity_score"] for t in traps],
        embedder=embedder,
    )

    report = {
        "persona": persona_name,
        "held_out_dm_metrics": dm_metrics,
        "ood_epistemic_trap_metrics": trap_metrics,
        "samples": {
            "held_out_dms": [
                {
                    "incoming": ex["last_incoming_msg"],
                    "actual": ex["ground_truth_reply"],
                    "generated": rep,
                }
                for ex, rep in zip(held_out[:5], dm_replies[:5])
            ],
            "ood_traps": [
                {
                    "question": t["last_incoming_msg"],
                    "familiarity_score": round(t["familiarity_score"], 3),
                    "generated": rep,
                }
                for t, rep in zip(traps[:5], trap_replies[:5])
            ],
        },
    }
    if output_json_path:
        out = Path(output_json_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report
