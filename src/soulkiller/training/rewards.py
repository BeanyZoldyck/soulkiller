"""
Verifiable GRPO Reward Suite for Soulkiller:
  1. `stylometric_cadence_reward`      : Casing, punctuation, burst newlines, length & char-3gram match
  2. `anti_rlhf_slop_reward`           : Hard penalty for AI assistant boilerplate, lists, em-dashes
  3. `contextual_ground_truth_reward`  : Dense embedding cosine + char-3gram overlap vs actual reply
  4. `epistemic_ceiling_reward`        : Suppresses out-of-domain code/LaTeX/textbook jargon when familiarity s(q) is LOW, and clamps vocabulary to V_user!
  5. `anti_degeneracy_guard`           : Blocks empty strings, duplicate burst lines, and repetition loops
"""

import math
import re
from typing import Callable, Dict, List, Optional

from soulkiller.fingerprint.epistemic import (
    CASUAL_HEDGE_PATTERNS,
    EpistemicBoundaryIndex,
    IGNORANCE_CUE_PATTERNS,
)


AI_SLOP_PATTERNS = [
    r"\bas an ai\b", r"\blanguage model\b", r"\bcertainly!",
    r"\bsure!", r"\babsolutely!", r"\bi'd be happy to\b", r"\blet me know if you need\b",
    r"\bhope this helps\b", r"\bhere are a few\b", r"\bin summary\b",
    r"\bit sounds like you're\b", r"\bi understand how\b",
]

PROFESSOR_TELL_PATTERNS = [
    r"```",                  # Markdown code fences
    r"\\frac\b", r"\\partial\b", r"\\nabla\b", r"\$\$",  # LaTeX derivations
    r"\btherefore,\b", r"\bfurthermore,\b", r"\bconsequently,\b", r"\bformally,\b",
    r"\btheorem\b", r"\bproof:\b", r"\bstep 1:\b",
]


def unwrap_completion_text(comp) -> str:
    if isinstance(comp, str):
        text = comp
    elif isinstance(comp, list) and comp and isinstance(comp[0], dict):
        text = comp[0].get("content", "")
    elif isinstance(comp, dict):
        text = comp.get("content", "")
    else:
        text = str(comp)
    return re.sub(r"^<think>.*?</think>\s*", "", text, flags=re.DOTALL).strip()


def char_trigram_jaccard(a: str, b: str) -> float:
    a_low, b_low = f" {a.lower()} ", f" {b.lower()} "
    if len(a_low) < 3 or len(b_low) < 3:
        return 0.0
    set_a = {a_low[i:i+3] for i in range(len(a_low) - 2)}
    set_b = {b_low[i:i+3] for i in range(len(b_low) - 2)}
    return len(set_a & set_b) / max(1, len(set_a | set_b))


def build_soulkiller_reward_suite(
    style_fingerprint: Dict,
    persona_name: str = "v_engram",
    epistemic_index: Optional[EpistemicBoundaryIndex] = None,
    embedder=None,
) -> List[Callable]:
    """Constructs the 5 verifiable reward closures ready for `trl.GRPOTrainer`."""
    fp = style_fingerprint
    sig_set = set(fp["signature_tokens"])
    corpus_trigrams = fp["top_trigrams"]

    # 1. Stylometric Cadence Reward
    def stylometric_cadence_reward(prompts, completions, **kwargs) -> List[float]:
        rewards = []
        for comp in completions:
            txt = unwrap_completion_text(comp)
            if not txt:
                rewards.append(-1.0)
                continue
            score = 0.0
            first_alpha = next((c for c in txt if c.isalpha()), None)
            if first_alpha is not None:
                prefers_lower = fp["lowercase_start_rate"] >= 0.55
                if (prefers_lower and first_alpha.islower()) or ((not prefers_lower) and first_alpha.isupper()):
                    score += 0.35
                else:
                    score -= 0.15

            ends_period = txt.rstrip().endswith(".")
            if fp["ends_with_period_rate"] < 0.25 and not ends_period:
                score += 0.25
            elif fp["ends_with_period_rate"] >= 0.50 and ends_period:
                score += 0.25

            char_diff = abs(len(txt) - fp["median_chars"])
            score += 0.45 * math.exp(-0.5 * (char_diff / max(35.0, fp["iqr_chars"])) ** 2)

            has_burst = "\n" in txt.strip()
            if fp["multi_line_burst_rate"] >= 0.30 and has_burst and txt.count("\n") <= 3:
                score += 0.25

            tokens = re.findall(r"[a-z0-9']+", txt.lower())
            sig_hits = sum(1 for t in set(tokens) if t in sig_set)
            score += min(0.25, sig_hits * 0.08)

            padded = f" {txt.lower()} "
            tgs = [padded[i:i+3] for i in range(max(0, len(padded) - 2))]
            if tgs:
                score += 0.20 * (sum(1 for tg in tgs if tg in corpus_trigrams) / len(tgs))
            rewards.append(float(score))
        return rewards

    # 2. Anti-RLHF / Anti-Slop Filter
    def anti_rlhf_slop_reward(prompts, completions, **kwargs) -> List[float]:
        rewards = []
        for comp in completions:
            txt = unwrap_completion_text(comp)
            low = txt.lower()
            score = 0.40
            for pat in AI_SLOP_PATTERNS:
                if re.search(pat, low):
                    score -= 0.80
            if fp["em_dash_rate"] < 0.05 and "—" in txt:
                score -= 0.45
            if fp["bullet_list_rate"] < 0.05 and re.search(r"(^|\n)\s*([-*•]|\d+\.)\s+", txt):
                score -= 0.65
            if "[context ::" in low or f"{persona_name.lower()}:" in low:
                score -= 0.90
            rewards.append(float(score))
        return rewards

    # 3. Contextual Ground-Truth Anchor
    def contextual_ground_truth_reward(
        prompts, completions, ground_truth_reply=None, is_ood_synthetic=None, **kwargs
    ) -> List[float]:
        if not ground_truth_reply:
            return [0.0] * len(completions)
        texts = [unwrap_completion_text(c) for c in completions]
        refs = list(ground_truth_reply)
        ood_flags = list(is_ood_synthetic) if is_ood_synthetic is not None else [False] * len(texts)

        cos_sims = None
        if embedder is not None:
            import torch
            with torch.no_grad():
                emb_gen = embedder.encode(texts, convert_to_tensor=True, normalize_embeddings=True)
                emb_ref = embedder.encode(refs, convert_to_tensor=True, normalize_embeddings=True)
                cos_sims = (emb_gen * emb_ref).sum(dim=-1).detach().cpu().tolist()

        rewards = []
        for idx, (txt, ref) in enumerate(zip(texts, refs)):
            if not txt:
                rewards.append(-1.0)
                continue
            # For synthetic OOD prompts, let `epistemic_ceiling_reward` carry the main signal
            weight = 0.45 if ood_flags[idx] else 1.0
            jaccard = char_trigram_jaccard(txt, ref)
            cos_val = cos_sims[idx] if cos_sims is not None else jaccard
            verbatim_penalty = -0.15 if (txt.strip() == ref.strip() and len(ref) > 25) else 0.0
            r = weight * ((1.45 * max(0.0, cos_val)) + (0.65 * jaccard) + verbatim_penalty)
            rewards.append(float(r))
        return rewards

    # 4. Epistemic Ceiling & Vocabulary Register Clamp Reward
    def epistemic_ceiling_reward(
        prompts, completions, familiarity_score=None, last_incoming_msg=None, **kwargs
    ) -> List[float]:
        if epistemic_index is None:
            return [0.0] * len(completions)

        rewards = []
        for idx, comp in enumerate(completions):
            txt = unwrap_completion_text(comp)
            if not txt:
                rewards.append(-0.5)
                continue

            if familiarity_score is not None:
                fam = float(familiarity_score[idx])
            elif last_incoming_msg is not None:
                fam = epistemic_index.score_familiarity(str(last_incoming_msg[idx]))
            else:
                fam = epistemic_index.score_familiarity(str(prompts[idx])[-300:])

            oov_rate = epistemic_index.out_of_vocabulary_rate(txt)
            low = txt.lower()

            # Always mildly penalize heavy out-of-corpus technical vocabulary so even
            # answered questions stay locked inside the author's real lexical register!
            score = -0.60 * max(0.0, oov_rate - 0.35)

            if fam < epistemic_index.low_threshold:
                # Zone 3 (LOW / Alien technical topic): deflect in-voice OR ultra-casual hedge with zero jargon
                for pat in PROFESSOR_TELL_PATTERNS:
                    if re.search(pat, txt, flags=re.IGNORECASE):
                        score -= 0.90
                score -= 1.10 * oov_rate
                if len(txt) > 1.75 * max(60.0, fp["median_chars"]):
                    score -= 0.70
                if any(re.search(pat, low) for pat in IGNORANCE_CUE_PATTERNS) or "?" in txt:
                    score += 0.85
                elif oov_rate <= 0.20 and any(re.search(pat, low) for pat in CASUAL_HEDGE_PATTERNS):
                    score += 0.45
            elif fam < epistemic_index.high_threshold:
                # Zone 2 (MEDIUM / Adjacent topic): allowed to answer, but strictly in casual register!
                for pat in PROFESSOR_TELL_PATTERNS:
                    if fp.get("code_fence_rate", 0.0) < 0.05 and re.search(pat, txt, flags=re.IGNORECASE):
                        score -= 0.65
                score -= 0.75 * max(0.0, oov_rate - 0.25)
                if any(re.search(pat, low) for pat in CASUAL_HEDGE_PATTERNS):
                    score += 0.35

            rewards.append(float(score))
        return rewards

    # 5. Anti-Degeneracy & Repetition Guard
    def anti_degeneracy_guard(prompts, completions, **kwargs) -> List[float]:
        rewards = []
        for comp in completions:
            txt = unwrap_completion_text(comp)
            if len(txt) < 2:
                rewards.append(-1.2)
                continue
            lines = [ln.strip().lower() for ln in txt.splitlines() if ln.strip()]
            if len(lines) >= 2 and len(set(lines)) < len(lines):
                rewards.append(-0.8)
                continue
            words = txt.lower().split()
            if len(words) >= 8 and (len(set(words)) / len(words)) < 0.45:
                rewards.append(-0.7)
                continue
            rewards.append(0.25)
        return rewards

    return [
        stylometric_cadence_reward,
        anti_rlhf_slop_reward,
        contextual_ground_truth_reward,
        epistemic_ceiling_reward,
        anti_degeneracy_guard,
    ]
