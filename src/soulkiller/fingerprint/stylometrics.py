from collections import Counter
import re
import statistics
from typing import Dict, List


COMMON_STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "you", "are", "was", "but", "have", "from", "not",
    "it", "on", "of", "is", "to", "in", "my", "at", "or", "if", "so", "be", "do", "we", "he", "me",
    "an", "as", "by", "up", "can", "all", "out", "get", "got", "one", "just", "than", "then", "too",
    "its", "who", "how", "why", "what", "when", "where", "they", "them", "their", "there", "been",
    "into", "over", "only", "also", "more", "some", "very", "after", "about", "would", "could",
}


def _percentile(sorted_vals: List[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * (q / 100.0)
    lo, hi = int(idx), min(len(sorted_vals) - 1, int(idx) + 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (idx - lo)


def extract_stylometric_fingerprint(examples: List[Dict]) -> Dict:
    """
    Extracts an empirical stylometric & lexical profile from the target user's real turns.
    Used for verifiable GRPO cadence, punctuation, length, and vocabulary ceiling rewards.
    """
    replies = [ex["ground_truth_reply"] for ex in examples if not ex.get("is_ood_synthetic")]
    if not replies:
        raise ValueError("Cannot extract stylometric fingerprint from empty examples list.")

    char_lengths = sorted(float(len(r)) for r in replies)
    word_counts = sorted(float(len(r.split())) for r in replies)
    burst_lines = [r.count("\n") + 1 for r in replies]

    alpha_starts = [r for r in replies if r and r[0].isalpha()]
    lowercase_start_rate = (
        sum(1 for r in alpha_starts if r[0].islower()) / max(1, len(alpha_starts))
    )
    all_alpha = [c for r in replies for c in r if c.isalpha()]
    lowercase_char_ratio = sum(1 for c in all_alpha if c.islower()) / max(1, len(all_alpha))

    ends_with_period_rate = sum(1 for r in replies if r.rstrip().endswith(".")) / len(replies)
    em_dash_rate = sum(1 for r in replies if "—" in r) / len(replies)
    bullet_list_rate = sum(1 for r in replies if re.search(r"(^|\n)\s*[-*•]\s+", r)) / len(replies)
    code_fence_rate = sum(1 for r in replies if "```" in r) / len(replies)
    multi_line_burst_rate = sum(1 for n in burst_lines if n >= 2) / len(burst_lines)

    token_counts = Counter()
    char_trigrams = Counter()
    personal_vocab = set()
    for r in replies:
        low = r.lower()
        tokens = re.findall(r"[a-z0-9']+", low)
        token_counts.update(tokens)
        personal_vocab.update(tokens)
        padded = f" {low} "
        for i in range(len(padded) - 2):
            char_trigrams[padded[i:i+3]] += 1

    signature_tokens = [
        tok for tok, _ in token_counts.most_common(120)
        if tok not in COMMON_STOPWORDS and len(tok) >= 2
    ][:45]

    top_trigrams = {tg for tg, _ in char_trigrams.most_common(250)}

    return {
        "median_chars": float(statistics.median(char_lengths)),
        "iqr_chars": float(_percentile(char_lengths, 75) - _percentile(char_lengths, 25) + 20.0),
        "median_words": float(statistics.median(word_counts)),
        "lowercase_start_rate": float(lowercase_start_rate),
        "lowercase_char_ratio": float(lowercase_char_ratio),
        "ends_with_period_rate": float(ends_with_period_rate),
        "em_dash_rate": float(em_dash_rate),
        "bullet_list_rate": float(bullet_list_rate),
        "code_fence_rate": float(code_fence_rate),
        "multi_line_burst_rate": float(multi_line_burst_rate),
        "signature_tokens": signature_tokens,
        "top_trigrams": top_trigrams,
        "personal_vocab": personal_vocab,
    }
