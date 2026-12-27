"""
Privacy & Secret Redaction Engine for Personal DM Corpora.

Before post-training on years of personal DMs, scrubs accidental secrets
(API keys, bearer tokens, private keys, Luhn-verified credit cards, SSNs,
phone numbers, email addresses, and private invite links) without damaging
casual texting numbers, gaming scores ('3-17'), timestamps ('8:05'), or slang.
"""

import re
from typing import Dict, Tuple


SECRET_PATTERNS = [
    (re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----", re.DOTALL), "[REDACTED_KEY]"),
    (re.compile(r"\b(?:sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{25,}|github_pat_[A-Za-z0-9_]{30,}|AIza[0-9A-Za-z_-]{35}|xox[baprs]-[A-Za-z0-9-]{20,})\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\beyJ[A-Za-z0-9_-]{15,}\.[A-Za-z0-9_-]{15,}\.[A-Za-z0-9_-]{15,}\b"), "[REDACTED_JWT]"),
    (re.compile(r"\b(?:discord\.gg|discordapp\.com/invite)/[A-Za-z0-9-]+\b", re.IGNORECASE), "[REDACTED_INVITE]"),
]

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
SSN_RE = re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")

# Requires clear phone formatting (country code or area-code parens/separators) so plain integers aren't hit
PHONE_RE = re.compile(
    r"(?<!\w)(?:\+\d{1,3}[\s.-]?)?(?:\(\d{3}\)[\s.-]?|\b\d{3}[\s.-])\d{3}[\s.-]\d{4}\b"
)

CANDIDATE_CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")


def _passes_luhn(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or len(set(digits)) == 1:
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        n = ord(ch) - 48
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def scrub_sensitive_text(text: str, enabled: bool = True) -> Tuple[str, Dict[str, int]]:
    """
    Returns `(scrubbed_text, counts_by_category)`.
    Safe to run across millions of DM lines in seconds.
    """
    stats: Dict[str, int] = {}
    if not enabled or not text:
        return text, stats

    out = text
    for pat, repl in SECRET_PATTERNS:
        out, n = pat.subn(repl, out)
        if n:
            stats["secrets"] = stats.get("secrets", 0) + n

    out, n_email = EMAIL_RE.subn("[REDACTED_EMAIL]", out)
    if n_email:
        stats["emails"] = n_email

    out, n_ssn = SSN_RE.subn("[REDACTED_SSN]", out)
    if n_ssn:
        stats["ssns"] = n_ssn

    def _replace_card(match: re.Match) -> str:
        raw = match.group(0)
        digits = re.sub(r"\D", "", raw)
        if _passes_luhn(digits):
            stats["cards"] = stats.get("cards", 0) + 1
            return "[REDACTED_CARD]"
        return raw

    out = CANDIDATE_CARD_RE.sub(_replace_card, out)

    out, n_phone = PHONE_RE.subn("[REDACTED_PHONE]", out)
    if n_phone:
        stats["phones"] = n_phone

    return out, stats
