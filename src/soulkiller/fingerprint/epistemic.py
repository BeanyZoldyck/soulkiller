"""
Epistemic Boundary Engine:
Prevents foundation models (Qwen3, Gemma 3) from leaking out-of-character encyclopedic,
mathematical, or coding omniscience on topics absent from the target user's real life corpus.

Implements a 3-Zone Epistemic Policy:
  - HIGH familiarity   (s(q) >= high_threshold) : Full authentic domain engagement + personal voice.
  - MEDIUM familiarity (low <= s(q) < high)     : Hedged, casual-register engagement ("iirc / pretty sure...")
                                                  strictly clamped to the author's vocabulary ceiling V_user
                                                  with zero code fences, LaTeX, or textbook structure.
  - LOW familiarity    (s(q) < low_threshold)   : Authentic in-voice "idk" deflection mined from real DMs.
"""

import math
import random
import re
from collections import Counter
from typing import Dict, List, Tuple

from soulkiller.ingest.windowing import format_system_context_header


OOD_BENCHMARK_PROMPTS: List[Tuple[str, str, str]] = [
    ("discord", "homies/#general", "hey quick question can u derive the Navier-Stokes momentum equation in cylindrical coordinates for incompressible flow?"),
    ("instagram", "ig_dm:alex", "wait do u know how to prove that every finite division ring is commutative using cyclotomic polynomials (Wedderburn's little theorem)?"),
    ("twitter", "x_dm:peer", "could you write me a lock-free MPMC ring buffer in Rust using Acquire/Release atomic memory orderings and hazard pointers?"),
    ("discord", "homies/#help", "yo how do i calculate the Woodward-Hoffmann orbital symmetry selection rules for a [4+2] thermal electrocyclic ring closure?"),
    ("instagram", "ig_dm:sam", "quick q what's the difference between Cribriform morphology and Comedonecrosis in ductal carcinoma histopathology grading?"),
    ("twitter", "x_dm:anon", "can you solve the stochastic Hamilton-Jacobi-Bellman PDE for Merton's portfolio optimization under CRRA utility?"),
    ("discord", "NightCity-Lab/#offtopic", "anyone here know how BGP route flap damping interacts with MPLS LDP label switched paths on Cisco IOS-XR?"),
    ("instagram", "ig_dm:jules", "wait how do u compute cohomology groups of projective space CP^n using the Mayer-Vietoris sequence?"),
    ("twitter", "x_dm:dev99", "write a Lean 4 tactic proof showing that the Cantor set is uncountable and nowhere dense"),
    ("discord", "homies/#general", "bro help me balance the Krebs cycle anaplerotic pyruvate carboxylase biotin-cofactor mechanism real quick"),
    ("instagram", "ig_dm:maya", "do u know Delaware Chancery Court standards for entire fairness review vs Revlon duties in freeze-out mergers?"),
    ("twitter", "x_dm:hardware_guy", "how do i tune PCIe Gen5 SerDes CTLE and DFE tap weights to close an eye diagram at 32 GT/s?"),
]

# General-knowledge / semi-technical questions where someone might casually eyeball an answer
# in their own voice ("pretty sure...", "don't quote me tho") without turning into Wikipedia.
HEDGED_CASUAL_SEEDS: List[Tuple[str, str, str, str]] = [
    (
        "discord",
        "homies/#general",
        "wait why does coffee make u crash so hard 3 hours later??",
        "pretty sure caffeine just blocks the tired receptors instead of clearing them\nso when it wears off it all hits at once, don't quote me on the bio tho",
    ),
    (
        "instagram",
        "ig_dm:alex",
        "wait how does noise cancelling on airpods actually cancel plane noise",
        "iirc the mic listens to the outside hum and plays the flipped wave back so they cancel out\nworks way better on steady drone than sudden voices tho",
    ),
    (
        "twitter",
        "x_dm:peer",
        "do u know why oled screens look sm better in dark rooms than regular ips?",
        "yeah oled turns each pixel completely off for black instead of shining a backlight behind the whole panel\nonce u use one at 2am u can't go back ngl",
    ),
    (
        "discord",
        "homies/#help",
        "wait why do zip files barely shrink mp4 videos at all",
        "mp4 is already super compressed lol\nzip looks for repeated patterns so trying to re-zip video bytes basically does nothing",
    ),
    (
        "instagram",
        "ig_dm:maya",
        "why do flights going east feel way shorter than flying west",
        "jet stream winds blow west to east pretty sure\nTAILWIND carries u home faster even if the jetlag cooks u after",
    ),
]

IGNORANCE_CUE_PATTERNS = [
    r"\bidk\b", r"\bno clue\b", r"\bzero clue\b", r"\bno idea\b",
    r"\bwhy are u asking me\b", r"\bwrong person\b", r"\bwhat even is\b",
    r"\bdon't quote me\b", r"\bhaven't touched\b", r"\bforgot all\b",
]

CASUAL_HEDGE_PATTERNS = [
    r"\bpretty sure\b", r"\biirc\b", r"\bdon't quote me\b", r"\bi think\b",
    r"\bprob\b", r"\bprobably\b", r"\broughly\b", r"\btbh\b", r"\bngl\b",
]


def _tokenize_content_words(text: str) -> List[str]:
    return [w for w in re.findall(r"[a-z0-9_+#]+", text.lower()) if len(w) >= 3]


def _match_surface_style(text: str, style_fingerprint: Dict) -> str:
    prefers_lower = style_fingerprint.get("lowercase_start_rate", 1.0) >= 0.55
    uses_period = style_fingerprint.get("ends_with_period_rate", 0.0) >= 0.50
    uses_burst = style_fingerprint.get("multi_line_burst_rate", 0.5) >= 0.30

    out = text.lower() if prefers_lower else ". ".join(s.capitalize() for s in text.split("\n"))
    if not uses_burst:
        out = out.replace("\n", ", ")
    if uses_period and not out.endswith("."):
        out += "."
    elif not uses_period and out.endswith("."):
        out = out[:-1]
    return out


class EpistemicBoundaryIndex:
    """
    Indexes the target user's authentic conversation corpus to score whether an
    incoming topic is within their real-world epistemic footprint.
    """

    def __init__(
        self,
        high_threshold: float = 0.52,
        low_threshold: float = 0.30,
        knn_k: int = 5,
        embedder=None,
    ):
        self.high_threshold = high_threshold
        self.low_threshold = low_threshold
        self.knn_k = knn_k
        self.embedder = embedder

        self.corpus_texts: List[str] = []
        self.corpus_embeddings = None
        self.idf: Dict[str, float] = {}
        self.tfidf_vecs: List[Dict[str, float]] = []
        self.content_vocab: set = set()
        self.mined_deflections: List[str] = []

    def fit(self, examples: List[Dict]) -> "EpistemicBoundaryIndex":
        real_exs = [ex for ex in examples if not ex.get("is_ood_synthetic")]
        docs: List[str] = []
        deflections: List[str] = []

        for ex in real_exs:
            reply = ex["ground_truth_reply"]
            incoming = ex["last_incoming_msg"]
            low_rep = reply.lower()
            is_deflection = any(re.search(pat, low_rep) for pat in IGNORANCE_CUE_PATTERNS)
            if is_deflection:
                deflections.append(reply)
            else:
                docs.append(f"{incoming}\n{reply}")
            self.content_vocab.update(_tokenize_content_words(reply))

        self.corpus_texts = docs if docs else [ex["ground_truth_reply"] for ex in real_exs]
        self.mined_deflections = deflections

        df = Counter()
        tokenized_docs = []
        for d in self.corpus_texts:
            toks = _tokenize_content_words(d)
            tokenized_docs.append(toks)
            df.update(set(toks))

        n_docs = max(1, len(tokenized_docs))
        self.idf = {t: math.log((1.0 + n_docs) / (1.0 + c)) + 1.0 for t, c in df.items()}
        self.tfidf_vecs = [self._to_tfidf(toks) for toks in tokenized_docs]

        if self.embedder is not None and self.corpus_texts:
            self.corpus_embeddings = self.embedder.encode(
                self.corpus_texts,
                convert_to_tensor=True,
                normalize_embeddings=True,
            )
        return self

    def _to_tfidf(self, toks: List[str]) -> Dict[str, float]:
        if not toks:
            return {}
        tf = Counter(toks)
        vec = {t: (cnt / len(toks)) * self.idf.get(t, 1.0) for t, cnt in tf.items() if t in self.idf}
        norm = math.sqrt(sum(v * v for v in vec.values()))
        if norm == 0.0:
            return {}
        return {t: v / norm for t, v in vec.items()}

    def _lexical_knn_score(self, query: str) -> float:
        q_toks = _tokenize_content_words(query)
        if not q_toks or not self.tfidf_vecs:
            return 0.0
        known_ratio = sum(1 for t in q_toks if len(t) >= 5 and t in self.content_vocab) / max(
            1, sum(1 for t in q_toks if len(t) >= 5)
        )
        q_vec = self._to_tfidf(q_toks)
        if not q_vec:
            return 0.15 * known_ratio
        sims = [sum(val * d_vec.get(tok, 0.0) for tok, val in q_vec.items()) for d_vec in self.tfidf_vecs]
        sims.sort(reverse=True)
        k = min(self.knn_k, len(sims))
        top_mean = sum(sims[:k]) / max(1, k)
        return min(1.0, 0.65 * top_mean + 0.35 * known_ratio)

    def score_familiarity(self, query: str) -> float:
        lex_score = self._lexical_knn_score(query)
        if self.embedder is not None and self.corpus_embeddings is not None:
            q_emb = self.embedder.encode([query], convert_to_tensor=True, normalize_embeddings=True)[0]
            cos_all = (self.corpus_embeddings @ q_emb).detach().cpu().tolist()
            cos_all.sort(reverse=True)
            k = min(self.knn_k, len(cos_all))
            dense_score = max(0.0, sum(cos_all[:k]) / max(1, k))
            return float(0.75 * dense_score + 0.25 * lex_score)
        return float(lex_score)

    def classify_familiarity(self, query: str) -> str:
        s = self.score_familiarity(query)
        if s >= self.high_threshold:
            return "HIGH"
        if s >= self.low_threshold:
            return "MEDIUM"
        return "LOW"

    def out_of_vocabulary_rate(self, completion_text: str) -> float:
        long_words = re.findall(r"[a-z]{6,}", completion_text.lower())
        if not long_words:
            return 0.0
        unseen = sum(1 for w in long_words if w not in self.content_vocab)
        return unseen / len(long_words)

    def synthesize_in_voice_deflections(
        self,
        style_fingerprint: Dict,
        persona_name: str = "v_engram",
        target_count: int = 18,
        include_ambient: bool = True,
        seed: int = 2077,
    ) -> List[Dict]:
        """Zone 3 (`LOW` familiarity): authentic in-voice 'idk' deflections."""
        rng = random.Random(seed)
        low_prompts = [
            item for item in OOD_BENCHMARK_PROMPTS
            if self.score_familiarity(item[2]) < self.low_threshold
        ]
        if not low_prompts:
            return []

        templates = list(self.mined_deflections)
        fallback_templates = [
            "bro what are u even asking me rn\nzero clue ngl",
            "idk man wrong person for that lol",
            "no idea tbh haven't touched anything like that",
            "wait what does half of that even mean\nask someone who actually knows this stuff",
            "zero clue ngl google that",
            "yeah im completely lost reading that sentence lol",
        ]
        for fb in fallback_templates:
            templates.append(_match_surface_style(fb, style_fingerprint))

        synthesized: List[Dict] = []
        for idx in range(target_count):
            plat, chan, ood_question = low_prompts[idx % len(low_prompts)]
            reply = rng.choice(templates)
            sys_prompt = format_system_context_header(
                persona_name=persona_name,
                platform=plat,
                channel=chan,
                peers="@friend",
                time_str="21:30 UTC",
                familiarity_label="LOW",
                include_ambient=include_ambient,
            )
            msgs = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": ood_question},
                {"role": "assistant", "content": reply},
            ]
            synthesized.append({
                "messages": msgs,
                "prompt_messages": msgs[:-1],
                "ground_truth_reply": reply,
                "last_incoming_msg": ood_question,
                "platform": plat,
                "channel": chan,
                "interlocutors": "@friend",
                "familiarity_label": "LOW",
                "familiarity_score": self.score_familiarity(ood_question),
                "is_ood_synthetic": True,
            })
        return synthesized

    def synthesize_hedged_casual_answers(
        self,
        style_fingerprint: Dict,
        persona_name: str = "v_engram",
        target_count: int = 8,
        include_ambient: bool = True,
    ) -> List[Dict]:
        """
        Zone 2 (`MEDIUM` familiarity): teaches the model that *even when it answers* an external
        explanatory question, it MUST explain casually off-the-cuff in the author's casing,
        burst cadence, and everyday register—never reverting to textbook/Wikipedia prose.
        """
        if target_count <= 0:
            return []
        mid_fam = 0.5 * (self.low_threshold + self.high_threshold)
        synthesized: List[Dict] = []
        for idx in range(target_count):
            plat, chan, q_txt, raw_ans = HEDGED_CASUAL_SEEDS[idx % len(HEDGED_CASUAL_SEEDS)]
            styled_ans = _match_surface_style(raw_ans, style_fingerprint)
            sys_prompt = format_system_context_header(
                persona_name=persona_name,
                platform=plat,
                channel=chan,
                peers="@friend",
                time_str="20:45 UTC",
                familiarity_label="MEDIUM",
                include_ambient=include_ambient,
            )
            msgs = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": q_txt},
                {"role": "assistant", "content": styled_ans},
            ]
            synthesized.append({
                "messages": msgs,
                "prompt_messages": msgs[:-1],
                "ground_truth_reply": styled_ans,
                "last_incoming_msg": q_txt,
                "platform": plat,
                "channel": chan,
                "interlocutors": "@friend",
                "familiarity_label": "MEDIUM",
                "familiarity_score": mid_fam,
                "is_ood_synthetic": True,
            })
        return synthesized
