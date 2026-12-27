import json
import tempfile
import unittest
from pathlib import Path

from soulkiller.fingerprint.epistemic import EpistemicBoundaryIndex
from soulkiller.fingerprint.stylometrics import extract_stylometric_fingerprint
from soulkiller.ingest.parsers import discover_and_load_exports, fix_meta_mojibake
from soulkiller.ingest.synthetic import generate_synthetic_soulkiller_corpus
from soulkiller.ingest.windowing import build_contextual_conversations
from soulkiller.training.rewards import build_soulkiller_reward_suite


class TestSoulkillerPipeline(unittest.TestCase):
    def test_meta_mojibake_and_multiplatform_parsers(self):
        self.assertEqual(fix_meta_mojibake("yo \u00f0\u009f\u0092\u0080"), "yo 💀")

        with tempfile.TemporaryDirectory() as tmpdir:
            ig_data = {
                "participants": [{"name": "maya"}, {"name": "v_engram"}],
                "title": "maya",
                "messages": [
                    {"sender_name": "maya", "timestamp_ms": 1762000000000, "content": "yo \u00f0\u009f\u0092\u0080"},
                    {"sender_name": "v_engram", "timestamp_ms": 1762000015000, "content": "wait what happened"},
                    {"sender_name": "v_engram", "timestamp_ms": 1762000030000, "content": "send link rn"},
                ],
            }
            Path(tmpdir, "message_1.json").write_text(json.dumps(ig_data), encoding="utf-8")

            dc_data = {
                "guild": {"name": "Lab"},
                "channel": {"id": "10", "name": "dev"},
                "messages": [
                    {"id": "1", "type": "Default", "timestamp": "2026-11-02T10:00:00Z", "author": {"name": "kira"}, "content": "node up?"},
                    {"id": "2", "type": "Reply", "timestamp": "2026-11-02T10:00:20Z", "author": {"name": "v_engram"}, "reference": {"messageId": "1"}, "content": "yep restarted"},
                ],
            }
            Path(tmpdir, "discord_dev.json").write_text(json.dumps(dc_data), encoding="utf-8")

            tw_js = "window.YTD.direct_messages.part0 = " + json.dumps([
                {"dmConversation": {"conversationId": "1-2", "messages": [
                    {"messageCreate": {"senderId": "peer", "createdAt": "2026-11-03T12:00:00.000Z", "text": "nice thread"}},
                    {"messageCreate": {"senderId": "v_engram", "createdAt": "2026-11-03T12:00:40.000Z", "text": "appreciate it"}},
                ]}}
            ])
            Path(tmpdir, "direct-messages.js").write_text(tw_js, encoding="utf-8")

            msgs = discover_and_load_exports(tmpdir, {"v_engram"})
            self.assertEqual(len(msgs), 7)

            windows = build_contextual_conversations(msgs, persona_name="v_engram", burst_merge_sec=180)
            self.assertEqual(len(windows), 3)
            ig_win = [w for w in windows if w["platform"] == "instagram"][0]
            self.assertEqual(ig_win["ground_truth_reply"], "wait what happened\nsend link rn")
            self.assertEqual(ig_win["last_incoming_msg"], "yo 💀")

    def test_epistemic_boundary_and_grpo_rewards(self):
        raw = generate_synthetic_soulkiller_corpus("v_engram", n_repeats=4)
        windows = build_contextual_conversations(raw, persona_name="v_engram")
        fp = extract_stylometric_fingerprint(windows)

        epi = EpistemicBoundaryIndex(high_threshold=0.45, low_threshold=0.22).fit(windows)

        in_domain_q = "wait are u still doing that layer-freezing rslora thing on qwen?"
        alien_q = "derive the Navier-Stokes momentum equation in cylindrical coordinates for incompressible flow"

        s_in = epi.score_familiarity(in_domain_q)
        s_out = epi.score_familiarity(alien_q)
        self.assertGreater(s_in, s_out)
        self.assertLess(s_out, epi.low_threshold)

        ood_pairs = epi.synthesize_in_voice_deflections(fp, persona_name="v_engram", target_count=6)
        self.assertEqual(len(ood_pairs), 6)
        self.assertTrue(all(ex["familiarity_label"] == "LOW" for ex in ood_pairs))

        rewards = build_soulkiller_reward_suite(fp, persona_name="v_engram", epistemic_index=epi)
        r_style, r_slop, _, r_epistemic, r_deg = rewards

        in_voice_idk = "bro what are u even asking me rn\nzero clue ngl"
        professor_leak = (
            "Certainly! To derive the Navier-Stokes momentum equation in cylindrical coordinates, "
            "Therefore, apply the divergence theorem:\n```python\n# Navier-Stokes solver\n```\n"
            "$$\\frac{\\partial u}{\\partial t} + u \\cdot \\nabla u = -\\nabla p$$"
        )

        prompts = [alien_q, alien_q]
        completions = [in_voice_idk, professor_leak]

        style_scores = r_style(prompts, completions)
        slop_scores = r_slop(prompts, completions)
        epi_scores = r_epistemic(prompts, completions, familiarity_score=[s_out, s_out])
        deg_scores = r_deg(prompts, [in_voice_idk, "ok\nok"])

        self.assertGreater(style_scores[0], style_scores[1])
        self.assertGreater(slop_scores[0], slop_scores[1])
        self.assertGreater(epi_scores[0], epi_scores[1] + 2.0)
        self.assertGreater(deg_scores[0], deg_scores[1])


if __name__ == "__main__":
    unittest.main()
