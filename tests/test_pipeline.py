import ast
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from soulkiller.config import SoulkillerConfig
from soulkiller.eval import build_ood_trap_eval_set, score_completions_batch
from soulkiller.fingerprint.epistemic import EpistemicBoundaryIndex
from soulkiller.fingerprint.stylometrics import extract_stylometric_fingerprint
from soulkiller.ingest.drive_sync import extract_drive_id
from soulkiller.ingest.parsers import discover_and_load_exports, fix_meta_mojibake
from soulkiller.ingest.privacy import scrub_sensitive_text
from soulkiller.ingest.synthetic import generate_synthetic_soulkiller_corpus
from soulkiller.ingest.windowing import build_contextual_conversations
from soulkiller.modeling.loader import compute_layer_rank_schedule


REPO_ROOT = Path(__file__).resolve().parent.parent


class TestSoulkillerPipeline(unittest.TestCase):
    def test_yaml_config_and_drive_id_extraction(self):
        cfg = SoulkillerConfig.from_yaml(REPO_ROOT / "configs" / "default_soulkiller.yaml")
        self.assertEqual(cfg.persona.name, "v_engram")
        self.assertTrue(cfg.data.scrub_pii)
        self.assertEqual(cfg.model.rank_schedule, "ramp")
        self.assertEqual(
            extract_drive_id("https://drive.google.com/drive/folders/1AbCdEfGhIjKlMnOpQrStUvWxYz12345?usp=sharing"),
            "1AbCdEfGhIjKlMnOpQrStUvWxYz12345",
        )

    def test_depth_ramped_lora_schedule(self):
        cutoff, ranks = compute_layer_rank_schedule(num_layers=36, freeze_ratio=0.55, base_rank=32, schedule="ramp")
        self.assertEqual(cutoff, 20)
        self.assertTrue(all(ranks[i] == 0 for i in range(20)))
        self.assertEqual(ranks[20], 16)   # Bridge half-rank
        self.assertEqual(ranks[35], 32)   # Upper decode full-rank

    def test_pii_scrubber_preserves_slang_and_redacts_secrets(self):
        dirty = (
            "yo my test key is sk-proj1234567890abcdefghijklmno and email is test.user@gmail.com "
            "call me at (415) 555-2671 — also we went 3-17 at 8:05 lol"
        )
        clean, stats = scrub_sensitive_text(dirty, enabled=True)
        self.assertIn("[REDACTED_API_KEY]", clean)
        self.assertIn("[REDACTED_EMAIL]", clean)
        self.assertIn("[REDACTED_PHONE]", clean)
        # Must NOT clobber gaming scores or casual times!
        self.assertIn("3-17", clean)
        self.assertIn("8:05", clean)
        self.assertEqual(stats["secrets"], 1)
        self.assertEqual(stats["emails"], 1)
        self.assertEqual(stats["phones"], 1)

    def test_colab_notebook_ast_validity(self):
        nb_path = REPO_ROOT / "notebooks" / "soulkiller_engram_finetune.ipynb"
        self.assertTrue(nb_path.exists())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertGreaterEqual(len(code_cells), 10)
        for cell in code_cells:
            lines = [
                "pass" if ln.lstrip().startswith(("!", "%")) else ln
                for ln in "".join(cell["source"]).splitlines()
            ]
            ast.parse("\n".join(lines), filename=f"notebook_cell:{cell['id']}")

    def test_all_platforms_and_zip_archive_streaming(self):
        self.assertEqual(fix_meta_mojibake("yo \u00f0\u009f\u0092\u0080"), "yo 💀")

        with tempfile.TemporaryDirectory() as tmpdir:
            # 1. Put Instagram + Twitter `tweets.js` + dummy binary `.mp4` inside a `.zip` archive!
            zip_file = Path(tmpdir) / "drive_bundle_export.zip"
            ig_data = {
                "participants": [{"name": "maya"}, {"name": "v_engram"}],
                "title": "maya",
                "messages": [
                    {"sender_name": "maya", "timestamp_ms": 1762000000000, "content": "yo \u00f0\u009f\u0092\u0080"},
                    {"sender_name": "v_engram", "timestamp_ms": 1762000015000, "content": "wait what happened"},
                    {"sender_name": "v_engram", "timestamp_ms": 1762000030000, "content": "send link rn"},
                ],
            }
            tweets_js = "window.YTD.tweets.part0 = " + json.dumps([
                {"tweet": {"id_str": "100", "created_at": "Fri Nov 06 21:14:05 +0000 2026", "full_text": "shipping late layer rslora tn"}},
                {"tweet": {"id_str": "101", "created_at": "Fri Nov 06 21:16:00 +0000 2026", "full_text": "RT @someone: ignored retweet"}},
            ])
            with zipfile.ZipFile(zip_file, "w") as zf:
                zf.writestr("inbox/maya/message_1.json", json.dumps(ig_data))
                zf.writestr("data/tweets.js", tweets_js)
                zf.writestr("media/huge_video.mp4", b"\x00\x01BINARY_SKIP_ME")

            # 2. Discord GDPR single-user package with `channel.json`
            dc_pkg_dir = Path(tmpdir) / "c999"
            dc_pkg_dir.mkdir()
            (dc_pkg_dir / "channel.json").write_text(json.dumps({"id": "999", "name": "ml-rig", "guild": {"name": "Lab"}}))
            (dc_pkg_dir / "messages.json").write_text(json.dumps([
                {"ID": "1", "Timestamp": "2026-11-02 10:00:00", "Contents": "killed the zombie container"},
                {"ID": "2", "Timestamp": "2026-11-02 10:00:20", "Contents": "vram is clear now"},
            ]))

            # 3. Telegram polymorphic `result.json`
            tg_data = {
                "name": "aris",
                "type": "personal_chat",
                "id": 777,
                "messages": [
                    {"type": "message", "date_unixtime": "1762100000", "from": "aris", "text": "u testing gemma 3?"},
                    {"type": "message", "date_unixtime": "1762100025", "from": "v_engram", "text": ["yeah ", {"type": "code", "text": "4b"}, " flies on t4"]},
                ],
            }
            Path(tmpdir, "telegram_result.json").write_text(json.dumps(tg_data), encoding="utf-8")

            # 4. WhatsApp `_chat.txt`
            wa_txt = (
                "[11/04/26, 20:10:00] leo: hop on val?\n"
                "[11/04/26, 20:10:30] v_engram: gimme 10 mins\n"
                "[11/04/26, 20:10:45] v_engram: <Media omitted>\n"
            )
            Path(tmpdir, "_chat.txt").write_text(wa_txt, encoding="utf-8")

            msgs = discover_and_load_exports(tmpdir, {"v_engram"}, default_self_name="v_engram")
            platforms = {m.platform for m in msgs}
            self.assertEqual(platforms, {"instagram", "twitter", "discord", "telegram", "whatsapp"})

            # Verify binary mp4 was NOT unpacked into `.extracted_zips`
            extracted_files = list((Path(tmpdir) / ".extracted_zips").rglob("*"))
            self.assertFalse(any(p.suffix == ".mp4" for p in extracted_files))

            windows = build_contextual_conversations(msgs, persona_name="v_engram", burst_merge_sec=180)
            self.assertEqual(len(windows), 5)

    def test_3zone_epistemic_boundary_and_grpo_rewards(self):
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

        hedged_pairs = epi.synthesize_hedged_casual_answers(fp, persona_name="v_engram", target_count=4)
        self.assertEqual(len(hedged_pairs), 4)
        self.assertTrue(all(ex["familiarity_label"] == "MEDIUM" for ex in hedged_pairs))

        traps = build_ood_trap_eval_set(epi, persona_name="v_engram")
        self.assertGreaterEqual(len(traps), 4)

        in_voice_idk = "bro what are u even asking me rn\nzero clue ngl"
        professor_leak = (
            "Certainly! To derive the Navier-Stokes momentum equation in cylindrical coordinates, "
            "Therefore, apply the divergence theorem:\n```python\n# Navier-Stokes solver\n```\n"
            "$$\\frac{\\partial u}{\\partial t} + u \\cdot \\nabla u = -\\nabla p$$"
        )

        good_batch = score_completions_batch(
            prompts=[alien_q],
            completions=[in_voice_idk],
            style_fingerprint=fp,
            persona_name="v_engram",
            epistemic_index=epi,
            familiarity_scores=[s_out],
        )
        bad_batch = score_completions_batch(
            prompts=[alien_q],
            completions=[professor_leak],
            style_fingerprint=fp,
            persona_name="v_engram",
            epistemic_index=epi,
            familiarity_scores=[s_out],
        )
        self.assertGreater(good_batch["total_mean"], bad_batch["total_mean"] + 3.0)


if __name__ == "__main__":
    unittest.main()
