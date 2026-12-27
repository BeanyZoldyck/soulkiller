# 🧠⚡ Soulkiller

> *"Soulkiller doesn't just copy memory—it captures how a mind decodes thought into language."*

**Soulkiller** post-trains small-to-medium open language models (**Qwen3 4B / 8B**, **Gemma 3 4B / 12B**) on your multi-platform personal messaging history (**Discord**, **Instagram**, **Twitter / X**, **JSONL**) to capture your authentic verbal engram—including your burst-texting cadence, platform-specific social registers, and **epistemic knowledge boundaries**.

---

## 🏗️ Core Architecture

1. **Multi-Platform Burst & Context Windowing (`soulkiller.ingest`)**
   - Native parsers for **Discord** (*DiscordChatExporter* JSON & official data packages), **Instagram / Messenger** (auto-repairing Meta's Latin-1 Mojibake UTF-8 bug), **Twitter / X** (`direct-messages.js`), and universal `.jsonl`.
   - Merges consecutive rapid texts by the same author within `burst_merge_seconds` into `\n`-separated bursts, segments idle sessions, attributes multi-party group chats (`@handle: ...`), and wraps external turns as `user` context with ambient platform/channel/familiarity metadata.

2. **Late-Layer Selective `rsLoRA` (`soulkiller.modeling.loader`)**
   - Freezes the bottom **50%–65%** of transformer layers (`0 .. cutoff-1`) so general syntax, coreference, slang comprehension, and world understanding remain intact.
   - Attaches **Rank-Stabilized LoRA (`rsLoRA`)** strictly to the upper layers (`cutoff .. L-1`) that project latent representations onto your personal output manifold.

3. **Epistemic Boundary Engine (`soulkiller.fingerprint.epistemic` & `soulkiller.modeling.steering`)**
   - Indexes your real corpus to compute an **Epistemic Familiarity Score $s(q)$** (`HIGH | MEDIUM | LOW`) and personal content vocabulary $V_{\text{user}}$.
   - Prevents smart base models from breaking immersion on alien PhD math/coding trivia via three mechanisms:
     1. **In-Voice Ignorance SFT Mix:** Injects ~12% out-of-distribution technical prompts ($s(q) < \tau_{\text{low}}$) paired with style-matched deflections mined from how you actually say *"idk"* in your DMs.
     2. **Epistemic Ceiling & Vocabulary Clamp Reward (GRPO):** Penalizes code fences, LaTeX, textbook jargon, and out-of-vocabulary words ($\notin V_{\text{user}}$) on low-familiarity prompts—forcing the model either to deflect in-voice or explain strictly within your demonstrated lexical register.
     3. **Late-Layer $-\vec{v}_{\text{expert}}$ Contrastive Activation Steering:** Optional inference-time forward hook subtracting the "encyclopedic assistant" direction dynamically gated by $\max(0, \tau_{\text{high}} - s(q))$.

4. **Two-Stage Post-Training: Response-Only SFT $\rightarrow$ Soulkiller GRPO (`soulkiller.training`)**
   - **Stage 1 (`SFTTrainer` + `train_on_responses_only`):** Masks 100% of external prompt tokens (`labels = -100`) so gradients fire exclusively on tokens authored by you.
   - **Stage 2 (`GRPOTrainer`):** Optimizes group rollouts across 5 verifiable rewards: `stylometric_cadence_reward`, `anti_rlhf_slop_reward`, `contextual_ground_truth_reward`, `epistemic_ceiling_reward`, and `anti_degeneracy_guard`.

---

## 🚀 Quickstart

### Option A: Google Colab (Free T4 / L4 / A100)
Upload [`notebooks/soulkiller_engram_finetune.ipynb`](notebooks/soulkiller_engram_finetune.ipynb) to Google Colab and click **Runtime $\rightarrow$ Run all** (runs immediately on the built-in multi-platform synthetic demo or your uploaded exports in `./soulkiller_raw_exports`).

### Option B: Local CLI / Cloud GPU
```bash
# Lightweight install (ingestion, stylometrics, epistemic profiler, unit tests)
pip install -e ".[dev]"

# Full GPU training & Gradio UI stack
pip install -e ".[train,ui,dev]"
```

1. **Drop your raw exports** into `./soulkiller_raw_exports/` (gitignored by default for privacy) and edit your handles in [`configs/default_soulkiller.yaml`](configs/default_soulkiller.yaml).
2. **Inspect your extracted stylometric fingerprint & probe epistemic familiarity:**
   ```bash
   soulkiller fingerprint --probe "yo are we still getting ramen at 8?"
   soulkiller fingerprint --probe "derive the Navier-Stokes equation in cylindrical coordinates"
   ```
3. **Export processed multi-turn training windows:**
   ```bash
   soulkiller ingest -o data/processed/windows.personal.jsonl
   ```
4. **Train Stage 1 (Late-Layer SFT) + Stage 2 (Soulkiller GRPO):**
   ```bash
   soulkiller train -c configs/default_soulkiller.yaml
   ```

---

## 📂 Repository Layout

```text
soulkiller/
├── configs/default_soulkiller.yaml          # Persona handles, layer freeze ratio, epistemic & GRPO settings
├── notebooks/soulkiller_engram_finetune.ipynb # Self-contained Google Colab notebook
├── src/soulkiller/
│   ├── config.py                            # Typed configuration dataclasses
│   ├── cli.py                               # `soulkiller fingerprint | ingest | train`
│   ├── ingest/                              # Discord, Instagram, Twitter/X parsers & burst windowing
│   ├── fingerprint/                         # Stylometric profiler & EpistemicBoundaryIndex
│   ├── modeling/                            # Unsloth Qwen3/Gemma 3 loader, chat templates & -v_expert hook
│   └── training/                            # Completion-masked SFT & 5-reward Soulkiller GRPO
└── tests/test_pipeline.py                   # Unit tests for parsers, windowing, epistemic clamp & rewards
```

## 🔒 Privacy Note
`.gitignore` excludes `soulkiller_raw_exports/`, `data/`, `*.personal.jsonl`, checkpoints, and `.gguf` weights by default so personal chat archives are never accidentally committed.
