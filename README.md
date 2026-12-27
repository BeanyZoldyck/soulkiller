# 🧠⚡ Soulkiller

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BeanyZoldyck/soulkiller/blob/main/notebooks/soulkiller_engram_finetune.ipynb)
[![CI](https://github.com/BeanyZoldyck/soulkiller/actions/workflows/ci.yml/badge.svg)](https://github.com/BeanyZoldyck/soulkiller/actions/workflows/ci.yml)

> *"Soulkiller doesn't just copy memory—it captures how a mind decodes thought into language."*

**Soulkiller** post-trains small-to-medium open language models (**Qwen3 4B / 8B**, **Gemma 3 4B / 12B**, **Qwen2.5 7B**) on a personal corpus of multi-platform chat logs and posts (**Discord**, **Instagram**, **Twitter / X**, **Telegram**, **WhatsApp**, **JSONL**) to capture a person's verbal engram—preserving their burst-texting cadence, platform-specific social registers, and **epistemic knowledge boundaries**.

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    A["Raw Exports & Drive ZIPs<br/>(Discord / IG / X / TG / WA)"] --> B["PII Scrubber &<br/>Burst Windower"]
    B --> C["Stylometric Profile<br/>+ Epistemic Index s(q)"]
    C --> D["Stage 1: Late-Layer SFT<br/>(Bottom 55% Frozen, Top 45% rsLoRA)"]
    D --> E["Stage 2: Soulkiller GRPO<br/>(5 Verifiable Style & Ceiling Rewards)"]
    E --> F["Relic Engram +<br/>-v_expert Steering Hook"]
```

### 1. Multi-Platform Context & ZIP Streaming (`soulkiller.ingest`)
- **Zero-Prep `.zip` Archive Streaming:** Drop raw export `.zip` archives straight from Google Drive (`instagram-*.zip`, `twitter-*.zip`, Discord `package.zip`, WhatsApp `_chat.txt`). Soulkiller streams **only** text message payloads out of the ZIP, skipping gigabytes of MP4/PNG media blobs.
- **Supported Native Formats:**
  - **Discord:** *DiscordChatExporter* JSON (with reply-reference threading) **and** Official Discord GDPR Data Packages (`messages/c*/messages.json` + `channel.json`).
  - **Instagram / Messenger:** Meta JSON exports (`message_*.json`) with automatic Latin-1 Mojibake UTF-8 emoji/apostrophe repair.
  - **Twitter / X:** Both `direct-messages.js` DMs and `tweets.js` timeline posts, self-threads, and `@replies`.
  - **Telegram & WhatsApp:** Telegram Desktop `result.json` (including polymorphic entity lists) and iOS/Android WhatsApp `_chat.txt`.
- **PII & Secret Redaction (`scrub_sensitive_text`):** Enabled by default to scrub accidental API keys (`sk-...`, `ghp_...`), JWTs, private keys, Luhn-verified credit cards, SSNs, emails, and phone numbers while leaving casual texting numbers (`3-17`, `8:05`) untouched.
- **Burst Merging:** Merges consecutive rapid texts from the same speaker within `burst_merge_seconds` into `\n`-delimited bursts, attributes multi-party group chats (`@handle:`), and tags ambient metadata (`platform`, `channel`, `talking_with`, `familiarity`).

### 2. Depth-Ramped Late-Layer `rsLoRA` (`soulkiller.modeling`)
- **Frozen Comprehension Cortex (`layers 0 .. cutoff-1`):** Keeps the bottom ~55% of transformer blocks 100% frozen so syntax, coreference, slang comprehension, and world understanding never degrade on personal datasets.
- **Plastic Persona Decode Cortex (`layers cutoff .. L-1`):** Applies depth-ramped **Rank-Stabilized LoRA (`rsLoRA`)** (`r/2` on semantic transition layers $\rightarrow$ full `r` on upper decode layers) and verifies zero early-layer drift via [`compute_layerwise_drift_profile`](src/soulkiller/modeling/probes.py).

### 3. Three-Zone Epistemic Boundary Engine (`soulkiller.fingerprint.epistemic`)
Prevents smart 4B–12B foundation models from breaking immersion with textbook derivations on PhD math/coding/science trivia the target author doesn't know:
- **`HIGH` Familiarity ($s(q) \ge \tau_{\text{high}}$):** Topic appears in your real corpus $\rightarrow$ full authentic depth + voice.
- **`MEDIUM` Familiarity ($\tau_{\text{low}} \le s(q) < \tau_{\text{high}}$):** Adjacent or general explanatory questions $\rightarrow$ **Lexical Register Clamping** penalizes code fences, LaTeX, and out-of-vocabulary jargon ($\notin V_{\text{user}}$) while rewarding casual off-the-cuff hedging (*"pretty sure"*, *"iirc"*, *"don't quote me tho"*).
- **`LOW` Familiarity ($s(q) < \tau_{\text{low}}$):** Alien technical prompts $\rightarrow$ mixes style-matched `"idk"` deflections mined from your real DMs, enforces `epistemic_ceiling_reward` during GRPO, and gates an inference-time **$-\vec{v}_{\text{expert}}$ Contrastive Activation Steering hook** ([`ExpertSuppressionHook`](src/soulkiller/modeling/steering.py)).

### 4. Two-Stage Post-Training: Completion-Masked SFT $\rightarrow$ Soulkiller GRPO (`soulkiller.training`)
- **Stage 1 (`SFTTrainer` + `train_on_responses_only`):** Masks 100% of external prompt tokens (`labels = -100`) so gradients update upper layers strictly on tokens authored by you.
- **Stage 2 (`GRPOTrainer`):** Scores $G$ rollouts per real incoming DM across 5 verifiable rewards:
  1. `stylometric_cadence_reward` (empirical casing, trailing period omission, Gaussian length match, `\n` burst cadence, char-3grams)
  2. `anti_rlhf_slop_reward` (eliminates *"Certainly!"*, *"As an AI"*, bulleted lists, and unnatural em-dashes)
  3. `contextual_ground_truth_reward` (`all-MiniLM-L6-v2` semantic cosine + char-3gram Jaccard vs. your actual historical reply)
  4. `epistemic_ceiling_reward` (3-zone knowledge suppression & $V_{\text{user}}$ vocabulary ceiling clamp)
  5. `anti_degeneracy_guard` (prevents duplicate-line bursts and repetition loops)

---

## 🚀 Quickstart

### Option A: One-Click Google Colab + Google Drive
Click **Open in Colab** at the top of this README:
1. Run as-is to test the entire pipeline end-to-end on the built-in multi-platform synthetic persona.
2. To train on your real archives stored in **Google Drive**, check `MOUNT_GOOGLE_DRIVE = True`, point `DRIVE_EXPORTS_PATH` at your Drive folder (e.g. `/content/drive/MyDrive/Soulkiller_Exports`), set `TARGET_USER_HANDLES` to your usernames across platforms, and hit **Runtime $\rightarrow$ Run all**.

### Option B: Local / Cloud GPU CLI
```bash
pip install -e ".[dev]"            # Core ingestion, Drive sync, stylometrics, epistemic profiler & tests
pip install -e ".[train,ui,dev]"   # Full Unsloth GPU training + Gradio Turing Arena UI
```

```bash
# 1. Pull raw .zip / .json / .js / .txt exports from Google Drive (read-only)
soulkiller pull-drive "https://drive.google.com/drive/folders/<YOUR_FOLDER_ID>"

# 2. Audit parsed platforms, PII redaction, mined deflections & GPU readiness
soulkiller doctor -c configs/default_soulkiller.yaml

# 3. Inspect your extracted stylometric fingerprint & probe epistemic familiarity s(q)
soulkiller fingerprint --probe "yo are we still getting ramen at 8?"
soulkiller fingerprint --probe "derive the Navier-Stokes momentum equation in cylindrical coordinates"

# 4. Run Stage 1 (Late-Layer SFT) + Stage 2 (Soulkiller GRPO) + Held-Out & OOD Trap Eval
soulkiller train -c configs/default_soulkiller.yaml

# 5. Launch the Relic Terminal & zero-extra-VRAM Base vs. Soulkiller Turing Arena
soulkiller chat --adapter ./checkpoints/v_engram_soulkiller_lora
```

---

## 📂 Repository Structure

```text
soulkiller/
├── .github/workflows/ci.yml                 # Automated pytest, notebook AST check & CLI smoke tests
├── configs/default_soulkiller.yaml          # Persona handles, Drive source, layer ramp, epistemic & GRPO settings
├── notebooks/soulkiller_engram_finetune.ipynb # One-click Google Colab notebook (Drive mount + Turing Arena)
├── src/soulkiller/
│   ├── config.py                            # Typed YAML configuration loader
│   ├── cli.py                               # `soulkiller pull-drive | doctor | fingerprint | ingest | train | chat`
│   ├── eval.py                              # Held-out DM & OOD epistemic trap evaluation harness
│   ├── ui.py                                # Gradio Relic Chat + zero-VRAM Base vs. Engram Turing Arena
│   ├── ingest/                              # Discord, IG, X (DMs + tweets.js), TG, WA, ZIP streaming, Drive sync & PII scrubber
│   ├── fingerprint/                         # Stylometric profiler & 3-zone EpistemicBoundaryIndex
│   ├── modeling/                            # Depth-ramped Unsloth rsLoRA loader, layer drift probes & -v_expert hook
│   └── training/                            # Completion-masked SFT & 5-reward Soulkiller GRPO
└── tests/test_pipeline.py                   # Comprehensive unit test suite
```
