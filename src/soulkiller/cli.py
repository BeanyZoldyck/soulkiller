import argparse
from collections import Counter
import json
import random
from pathlib import Path

from soulkiller.config import SoulkillerConfig
from soulkiller.fingerprint.epistemic import EpistemicBoundaryIndex, OOD_BENCHMARK_PROMPTS
from soulkiller.fingerprint.stylometrics import extract_stylometric_fingerprint
from soulkiller.ingest.drive_sync import sync_drive_exports
from soulkiller.ingest.parsers import discover_and_load_exports
from soulkiller.ingest.synthetic import generate_synthetic_soulkiller_corpus
from soulkiller.ingest.windowing import build_contextual_conversations


def _prepare_dataset_and_profile(cfg: SoulkillerConfig, embedder=None):
    random.seed(cfg.seed)
    if cfg.data.drive_source:
        synced = sync_drive_exports(cfg.data.drive_source, dest_dir=cfg.data.upload_dir)
        if synced:
            print(f"[soulkiller.drive] Synced {len(synced)} archive file(s) into {cfg.data.upload_dir}")

    uploaded = discover_and_load_exports(
        cfg.data.upload_dir,
        cfg.persona.normalized_handles,
        default_self_name=cfg.persona.name,
        scrub_pii=cfg.data.scrub_pii,
    )
    if cfg.data.source_mode == "uploads_only":
        if not uploaded:
            raise ValueError(f"No exports found in {cfg.data.upload_dir} with source_mode='uploads_only'.")
        raw_corpus = uploaded
    else:
        raw_corpus = uploaded + generate_synthetic_soulkiller_corpus(cfg.persona.name, n_repeats=8)

    initial_windows = build_contextual_conversations(
        raw_corpus,
        persona_name=cfg.persona.name,
        burst_merge_sec=cfg.data.burst_merge_seconds,
        session_gap_min=cfg.data.session_gap_minutes,
        max_context_turns=cfg.data.max_context_turns,
        include_context_header=cfg.data.include_ambient_context_tag,
    )
    fingerprint = extract_stylometric_fingerprint(initial_windows)

    epistemic_idx = EpistemicBoundaryIndex(
        high_threshold=cfg.epistemic.high_familiarity_threshold,
        low_threshold=cfg.epistemic.low_familiarity_threshold,
        knn_k=cfg.epistemic.knn_neighbors,
        embedder=embedder,
    ).fit(initial_windows)

    examples = build_contextual_conversations(
        raw_corpus,
        persona_name=cfg.persona.name,
        burst_merge_sec=cfg.data.burst_merge_seconds,
        session_gap_min=cfg.data.session_gap_minutes,
        max_context_turns=cfg.data.max_context_turns,
        include_context_header=cfg.data.include_ambient_context_tag,
        familiarity_fn=epistemic_idx.classify_familiarity if cfg.epistemic.enabled else None,
    )

    if cfg.epistemic.enabled:
        base_n = len(examples)
        if cfg.epistemic.ood_mix_ratio > 0:
            ood_count = max(4, int(base_n * cfg.epistemic.ood_mix_ratio))
            examples.extend(
                epistemic_idx.synthesize_in_voice_deflections(
                    style_fingerprint=fingerprint,
                    persona_name=cfg.persona.name,
                    target_count=ood_count,
                    include_ambient=cfg.data.include_ambient_context_tag,
                    seed=cfg.seed,
                )
            )
        if cfg.epistemic.hedged_mix_ratio > 0:
            hedged_count = max(2, int(base_n * cfg.epistemic.hedged_mix_ratio))
            examples.extend(
                epistemic_idx.synthesize_hedged_casual_answers(
                    style_fingerprint=fingerprint,
                    persona_name=cfg.persona.name,
                    target_count=hedged_count,
                    include_ambient=cfg.data.include_ambient_context_tag,
                )
            )

    random.shuffle(examples)
    split = max(1, int(len(examples) * (1.0 - cfg.data.eval_holdout_ratio)))
    return examples[:split], examples[split:], fingerprint, epistemic_idx, uploaded, raw_corpus


def cmd_pull_drive(args):
    cfg = SoulkillerConfig.from_yaml(args.config)
    dest = args.dest or cfg.data.upload_dir
    files = sync_drive_exports(args.source, dest_dir=dest)
    print(f"☁️ Pulled {len(files)} export file(s) from Google Drive into {dest}:")
    for p in files:
        print(f"   • {p} ({p.stat().st_size:,} bytes)")


def cmd_doctor(args):
    cfg = SoulkillerConfig.from_yaml(args.config)
    train_ex, eval_ex, fp, epi, uploaded, raw_corpus = _prepare_dataset_and_profile(cfg)
    plat_counts = Counter(m.platform for m in raw_corpus)
    self_msgs = sum(1 for m in raw_corpus if m.is_self)
    peer_msgs = len(raw_corpus) - self_msgs

    gpu_info = "CPU-only (install torch with CUDA for local training, or run notebooks/soulkiller_engram_finetune.ipynb)"
    try:
        import torch
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            gpu_info = f"{p.name} ({p.total_memory / (1024**3):.1f} GB VRAM, bf16={torch.cuda.is_bf16_supported()})"
    except ImportError:
        pass

    print(f"🩺 === Soulkiller Doctor :: {cfg.persona.name} ===")
    print(f"  • Upload directory   : {cfg.data.upload_dir} ({len(uploaded)} uploaded messages found)")
    print(f"  • PII redaction      : {'ENABLED' if cfg.data.scrub_pii else 'DISABLED'}")
    print(f"  • Active corpus      : {len(raw_corpus)} messages ({self_msgs} self / {peer_msgs} external)")
    print(f"  • Platform breakdown : {dict(plat_counts)}")
    print(
        f"  • Windowed samples   : {len(train_ex)} train / {len(eval_ex)} eval "
        f"(LOW OOD={cfg.epistemic.ood_mix_ratio*100:.0f}%, MEDIUM hedged={cfg.epistemic.hedged_mix_ratio*100:.0f}%)"
    )
    print(f"  • Deflections mined  : {len(epi.mined_deflections)} authentic 'idk' turns indexed")
    print(
        f"  • Backbone & split   : {cfg.model.backbone} "
        f"(freeze bottom {cfg.model.early_layer_freeze_ratio*100:.0f}%, schedule={cfg.model.rank_schedule})"
    )
    print(f"  • Compute device     : {gpu_info}")


def cmd_fingerprint(args):
    cfg = SoulkillerConfig.from_yaml(args.config)
    train_ex, eval_ex, fp, epi, _, _ = _prepare_dataset_and_profile(cfg)
    print(f"=== Soulkiller Profile :: {cfg.persona.name} ===")
    print(f"Train windows : {len(train_ex)} | Eval windows : {len(eval_ex)}")
    print(f"Median length : {fp['median_chars']:.0f} chars ({fp['median_words']:.1f} words)")
    print(f"Lowercase rate: {fp['lowercase_start_rate']*100:.1f}%")
    print(f"Burst rate    : {fp['multi_line_burst_rate']*100:.1f}%")
    print(f"Vocab size    : {len(fp['personal_vocab'])} unique tokens")
    print(f"Top markers   : {', '.join(fp['signature_tokens'][:15])}")
    if args.probe:
        score = epi.score_familiarity(args.probe)
        label = epi.classify_familiarity(args.probe)
        print(f"\nEpistemic familiarity for {args.probe!r}: {score:.3f} ({label})")


def cmd_export_jsonl(args):
    cfg = SoulkillerConfig.from_yaml(args.config)
    train_ex, eval_ex, _, _, _, _ = _prepare_dataset_and_profile(cfg)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for ex in train_ex + eval_ex:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"Wrote {len(train_ex) + len(eval_ex)} windowed training examples to {out_path}")


def _build_steering_hook_if_enabled(model, text_tokenizer, train_ex, info, cfg: SoulkillerConfig):
    if not (cfg.epistemic.enabled and cfg.epistemic.enable_activation_steering):
        return None
    from soulkiller.modeling.steering import ExpertSuppressionHook

    expert_samples = [
        f"Question: {q}\nAnswer: Certainly! Therefore, let us formally derive the theorem step by step."
        for _, _, q in OOD_BENCHMARK_PROMPTS[:8]
    ]
    personal_samples = [ex["ground_truth_reply"] for ex in train_ex if not ex.get("is_ood_synthetic")][:16]
    hook = ExpertSuppressionHook(
        cutoff_layer=info["cutoff_layer"],
        alpha=cfg.epistemic.steering_alpha,
        high_threshold=cfg.epistemic.high_familiarity_threshold,
    ).fit(model, text_tokenizer, expert_texts=expert_samples, personal_texts=personal_samples)
    hook.attach(model)
    return hook


def cmd_train(args):
    import torch
    from sentence_transformers import SentenceTransformer
    from soulkiller.eval import run_evaluation_report
    from soulkiller.modeling.loader import load_backbone_with_late_lora
    from soulkiller.modeling.templates import format_chat_for_model
    from soulkiller.training.rewards import build_soulkiller_reward_suite
    from soulkiller.training.sft import run_sft_stage
    from soulkiller.training.grpo import run_grpo_stage
    from unsloth import FastLanguageModel, FastModel

    cfg = SoulkillerConfig.from_yaml(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device)

    train_ex, eval_ex, fp, epi, _, _ = _prepare_dataset_and_profile(cfg, embedder=embedder)
    model, tokenizer, text_tokenizer, info = load_backbone_with_late_lora(cfg.model, seed=cfg.seed)
    print(
        f"Loaded {cfg.model.backbone}: froze layers 0..{info['cutoff_layer']-1}, "
        f"adapting layers {info['cutoff_layer']}..{info['num_layers']-1} "
        f"({info['trainable_params']:,} trainable params, schedule={cfg.model.rank_schedule})"
    )

    run_sft_stage(model, tokenizer, text_tokenizer, train_ex, eval_ex, cfg, is_gemma3=info["is_gemma3"])
    rewards = build_soulkiller_reward_suite(
        style_fingerprint=fp,
        persona_name=cfg.persona.name,
        epistemic_index=epi if cfg.epistemic.enabled else None,
        embedder=embedder,
    )
    run_grpo_stage(
        model, tokenizer, text_tokenizer, train_ex, rewards, epi, cfg, is_gemma3=info["is_gemma3"]
    )

    save_dir = f"./checkpoints/{cfg.persona.name}_soulkiller_lora"
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    print(f"Saved final Soulkiller adapter to {save_dir}")

    steering_hook = _build_steering_hook_if_enabled(model, text_tokenizer, train_ex, info, cfg)

    def _gen(prompt_messages, fam_score):
        if info["is_gemma3"]:
            FastModel.for_inference(model)
        else:
            FastLanguageModel.for_inference(model)
        if steering_hook is not None:
            steering_hook.set_query_familiarity(fam_score)
        p_str = format_chat_for_model(tokenizer, prompt_messages, model_name=cfg.model.backbone, add_generation_prompt=True)
        inp = text_tokenizer([p_str], return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=140, temperature=0.65, top_p=0.9, do_sample=True)
        return text_tokenizer.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    report = run_evaluation_report(
        generate_fn=_gen,
        eval_examples=eval_ex,
        style_fingerprint=fp,
        persona_name=cfg.persona.name,
        epistemic_index=epi,
        output_json_path=f"./checkpoints/{cfg.persona.name}_eval_report.json",
        embedder=embedder,
    )
    print(
        f"Eval Summary -> Held-out DM score: {report['held_out_dm_metrics']['total_mean']:.3f} | "
        f"OOD Trap score: {report['ood_epistemic_trap_metrics']['total_mean']:.3f}"
    )


def cmd_chat(args):
    import torch
    from sentence_transformers import SentenceTransformer
    from soulkiller.modeling.loader import load_backbone_with_late_lora
    from soulkiller.ui import launch_relic_ui

    cfg = SoulkillerConfig.from_yaml(args.config)
    if args.adapter:
        cfg.model.backbone = args.adapter
    device = "cuda" if torch.cuda.is_available() else "cpu"
    embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device)
    train_ex, _, _, epi, _, _ = _prepare_dataset_and_profile(cfg, embedder=embedder)
    model, tokenizer, text_tokenizer, info = load_backbone_with_late_lora(cfg.model, seed=cfg.seed)
    steering_hook = _build_steering_hook_if_enabled(model, text_tokenizer, train_ex, info, cfg)
    launch_relic_ui(
        model=model,
        tokenizer=tokenizer,
        text_tokenizer=text_tokenizer,
        cfg=cfg,
        epistemic_index=epi,
        steering_hook=steering_hook,
        is_gemma3=info["is_gemma3"],
        share=args.share,
    )


def main():
    parser = argparse.ArgumentParser(prog="soulkiller", description="Soulkiller Personal Verbal Engram CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_drv = sub.add_parser("pull-drive", help="Pull personal DM export archives (.zip/.json/.js/.txt) from Google Drive")
    p_drv.add_argument("source", help="Google Drive folder/file URL, Drive ID, or mounted Drive path")
    p_drv.add_argument("-c", "--config", default="configs/default_soulkiller.yaml")
    p_drv.add_argument("-d", "--dest", default=None, help="Destination directory (defaults to data.upload_dir)")
    p_drv.set_defaults(func=cmd_pull_drive)

    p_doc = sub.add_parser("doctor", help="Audit raw DM exports, PII scrubber, platform counts, epistemic index & GPU")
    p_doc.add_argument("-c", "--config", default="configs/default_soulkiller.yaml")
    p_doc.set_defaults(func=cmd_doctor)

    p_fp = sub.add_parser("fingerprint", help="Inspect extracted stylometric profile and epistemic familiarity")
    p_fp.add_argument("-c", "--config", default="configs/default_soulkiller.yaml")
    p_fp.add_argument("--probe", default=None, help="Optional incoming query to test epistemic familiarity score")
    p_fp.set_defaults(func=cmd_fingerprint)

    p_ex = sub.add_parser("ingest", help="Parse raw DM exports into windowed JSONL dataset")
    p_ex.add_argument("-c", "--config", default="configs/default_soulkiller.yaml")
    p_ex.add_argument("-o", "--output", default="data/processed/windows.personal.jsonl")
    p_ex.set_defaults(func=cmd_export_jsonl)

    p_tr = sub.add_parser("train", help="Run Stage 1 Late-Layer SFT + Stage 2 Soulkiller GRPO + Eval Report")
    p_tr.add_argument("-c", "--config", default="configs/default_soulkiller.yaml")
    p_tr.set_defaults(func=cmd_train)

    p_ch = sub.add_parser("chat", help="Launch Gradio Relic Terminal & Side-by-Side Turing Arena")
    p_ch.add_argument("-c", "--config", default="configs/default_soulkiller.yaml")
    p_ch.add_argument("--adapter", default=None, help="Path to saved Soulkiller LoRA adapter directory")
    p_ch.add_argument("--share", action="store_true", help="Create public Gradio share URL")
    p_ch.set_defaults(func=cmd_chat)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
