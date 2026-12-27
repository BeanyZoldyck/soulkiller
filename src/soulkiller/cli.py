import argparse
import json
import random
from pathlib import Path

from soulkiller.config import SoulkillerConfig
from soulkiller.fingerprint.epistemic import EpistemicBoundaryIndex
from soulkiller.fingerprint.stylometrics import extract_stylometric_fingerprint
from soulkiller.ingest.parsers import discover_and_load_exports
from soulkiller.ingest.synthetic import generate_synthetic_soulkiller_corpus
from soulkiller.ingest.windowing import build_contextual_conversations


def _prepare_dataset_and_profile(cfg: SoulkillerConfig, embedder=None):
    random.seed(cfg.seed)
    uploaded = discover_and_load_exports(
        cfg.data.upload_dir,
        cfg.persona.normalized_handles,
        default_self_name=cfg.persona.name,
    )
    if cfg.data.source_mode == "uploads_only":
        if not uploaded:
            raise ValueError(f"No exports found in {cfg.data.upload_dir} with source_mode='uploads_only'.")
        raw_corpus = uploaded
    else:
        raw_corpus = uploaded + generate_synthetic_soulkiller_corpus(cfg.persona.name, n_repeats=8)

    # First pass to fit EpistemicBoundaryIndex on authentic corpus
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

    # Tag windows with calibrated corpus familiarity labels
    examples = build_contextual_conversations(
        raw_corpus,
        persona_name=cfg.persona.name,
        burst_merge_sec=cfg.data.burst_merge_seconds,
        session_gap_min=cfg.data.session_gap_minutes,
        max_context_turns=cfg.data.max_context_turns,
        include_context_header=cfg.data.include_ambient_context_tag,
        familiarity_fn=epistemic_idx.classify_familiarity if cfg.epistemic.enabled else None,
    )

    if cfg.epistemic.enabled and cfg.epistemic.ood_mix_ratio > 0:
        ood_count = max(4, int(len(examples) * cfg.epistemic.ood_mix_ratio))
        ood_examples = epistemic_idx.synthesize_in_voice_deflections(
            style_fingerprint=fingerprint,
            persona_name=cfg.persona.name,
            target_count=ood_count,
            include_ambient=cfg.data.include_ambient_context_tag,
            seed=cfg.seed,
        )
        examples.extend(ood_examples)

    random.shuffle(examples)
    split = max(1, int(len(examples) * (1.0 - cfg.data.eval_holdout_ratio)))
    return examples[:split], examples[split:], fingerprint, epistemic_idx


def cmd_fingerprint(args):
    cfg = SoulkillerConfig.from_yaml(args.config)
    train_ex, eval_ex, fp, epi = _prepare_dataset_and_profile(cfg)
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
    train_ex, eval_ex, _, _ = _prepare_dataset_and_profile(cfg)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for ex in train_ex + eval_ex:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"Wrote {len(train_ex) + len(eval_ex)} windowed training examples to {out_path}")


def cmd_train(args):
    import torch
    from sentence_transformers import SentenceTransformer
    from soulkiller.modeling.loader import load_backbone_with_late_lora
    from soulkiller.training.rewards import build_soulkiller_reward_suite
    from soulkiller.training.sft import run_sft_stage
    from soulkiller.training.grpo import run_grpo_stage

    cfg = SoulkillerConfig.from_yaml(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device)

    train_ex, eval_ex, fp, epi = _prepare_dataset_and_profile(cfg, embedder=embedder)
    model, tokenizer, text_tokenizer, info = load_backbone_with_late_lora(cfg.model, seed=cfg.seed)
    print(
        f"Loaded {cfg.model.backbone}: froze layers 0..{info['cutoff_layer']-1}, "
        f"adapting layers {info['cutoff_layer']}..{info['num_layers']-1} "
        f"({info['trainable_params']:,} trainable params)"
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


def main():
    parser = argparse.ArgumentParser(prog="soulkiller", description="Soulkiller Personal Verbal Engram CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_fp = sub.add_parser("fingerprint", help="Inspect extracted stylometric profile and epistemic familiarity")
    p_fp.add_argument("-c", "--config", default="configs/default_soulkiller.yaml")
    p_fp.add_argument("--probe", default=None, help="Optional incoming query to test epistemic familiarity score")
    p_fp.set_defaults(func=cmd_fingerprint)

    p_ex = sub.add_parser("ingest", help="Parse raw DM exports into windowed JSONL dataset")
    p_ex.add_argument("-c", "--config", default="configs/default_soulkiller.yaml")
    p_ex.add_argument("-o", "--output", default="data/processed/windows.personal.jsonl")
    p_ex.set_defaults(func=cmd_export_jsonl)

    p_tr = sub.add_parser("train", help="Run Stage 1 Late-Layer SFT + Stage 2 Soulkiller GRPO")
    p_tr.add_argument("-c", "--config", default="configs/default_soulkiller.yaml")
    p_tr.set_defaults(func=cmd_train)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
