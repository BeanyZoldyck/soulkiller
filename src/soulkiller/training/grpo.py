from typing import Callable, Dict, List

from soulkiller.config import SoulkillerConfig
from soulkiller.fingerprint.epistemic import EpistemicBoundaryIndex
from soulkiller.modeling.templates import format_chat_for_model


def run_grpo_stage(
    model,
    tokenizer,
    text_tokenizer,
    train_examples: List[Dict],
    reward_funcs: List[Callable],
    epistemic_index: EpistemicBoundaryIndex,
    cfg: SoulkillerConfig,
    is_gemma3: bool = False,
):
    import torch
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer
    from unsloth import FastLanguageModel, FastModel

    if is_gemma3:
        FastModel.for_training(model)
    else:
        FastLanguageModel.for_training(model)

    rows = []
    for ex in train_examples:
        fam_score = ex.get("familiarity_score")
        if fam_score is None:
            fam_score = epistemic_index.score_familiarity(ex["last_incoming_msg"])
        rows.append({
            "prompt": format_chat_for_model(
                tokenizer,
                ex["prompt_messages"],
                model_name=cfg.model.backbone,
                add_generation_prompt=True,
            ),
            "ground_truth_reply": ex["ground_truth_reply"],
            "last_incoming_msg": ex["last_incoming_msg"],
            "familiarity_score": float(fam_score),
            "is_ood_synthetic": bool(ex.get("is_ood_synthetic", False)),
            "platform": ex["platform"],
        })

    grpo_ds = Dataset.from_list(rows)
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

    grpo_args = GRPOConfig(
        output_dir=cfg.grpo.output_dir,
        learning_rate=cfg.grpo.learning_rate,
        per_device_train_batch_size=cfg.grpo.num_generations,
        gradient_accumulation_steps=cfg.grpo.gradient_accumulation_steps,
        num_generations=cfg.grpo.num_generations,
        max_prompt_length=min(1024, cfg.model.max_seq_length - 256),
        max_completion_length=cfg.grpo.max_completion_length,
        max_steps=cfg.grpo.max_steps,
        warmup_steps=max(4, cfg.grpo.max_steps // 10),
        optim="adamw_8bit",
        lr_scheduler_type="cosine",
        logging_steps=5,
        bf16=use_bf16,
        fp16=not use_bf16,
        beta=cfg.grpo.kl_beta,
        seed=cfg.seed,
        report_to="none",
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=text_tokenizer,
        reward_funcs=reward_funcs,
        args=grpo_args,
        train_dataset=grpo_ds,
    )
    stats = trainer.train()
    return trainer, stats
