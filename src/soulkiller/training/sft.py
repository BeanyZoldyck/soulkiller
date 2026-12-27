from typing import Dict, List

from soulkiller.config import SoulkillerConfig
from soulkiller.modeling.templates import format_chat_for_model, detect_response_delimiters


def run_sft_stage(
    model,
    tokenizer,
    text_tokenizer,
    train_examples: List[Dict],
    eval_examples: List[Dict],
    cfg: SoulkillerConfig,
    is_gemma3: bool = False,
):
    import torch
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel, FastModel
    from unsloth.chat_templates import train_on_responses_only

    if is_gemma3:
        FastModel.for_training(model)
    else:
        FastLanguageModel.for_training(model)

    train_ds = Dataset.from_list([
        {"text": format_chat_for_model(tokenizer, ex["messages"], model_name=cfg.model.backbone)}
        for ex in train_examples
    ])
    eval_ds = Dataset.from_list([
        {"text": format_chat_for_model(tokenizer, ex["messages"], model_name=cfg.model.backbone)}
        for ex in eval_examples
    ])

    instr_part, resp_part = detect_response_delimiters(train_ds[0]["text"])
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

    sft_args = SFTConfig(
        output_dir=cfg.sft.output_dir,
        dataset_text_field="text",
        max_seq_length=cfg.model.max_seq_length,
        per_device_train_batch_size=cfg.sft.per_device_batch_size,
        gradient_accumulation_steps=cfg.sft.gradient_accumulation_steps,
        warmup_steps=max(5, cfg.sft.max_steps // 10),
        max_steps=cfg.sft.max_steps,
        learning_rate=cfg.sft.learning_rate,
        fp16=not use_bf16,
        bf16=use_bf16,
        logging_steps=10,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        seed=cfg.seed,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=text_tokenizer,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        args=sft_args,
    )
    trainer = train_on_responses_only(trainer, instruction_part=instr_part, response_part=resp_part)

    active_toks = [t for t in trainer.train_dataset[0]["labels"] if t != -100]
    if not active_toks:
        raise RuntimeError("All labels were masked to -100 in SFT dataset; check chat template markers.")

    stats = trainer.train()
    return trainer, stats
