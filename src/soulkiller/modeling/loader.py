import re
from typing import Dict, List, Tuple

from soulkiller.config import ModelConfig


TARGET_LINEAR_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]


def resolve_num_layers(model) -> int:
    cfg = model.config
    num_layers = getattr(cfg, "num_hidden_layers", None)
    if num_layers is None and hasattr(cfg, "text_config"):
        num_layers = getattr(cfg.text_config, "num_hidden_layers", None)
    if num_layers is None:
        layer_ids = {
            int(m.group(1))
            for name, _ in model.named_modules()
            for m in [re.search(r"\.layers\.(\d+)\.", name)]
            if m
        }
        num_layers = max(layer_ids) + 1
    return int(num_layers)


def load_backbone_with_late_lora(cfg: ModelConfig, seed: int = 2077) -> Tuple[object, object, object, Dict]:
    """
    Loads Qwen3 / Qwen2.5 (`FastLanguageModel`) or Gemma 3 (`FastModel`) via Unsloth,
    attaches rsLoRA adapters ONLY to the upper `(1 - early_layer_freeze_ratio)` layers,
    and strictly freezes all early comprehension layers (`0 .. cutoff - 1`).
    """
    from unsloth import FastLanguageModel, FastModel

    is_gemma3 = "gemma-3" in cfg.backbone.lower()
    if is_gemma3:
        model, tokenizer = FastModel.from_pretrained(
            model_name=cfg.backbone,
            max_seq_length=cfg.max_seq_length,
            load_in_4bit=cfg.load_in_4bit,
            load_in_8bit=False,
            full_finetuning=False,
        )
    else:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=cfg.backbone,
            max_seq_length=cfg.max_seq_length,
            dtype=None,
            load_in_4bit=cfg.load_in_4bit,
        )

    text_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    num_layers = resolve_num_layers(model)
    cutoff_layer = min(max(0, int(round(num_layers * cfg.early_layer_freeze_ratio))), num_layers - 1)
    late_layers = list(range(cutoff_layer, num_layers))

    if is_gemma3:
        model = FastModel.get_peft_model(
            model,
            finetune_vision_layers=False,
            finetune_language_layers=True,
            finetune_attention_modules=True,
            finetune_mlp_modules=True,
            r=cfg.lora_rank,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=0,
            bias="none",
            random_state=seed,
            use_rslora=cfg.use_rslora,
            use_gradient_checkpointing="unsloth",
        )
    else:
        model = FastLanguageModel.get_peft_model(
            model,
            r=cfg.lora_rank,
            target_modules=TARGET_LINEAR_MODULES,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=0,
            bias="none",
            layers_to_transform=late_layers,
            use_gradient_checkpointing="unsloth",
            random_state=seed,
            use_rslora=cfg.use_rslora,
        )

    per_layer_trainable: List[int] = [0] * num_layers
    for name, param in model.named_parameters():
        m = re.search(r"\.layers\.(\d+)\.", name)
        if m:
            layer_idx = int(m.group(1))
            if layer_idx < cutoff_layer:
                param.requires_grad = False
            if param.requires_grad and layer_idx < num_layers:
                per_layer_trainable[layer_idx] += param.numel()
        elif "vision" in name.lower():
            param.requires_grad = False

    assert sum(per_layer_trainable[:cutoff_layer]) == 0, "Early layers must have 0 trainable parameters."
    info = {
        "is_gemma3": is_gemma3,
        "num_layers": num_layers,
        "cutoff_layer": cutoff_layer,
        "late_layers": late_layers,
        "per_layer_trainable": per_layer_trainable,
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total_params": sum(p.numel() for p in model.parameters()),
    }
    return model, tokenizer, text_tokenizer, info
