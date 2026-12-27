import re
from typing import Dict, List, Tuple

from soulkiller.config import ModelConfig


TARGET_LINEAR_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]


def compute_layer_rank_schedule(
    num_layers: int,
    freeze_ratio: float = 0.55,
    base_rank: int = 32,
    schedule: str = "ramp",
) -> Tuple[int, Dict[int, int]]:
    """
    Computes per-layer LoRA ranks across `0 .. num_layers - 1`:
      - Layers `0 .. cutoff - 1`: rank 0 (100% frozen comprehension & syntax cortex)
      - If `schedule == 'step'`: layers `cutoff .. num_layers - 1` all receive `base_rank`.
      - If `schedule == 'ramp'`: first third of plastic layers (`cutoff .. bridge_end - 1`)
        receive `max(4, base_rank // 2)` to gently bridge mid-layer semantics, while the
        upper two-thirds (`bridge_end .. num_layers - 1`) receive full `base_rank` for
        latent-to-verbal persona decoding.
    """
    cutoff = min(max(0, int(round(num_layers * freeze_ratio))), max(0, num_layers - 1))
    plastic_count = num_layers - cutoff
    bridge_len = max(1, plastic_count // 3) if (schedule == "ramp" and plastic_count >= 3) else 0
    half_rank = max(4, base_rank // 2)

    layer_ranks: Dict[int, int] = {}
    for idx in range(num_layers):
        if idx < cutoff:
            layer_ranks[idx] = 0
        elif schedule == "ramp" and idx < (cutoff + bridge_len):
            layer_ranks[idx] = half_rank
        else:
            layer_ranks[idx] = base_rank
    return cutoff, layer_ranks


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
    attaches step- or depth-ramped rsLoRA adapters ONLY to the upper layers,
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
    cutoff_layer, layer_ranks = compute_layer_rank_schedule(
        num_layers=num_layers,
        freeze_ratio=cfg.early_layer_freeze_ratio,
        base_rank=cfg.lora_rank,
        schedule=cfg.rank_schedule,
    )
    late_layers = [idx for idx, r_val in layer_ranks.items() if r_val > 0]

    # Build optional PEFT `rank_pattern` for depth-ramped rsLoRA
    rank_pattern = {}
    if cfg.rank_schedule == "ramp":
        for idx, r_val in layer_ranks.items():
            if 0 < r_val != cfg.lora_rank:
                rank_pattern[f"\\.layers\\.{idx}\\."] = r_val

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
        extra_peft_kwargs = {"rank_pattern": rank_pattern} if rank_pattern else {}
        try:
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
                **extra_peft_kwargs,
            )
        except TypeError:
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
        "layer_ranks": layer_ranks,
        "per_layer_trainable": per_layer_trainable,
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total_params": sum(p.numel() for p in model.parameters()),
    }
    return model, tokenizer, text_tokenizer, info
