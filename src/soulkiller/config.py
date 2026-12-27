from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Set
import json


@dataclass
class PersonaConfig:
    name: str = "v_engram"
    handles: List[str] = field(default_factory=lambda: ["v_engram"])

    @property
    def normalized_handles(self) -> Set[str]:
        ids = {h.strip().lstrip("@").lower() for h in self.handles if h.strip()}
        ids.add(self.name.strip().lstrip("@").lower())
        return ids


@dataclass
class DataConfig:
    upload_dir: str = "./soulkiller_raw_exports"
    drive_source: str = ""
    source_mode: str = "synthetic_demo_plus_uploads"
    scrub_pii: bool = True
    burst_merge_seconds: int = 180
    session_gap_minutes: int = 90
    max_context_turns: int = 8
    include_ambient_context_tag: bool = True
    eval_holdout_ratio: float = 0.10


@dataclass
class EpistemicConfig:
    enabled: bool = True
    ood_mix_ratio: float = 0.12
    hedged_mix_ratio: float = 0.06
    high_familiarity_threshold: float = 0.52
    low_familiarity_threshold: float = 0.30
    knn_neighbors: int = 5
    enable_activation_steering: bool = True
    steering_alpha: float = 0.85


@dataclass
class ModelConfig:
    backbone: str = "unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit"
    max_seq_length: int = 2048
    load_in_4bit: bool = True
    early_layer_freeze_ratio: float = 0.55
    lora_rank: int = 32
    lora_alpha: int = 32
    rank_schedule: str = "ramp"  # "step" (uniform late rank) or "ramp" (half-rank transition -> full-rank top decode)
    use_rslora: bool = True


@dataclass
class SFTStageConfig:
    output_dir: str = "./checkpoints/sft"
    max_steps: int = 150
    learning_rate: float = 1.5e-4
    per_device_batch_size: int = 2
    gradient_accumulation_steps: int = 4


@dataclass
class GRPOStageConfig:
    output_dir: str = "./checkpoints/grpo"
    max_steps: int = 100
    learning_rate: float = 8.0e-6
    num_generations: int = 4
    gradient_accumulation_steps: int = 2
    max_completion_length: int = 192
    kl_beta: float = 0.03


@dataclass
class SoulkillerConfig:
    persona: PersonaConfig = field(default_factory=PersonaConfig)
    data: DataConfig = field(default_factory=DataConfig)
    epistemic: EpistemicConfig = field(default_factory=EpistemicConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    sft: SFTStageConfig = field(default_factory=SFTStageConfig)
    grpo: GRPOStageConfig = field(default_factory=GRPOStageConfig)
    seed: int = 2077

    @classmethod
    def from_yaml(cls, path: str | Path) -> "SoulkillerConfig":
        raw_text = Path(path).read_text(encoding="utf-8")
        try:
            import yaml
            raw = yaml.safe_load(raw_text) or {}
        except ImportError:
            raw = _parse_simple_yaml(raw_text)
        return cls(
            persona=PersonaConfig(**raw.get("persona", {})),
            data=DataConfig(**raw.get("data", {})),
            epistemic=EpistemicConfig(**raw.get("epistemic", {})),
            model=ModelConfig(**raw.get("model", {})),
            sft=SFTStageConfig(**raw.get("sft", {})),
            grpo=GRPOStageConfig(**raw.get("grpo", {})),
            seed=int(raw.get("seed", 2077)),
        )


def _parse_scalar(val: str):
    v = val.strip()
    if (v.startswith('"') and v.endswith('"')) or (v.startswith("'") and v.endswith("'")):
        return v[1:-1]
    if v.lower() == "true":
        return True
    if v.lower() == "false":
        return False
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        return v


def _parse_simple_yaml(text: str) -> dict:
    """Zero-dependency fallback parser for simple 2-level YAML configs."""
    result: dict = {}
    cur_section = None
    cur_list_key = None
    for raw_line in text.splitlines():
        # Strip inline comments outside quotes
        line = raw_line
        if "#" in line:
            in_q = False
            for idx, ch in enumerate(line):
                if ch in ('"', "'"):
                    in_q = not in_q
                elif ch == "#" and not in_q:
                    line = line[:idx]
                    break
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        stripped = line.strip()
        if indent == 0 and stripped.endswith(":"):
            cur_section = stripped[:-1].strip()
            result[cur_section] = {}
            cur_list_key = None
        elif indent == 0 and ":" in stripped:
            k, v = stripped.split(":", 1)
            result[k.strip()] = _parse_scalar(v)
            cur_section = None
            cur_list_key = None
        elif cur_section is not None:
            if stripped.startswith("- ") and cur_list_key is not None:
                result[cur_section][cur_list_key].append(_parse_scalar(stripped[2:]))
            elif ":" in stripped:
                k, v = stripped.split(":", 1)
                k = k.strip()
                if not v.strip():
                    result[cur_section][k] = []
                    cur_list_key = k
                else:
                    result[cur_section][k] = _parse_scalar(v)
                    cur_list_key = None
    return result
