from soulkiller.modeling.templates import format_chat_for_model, detect_response_delimiters
from soulkiller.modeling.loader import compute_layer_rank_schedule, load_backbone_with_late_lora
from soulkiller.modeling.probes import capture_all_layer_vectors, compute_layerwise_drift_profile
from soulkiller.modeling.steering import ExpertSuppressionHook

__all__ = [
    "format_chat_for_model",
    "detect_response_delimiters",
    "compute_layer_rank_schedule",
    "load_backbone_with_late_lora",
    "capture_all_layer_vectors",
    "compute_layerwise_drift_profile",
    "ExpertSuppressionHook",
]
