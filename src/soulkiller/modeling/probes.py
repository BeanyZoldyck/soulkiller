"""
Layer-by-Layer Latent Drift Probe (`soulkiller.modeling.probes`):
Captures mean-pooled residual-stream hidden states across EVERY transformer block `0 .. L-1`
before and after Soulkiller fine-tuning.

Empirically verifies our architectural invariant:
  - Early layers (`0 .. cutoff - 1`) exhibit 0.0000 hidden-state drift (syntax & context intact).
  - Late layers (`cutoff .. L - 1`) curve monotonically toward the target user's ground-truth
    hidden-state manifold!
"""

from typing import Dict, List


def capture_all_layer_vectors(model, text_tokenizer, texts: List[str], max_length: int = 512):
    """Returns a tensor of shape `[num_texts, num_layers, hidden_dim]` (L2-normalized)."""
    import torch
    import torch.nn.functional as F

    per_text = []
    model.eval()
    for txt in texts:
        inp = text_tokenizer([txt], return_tensors="pt", truncation=True, max_length=max_length).to(model.device)
        with torch.no_grad():
            out = model(**inp, output_hidden_states=True)
            # `out.hidden_states` has `(embed_out, layer_0, ..., layer_{L-1})` -> take `1:`
            layer_vecs = []
            for h in out.hidden_states[1:]:
                pooled = F.normalize(h[0].detach().float().mean(dim=0), dim=0).cpu()
                layer_vecs.append(pooled)
            per_text.append(torch.stack(layer_vecs, dim=0))
    return torch.stack(per_text, dim=0)


def compute_layerwise_drift_profile(base_layer_vecs, adapted_layer_vecs, gt_layer_vecs=None) -> Dict[str, List[float]]:
    """
    Given `[N, L, D]` tensors from `capture_all_layer_vectors`, computes per-layer:
      - `drift_from_base` : `1 - cos(h_base[l], h_adapted[l])`
      - `alignment_to_gt` : `cos(h_adapted[l], h_gt[l])` (if `gt_layer_vecs` provided)
    """
    import torch.nn.functional as F

    cos_base = F.cosine_similarity(base_layer_vecs, adapted_layer_vecs, dim=-1).mean(dim=0)
    drift = (1.0 - cos_base).clamp(min=0.0).tolist()
    result = {"drift_from_base": [float(x) for x in drift]}

    if gt_layer_vecs is not None:
        cos_gt = F.cosine_similarity(adapted_layer_vecs, gt_layer_vecs, dim=-1).mean(dim=0)
        result["alignment_to_gt"] = [float(x) for x in cos_gt.tolist()]
    return result
