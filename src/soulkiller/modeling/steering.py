"""
Contrastive Activation Addition (CAA) / Late-Layer "Anti-Expert" Steering Hook:
Computes `v_expert = normalize(mean(h_textbook_expert) - mean(h_personal_casual))`
across late transformer layers (`cutoff .. L-1`) and dynamically subtracts
`alpha * max(0, high_threshold - familiarity_score) * v_expert` during inference
so unfamiliar STEM/trivia queries cannot snap the model back into 'Professor Mode'.
"""

import re
from typing import Dict, List


class ExpertSuppressionHook:
    def __init__(self, cutoff_layer: int, alpha: float = 0.85, high_threshold: float = 0.52):
        self.cutoff_layer = cutoff_layer
        self.alpha = alpha
        self.high_threshold = high_threshold
        self.layer_vectors: Dict[int, object] = {}
        self._handles: List[object] = []
        self.current_familiarity: float = 1.0

    def _find_decoder_layers(self, model) -> Dict[int, object]:
        layers: Dict[int, object] = {}
        for name, mod in model.named_modules():
            m = re.search(r"\.layers\.(\d+)$", name)
            if m:
                idx = int(m.group(1))
                if idx >= self.cutoff_layer and "vision" not in name.lower():
                    layers[idx] = mod
        return layers

    def fit(self, model, text_tokenizer, expert_texts: List[str], personal_texts: List[str]) -> "ExpertSuppressionHook":
        import torch
        import torch.nn.functional as F

        decoder_layers = self._find_decoder_layers(model)
        if not decoder_layers:
            return self

        def _collect_means(texts: List[str]) -> Dict[int, object]:
            sums: Dict[int, object] = {}
            counts: Dict[int, int] = {}
            for txt in texts:
                captured: Dict[int, object] = {}
                temp_handles = []
                for idx, mod in decoder_layers.items():
                    def _capture(_m, _inp, out, layer_idx=idx):
                        h = out[0] if isinstance(out, tuple) else out
                        captured[layer_idx] = h.detach().float().mean(dim=1).squeeze(0).cpu()
                    temp_handles.append(mod.register_forward_hook(_capture))
                try:
                    inp = text_tokenizer([txt], return_tensors="pt", truncation=True, max_length=512).to(model.device)
                    with torch.no_grad():
                        model(**inp)
                finally:
                    for hd in temp_handles:
                        hd.remove()
                for idx, vec in captured.items():
                    sums[idx] = vec if idx not in sums else (sums[idx] + vec)
                    counts[idx] = counts.get(idx, 0) + 1
            return {idx: sums[idx] / max(1, counts[idx]) for idx in sums}

        expert_means = _collect_means(expert_texts)
        personal_means = _collect_means(personal_texts)

        for idx in expert_means:
            if idx in personal_means:
                diff = expert_means[idx] - personal_means[idx]
                self.layer_vectors[idx] = F.normalize(diff, dim=0)
        return self

    def attach(self, model) -> None:
        self.detach()
        decoder_layers = self._find_decoder_layers(model)
        for idx, mod in decoder_layers.items():
            if idx not in self.layer_vectors:
                continue

            def _steer_hook(_m, _inp, out, layer_idx=idx):
                gate = max(0.0, self.high_threshold - self.current_familiarity) / max(1e-5, self.high_threshold)
                if gate <= 0.0:
                    return out
                h = out[0] if isinstance(out, tuple) else out
                v = self.layer_vectors[layer_idx].to(device=h.device, dtype=h.dtype)
                # Scale slightly relative to activation norm for stability across layer depths
                scale = self.alpha * gate
                steered = h - scale * v.view(1, 1, -1)
                if isinstance(out, tuple):
                    return (steered,) + out[1:]
                return steered

            self._handles.append(mod.register_forward_hook(_steer_hook))

    def set_query_familiarity(self, familiarity_score: float) -> None:
        self.current_familiarity = float(familiarity_score)

    def detach(self) -> None:
        for hd in self._handles:
            hd.remove()
        self._handles.clear()
