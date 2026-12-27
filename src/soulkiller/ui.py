"""
Interactive Gradio 'Relic Terminal' UI for chatting with a trained Soulkiller Engram.
Displays live Epistemic Familiarity s(q) and dynamically gates the late-layer
-v_expert activation steering hook when out-of-distribution topics arrive.
"""

import re
from typing import Dict, List, Optional

from soulkiller.config import SoulkillerConfig
from soulkiller.fingerprint.epistemic import EpistemicBoundaryIndex
from soulkiller.ingest.windowing import format_system_context_header
from soulkiller.modeling.steering import ExpertSuppressionHook
from soulkiller.modeling.templates import format_chat_for_model


def launch_relic_ui(
    model,
    tokenizer,
    text_tokenizer,
    cfg: SoulkillerConfig,
    epistemic_index: EpistemicBoundaryIndex,
    steering_hook: Optional[ExpertSuppressionHook] = None,
    is_gemma3: bool = False,
    share: bool = False,
):
    import gradio as gr
    import torch
    from unsloth import FastLanguageModel, FastModel

    def generate_reply(messages: List[Dict], familiarity_score: float, temperature: float, steering_alpha: float) -> str:
        if is_gemma3:
            FastModel.for_inference(model)
        else:
            FastLanguageModel.for_inference(model)

        if steering_hook is not None:
            steering_hook.alpha = steering_alpha
            steering_hook.set_query_familiarity(familiarity_score)

        prompt_str = format_chat_for_model(
            tokenizer,
            messages,
            model_name=cfg.model.backbone,
            add_generation_prompt=True,
        )
        inputs = text_tokenizer([prompt_str], return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=160,
                temperature=temperature,
                top_p=0.9,
                top_k=40,
                do_sample=(temperature > 0),
                pad_token_id=text_tokenizer.eos_token_id,
            )
        gen_toks = outputs[0][inputs["input_ids"].shape[1]:]
        reply = text_tokenizer.decode(gen_toks, skip_special_tokens=True).strip()
        return re.sub(r"^<think>\s*</think>\s*", "", reply).strip()

    def chat_turn(user_msg, history, platform, channel, peer, temperature, steering_alpha):
        fam_score = epistemic_index.score_familiarity(user_msg)
        fam_label = epistemic_index.classify_familiarity(user_msg)
        sys_ctx = format_system_context_header(
            persona_name=cfg.persona.name,
            platform=platform,
            channel=channel,
            peers=f"@{peer.lstrip('@')}",
            time_str="22:15 UTC",
            familiarity_label=fam_label,
            include_ambient=cfg.data.include_ambient_context_tag,
        )
        msgs = [{"role": "system", "content": sys_ctx}]
        for item in history:
            if isinstance(item, dict) and "role" in item and "content" in item:
                msgs.append({"role": item["role"], "content": str(item["content"])})
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                u, a = item
                if u:
                    msgs.append({"role": "user", "content": str(u)})
                if a:
                    msgs.append({"role": "assistant", "content": str(a)})
        msgs.append({"role": "user", "content": user_msg})
        return generate_reply(msgs, fam_score, float(temperature), float(steering_alpha))

    with gr.Blocks(theme=gr.themes.Soft()) as app:
        gr.Markdown(f"## 🧠⚡ SOULKILLER RELIC TERMINAL :: `{cfg.persona.name}` (`{cfg.model.backbone}`)")
        with gr.Row():
            plat_dd = gr.Dropdown(["discord", "instagram", "twitter"], value="discord", label="Platform")
            chan_tb = gr.Textbox(value="homies/#general", label="Channel / Thread")
            peer_tb = gr.Textbox(value="alex", label="Peer Handle")
            temp_sl = gr.Slider(0.1, 1.2, value=0.65, step=0.05, label="Temperature")
            steer_sl = gr.Slider(0.0, 2.0, value=cfg.epistemic.steering_alpha, step=0.05, label="Anti-Expert Steering α")
        gr.ChatInterface(
            fn=chat_turn,
            additional_inputs=[plat_dd, chan_tb, peer_tb, temp_sl, steer_sl],
        )
    app.launch(share=share)
