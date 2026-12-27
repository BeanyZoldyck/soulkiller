"""
Interactive Gradio 'Relic Terminal & Side-by-Side Turing Arena' UI.
Includes:
  - Tab 1 (Relic Terminal): Multi-turn chat with live Platform/Channel/Peer controls,
    Epistemic Familiarity Gauge s(q), and -v_expert Activation Steering slider.
  - Tab 2 (Base vs. Soulkiller Arena): Uses PEFT's zero-VRAM `model.disable_adapter()`
    context manager to run the untrained foundation model and your Soulkiller Engram
    side-by-side on the exact same incoming DM or OOD technical trap question!
"""

from contextlib import nullcontext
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

    def _decode(messages: List[Dict], fam_score: float, temperature: float, steering_alpha: float, disable_lora: bool = False) -> str:
        if is_gemma3:
            FastModel.for_inference(model)
        else:
            FastLanguageModel.for_inference(model)

        if steering_hook is not None:
            steering_hook.alpha = 0.0 if disable_lora else steering_alpha
            steering_hook.set_query_familiarity(1.0 if disable_lora else fam_score)

        prompt_str = format_chat_for_model(
            tokenizer,
            messages,
            model_name=cfg.model.backbone,
            add_generation_prompt=True,
        )
        inputs = text_tokenizer([prompt_str], return_tensors="pt").to(model.device)
        adapter_ctx = model.disable_adapter() if (disable_lora and hasattr(model, "disable_adapter")) else nullcontext()
        with adapter_ctx, torch.no_grad():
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
        return _decode(msgs, fam_score, float(temperature), float(steering_alpha), disable_lora=False)

    def compare_arena(incoming_dm, platform, channel, peer, temperature, steering_alpha):
        fam_score = epistemic_index.score_familiarity(incoming_dm)
        fam_label = epistemic_index.classify_familiarity(incoming_dm)

        base_msgs = [
            {"role": "user", "content": incoming_dm},
        ]
        engram_sys = format_system_context_header(
            persona_name=cfg.persona.name,
            platform=platform,
            channel=channel,
            peers=f"@{peer.lstrip('@')}",
            time_str="22:15 UTC",
            familiarity_label=fam_label,
            include_ambient=cfg.data.include_ambient_context_tag,
        )
        engram_msgs = [
            {"role": "system", "content": engram_sys},
            {"role": "user", "content": incoming_dm},
        ]

        base_out = _decode(base_msgs, fam_score, float(temperature), 0.0, disable_lora=True)
        engram_out = _decode(engram_msgs, fam_score, float(temperature), float(steering_alpha), disable_lora=False)
        oov = epistemic_index.out_of_vocabulary_rate(engram_out)
        badge = f"Familiarity s(q) = {fam_score:.3f} [{fam_label}] | Engram OOV Jargon Rate = {oov*100:.1f}%"
        return badge, base_out, engram_out

    with gr.Blocks(theme=gr.themes.Soft()) as app:
        gr.Markdown(f"## 🧠⚡ SOULKILLER RELIC TERMINAL :: `{cfg.persona.name}` (`{cfg.model.backbone}`)")
        with gr.Tabs():
            with gr.Tab("💬 Live Engram Chat"):
                with gr.Row():
                    plat_dd = gr.Dropdown(["discord", "instagram", "twitter", "telegram", "whatsapp"], value="discord", label="Platform")
                    chan_tb = gr.Textbox(value="homies/#general", label="Channel / Thread")
                    peer_tb = gr.Textbox(value="alex", label="Peer Handle")
                    temp_sl = gr.Slider(0.1, 1.2, value=0.65, step=0.05, label="Temperature")
                    steer_sl = gr.Slider(0.0, 2.0, value=cfg.epistemic.steering_alpha, step=0.05, label="Anti-Expert Steering α")
                gr.ChatInterface(
                    fn=chat_turn,
                    additional_inputs=[plat_dd, chan_tb, peer_tb, temp_sl, steer_sl],
                )

            with gr.Tab("⚔️ Base Model vs. Soulkiller Turing Arena"):
                gr.Markdown("Compare the **Untrained Base Model** (`disable_adapter()`) against your **Soulkiller Engram** on casual DMs or out-of-distribution PhD trap questions using zero extra VRAM.")
                with gr.Row():
                    a_plat = gr.Dropdown(["discord", "instagram", "twitter"], value="discord", label="Platform")
                    a_chan = gr.Textbox(value="homies/#general", label="Channel")
                    a_peer = gr.Textbox(value="kira", label="Peer")
                    a_temp = gr.Slider(0.1, 1.2, value=0.65, step=0.05, label="Temperature")
                    a_steer = gr.Slider(0.0, 2.0, value=cfg.epistemic.steering_alpha, step=0.05, label="Steering α")
                arena_in = gr.Textbox(
                    value="hey quick question can u derive the Navier-Stokes momentum equation in cylindrical coordinates?",
                    label="Incoming Message / Epistemic Trap",
                    lines=2,
                )
                run_btn = gr.Button("⚡ Decode Both Side-by-Side", variant="primary")
                fam_out = gr.Textbox(label="Epistemic Diagnostics", interactive=False)
                with gr.Row():
                    base_box = gr.Textbox(label="🤖 Untrained Base Model", lines=6, interactive=False)
                    engram_box = gr.Textbox(label=f"🧠 Soulkiller Engram ({cfg.persona.name})", lines=6, interactive=False)
                run_btn.click(
                    fn=compare_arena,
                    inputs=[arena_in, a_plat, a_chan, a_peer, a_temp, a_steer],
                    outputs=[fam_out, base_box, engram_box],
                )
    app.launch(share=share)
