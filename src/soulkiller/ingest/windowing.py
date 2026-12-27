from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional

from soulkiller.ingest.parsers import RawMessage


def format_system_context_header(
    persona_name: str,
    platform: str,
    channel: str,
    peers: str,
    time_str: str,
    familiarity_label: Optional[str] = None,
    include_ambient: bool = True,
) -> str:
    if not include_ambient:
        return f"You are {persona_name}. Respond naturally in your authentic voice."
    fam_clause = f" | familiarity={familiarity_label}" if familiarity_label else ""
    return (
        f"You are {persona_name}, texting naturally in your authentic voice.\n"
        f"[Context :: platform={platform} | channel={channel} | "
        f"talking_with={peers} | time={time_str}{fam_clause}]"
    )


def build_contextual_conversations(
    messages: List[RawMessage],
    persona_name: str = "v_engram",
    burst_merge_sec: int = 180,
    session_gap_min: int = 90,
    max_context_turns: int = 8,
    include_context_header: bool = True,
    familiarity_fn: Optional[Callable[[str], str]] = None,
) -> List[Dict]:
    """
    Groups messages by thread, segments idle sessions, merges rapid consecutive bursts
    from the same speaker with '\\n', and constructs sliding multi-turn prompt->reply windows.
    """
    by_thread: Dict[str, List[RawMessage]] = {}
    for m in messages:
        by_thread.setdefault(m.thread_id, []).append(m)

    examples: List[Dict] = []
    session_gap_sec = session_gap_min * 60.0

    for _, thread_msgs in by_thread.items():
        thread_msgs = sorted(thread_msgs, key=lambda x: x.timestamp)

        sessions: List[List[RawMessage]] = []
        cur_session: List[RawMessage] = []
        for m in thread_msgs:
            if cur_session and (m.timestamp - cur_session[-1].timestamp) > session_gap_sec:
                sessions.append(cur_session)
                cur_session = []
            cur_session.append(m)
        if cur_session:
            sessions.append(cur_session)

        for sess in sessions:
            bursts: List[Dict] = []
            for m in sess:
                formatted_line = f"{m.reply_to_text}\n{m.text}".strip() if m.reply_to_text else m.text
                if (
                    bursts
                    and bursts[-1]["sender"] == m.sender
                    and bursts[-1]["is_self"] == m.is_self
                    and (m.timestamp - bursts[-1]["end_ts"]) <= burst_merge_sec
                ):
                    bursts[-1]["text"] += "\n" + formatted_line
                    bursts[-1]["end_ts"] = m.timestamp
                else:
                    bursts.append({
                        "sender": m.sender,
                        "is_self": m.is_self,
                        "text": formatted_line,
                        "start_ts": m.timestamp,
                        "end_ts": m.timestamp,
                        "platform": m.platform,
                        "channel": m.channel,
                    })

            external_speakers = {b["sender"] for b in bursts if not b["is_self"]}
            is_multiparty = len(external_speakers) > 1

            role_turns: List[Dict] = []
            for b in bursts:
                role = "assistant" if b["is_self"] else "user"
                body = b["text"]
                if role == "user" and is_multiparty:
                    body = f"@{b['sender']}: {body}"

                if role_turns and role_turns[-1]["role"] == role:
                    role_turns[-1]["content"] += "\n" + body
                    role_turns[-1]["end_ts"] = b["end_ts"]
                else:
                    role_turns.append({
                        "role": role,
                        "content": body,
                        "platform": b["platform"],
                        "channel": b["channel"],
                        "start_ts": b["start_ts"],
                        "end_ts": b["end_ts"],
                        "interlocutors": sorted(external_speakers),
                    })

            for idx, turn in enumerate(role_turns):
                if turn["role"] != "assistant" or idx == 0:
                    continue
                start_idx = max(0, idx - max_context_turns)
                window = role_turns[start_idx:idx]
                while window and window[0]["role"] != "user":
                    window = window[1:]
                if not window:
                    continue

                dt_str = datetime.fromtimestamp(turn["start_ts"], tz=timezone.utc).strftime("%H:%M UTC")
                peers = ", ".join(f"@{p}" for p in turn["interlocutors"][:4]) or "@peer"
                last_incoming = window[-1]["content"]
                fam_label = familiarity_fn(last_incoming) if familiarity_fn else "HIGH"

                sys_prompt = format_system_context_header(
                    persona_name=persona_name,
                    platform=turn["platform"],
                    channel=turn["channel"],
                    peers=peers,
                    time_str=dt_str,
                    familiarity_label=fam_label,
                    include_ambient=include_context_header,
                )

                chat_messages = [{"role": "system", "content": sys_prompt}]
                for w in window:
                    chat_messages.append({"role": w["role"], "content": w["content"]})
                chat_messages.append({"role": "assistant", "content": turn["content"]})

                examples.append({
                    "messages": chat_messages,
                    "prompt_messages": chat_messages[:-1],
                    "ground_truth_reply": turn["content"],
                    "last_incoming_msg": last_incoming,
                    "platform": turn["platform"],
                    "channel": turn["channel"],
                    "interlocutors": peers,
                    "familiarity_label": fam_label,
                    "is_ood_synthetic": False,
                })

    return examples
