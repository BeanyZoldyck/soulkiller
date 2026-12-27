from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from typing import List, Set


@dataclass
class RawMessage:
    timestamp: float
    sender: str
    is_self: bool
    text: str
    platform: str
    channel: str
    thread_id: str
    reply_to_text: str = ""


def fix_meta_mojibake(s: str) -> str:
    """Repairs Meta/Instagram JSON exports where UTF-8 bytes were serialized as Latin-1."""
    if not s:
        return ""
    if any(ch in s for ch in ("\u00e2", "\u00f0", "\u00c3", "\u00c2")):
        try:
            return s.encode("latin1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            return s
    return s


def clean_message_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\r\n", "\n").strip()
    return re.sub(r"\n{3,}", "\n\n", text)


def is_target_user(sender: str, self_ids: Set[str]) -> bool:
    return sender.strip().lstrip("@").lower() in self_ids


def parse_iso_timestamp(ts_val) -> float:
    if isinstance(ts_val, (int, float)):
        return float(ts_val) / 1000.0 if ts_val > 1e11 else float(ts_val)
    if isinstance(ts_val, str):
        ts_str = ts_val.strip()
        if ts_str.isdigit():
            val = int(ts_str)
            return float(val) / 1000.0 if val > 1e11 else float(val)
        try:
            return datetime.fromisoformat(ts_str.replace("Z", "+00:00")).timestamp()
        except ValueError:
            pass
    return datetime.now(timezone.utc).timestamp()


def parse_discord_json(filepath: str, self_ids: Set[str], default_self_name: str = "self") -> List[RawMessage]:
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    out: List[RawMessage] = []

    if isinstance(data, dict) and "messages" in data and "channel" in data:
        ch_name = data.get("channel", {}).get("name", Path(filepath).stem)
        guild_name = data.get("guild", {}).get("name", "DM")
        channel_label = f"{guild_name}/#{ch_name}" if guild_name != "DM" else f"dm:{ch_name}"
        thread_id = f"discord::{data.get('channel', {}).get('id', ch_name)}"

        msg_lookup = {m.get("id"): m for m in data["messages"] if isinstance(m, dict) and "id" in m}
        for m in data["messages"]:
            if m.get("type") not in (None, "Default", "Reply"):
                continue
            author = m.get("author", {})
            if author.get("isBot"):
                continue
            sender = author.get("name") or author.get("nickname") or "unknown"
            text = clean_message_text(m.get("content", ""))
            if not text:
                continue
            ref_text = ""
            ref_id = (m.get("reference") or {}).get("messageId")
            if ref_id and ref_id in msg_lookup:
                ref_author = (msg_lookup[ref_id].get("author") or {}).get("name", "someone")
                ref_body = clean_message_text(msg_lookup[ref_id].get("content", ""))[:120]
                if ref_body:
                    ref_text = f'[replying to @{ref_author}: "{ref_body}"]'
            out.append(RawMessage(
                timestamp=parse_iso_timestamp(m.get("timestamp", 0)),
                sender=sender,
                is_self=is_target_user(sender, self_ids),
                text=text,
                platform="discord",
                channel=channel_label,
                thread_id=thread_id,
                reply_to_text=ref_text,
            ))
    elif isinstance(data, list) and data and isinstance(data[0], dict) and "Contents" in data[0]:
        thread_id = f"discord_pkg::{Path(filepath).parent.name}"
        for m in data:
            text = clean_message_text(m.get("Contents", ""))
            if not text:
                continue
            out.append(RawMessage(
                timestamp=parse_iso_timestamp(m.get("Timestamp", 0)),
                sender=default_self_name,
                is_self=True,
                text=text,
                platform="discord",
                channel=f"channel_{Path(filepath).parent.name}",
                thread_id=thread_id,
            ))
    return sorted(out, key=lambda x: x.timestamp)


def parse_instagram_json(filepath: str, self_ids: Set[str]) -> List[RawMessage]:
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not (isinstance(data, dict) and "participants" in data and "messages" in data):
        return []
    title = fix_meta_mojibake(data.get("title", Path(filepath).parent.name))
    thread_id = f"instagram::{Path(filepath).parent.name}"
    out: List[RawMessage] = []
    for m in data["messages"]:
        sender = fix_meta_mojibake(m.get("sender_name", "unknown"))
        text = clean_message_text(fix_meta_mojibake(m.get("content", "")))
        if not text or text.lower() in ("liked a message", "reacted ❤️ to your message"):
            continue
        out.append(RawMessage(
            timestamp=parse_iso_timestamp(m.get("timestamp_ms", 0)),
            sender=sender,
            is_self=is_target_user(sender, self_ids),
            text=text,
            platform="instagram",
            channel=f"ig_dm:{title}",
            thread_id=thread_id,
        ))
    return sorted(out, key=lambda x: x.timestamp)


def parse_twitter_archive(filepath: str, self_ids: Set[str]) -> List[RawMessage]:
    with open(filepath, "r", encoding="utf-8") as f:
        raw = f.read().strip()
    if "=" in raw[:80] and not raw.lstrip().startswith(("[", "{")):
        raw = raw.split("=", 1)[1].strip().rstrip(";")
    data = json.loads(raw)
    out: List[RawMessage] = []
    if not isinstance(data, list):
        return out
    for entry in data:
        conv = entry.get("dmConversation")
        if not conv:
            continue
        conv_id = conv.get("conversationId", "unknown")
        for msg_wrap in conv.get("messages", []):
            mc = msg_wrap.get("messageCreate")
            if not mc:
                continue
            sender = str(mc.get("senderId", "unknown"))
            text = clean_message_text(mc.get("text", ""))
            if not text:
                continue
            out.append(RawMessage(
                timestamp=parse_iso_timestamp(mc.get("createdAt", 0)),
                sender=sender,
                is_self=is_target_user(sender, self_ids),
                text=text,
                platform="twitter",
                channel=f"x_dm:{conv_id}",
                thread_id=f"twitter::{conv_id}",
            ))
    return sorted(out, key=lambda x: x.timestamp)


def parse_universal_jsonl(filepath: str, self_ids: Set[str]) -> List[RawMessage]:
    out: List[RawMessage] = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            sender = str(row.get("sender", "unknown"))
            text = clean_message_text(str(row.get("text", "")))
            if not text:
                continue
            platform = str(row.get("platform", "custom"))
            channel = str(row.get("channel", "dm"))
            thread_id = str(row.get("thread_id", f"{platform}::{channel}"))
            is_self = bool(row["is_self"]) if "is_self" in row else is_target_user(sender, self_ids)
            out.append(RawMessage(
                timestamp=parse_iso_timestamp(row.get("timestamp", 0)),
                sender=sender,
                is_self=is_self,
                text=text,
                platform=platform,
                channel=channel,
                thread_id=thread_id,
                reply_to_text=str(row.get("reply_to_text", "")),
            ))
    return sorted(out, key=lambda x: x.timestamp)


def discover_and_load_exports(upload_dir: str, self_ids: Set[str], default_self_name: str = "self") -> List[RawMessage]:
    all_msgs: List[RawMessage] = []
    if not os.path.exists(upload_dir):
        return all_msgs
    for root, _, files in os.walk(upload_dir):
        for fname in sorted(files):
            fpath = os.path.join(root, fname)
            lower = fname.lower()
            try:
                if lower.endswith(".jsonl"):
                    all_msgs.extend(parse_universal_jsonl(fpath, self_ids))
                elif lower.startswith("message_") and lower.endswith(".json"):
                    all_msgs.extend(parse_instagram_json(fpath, self_ids))
                elif "direct-messages" in lower and (lower.endswith(".js") or lower.endswith(".json")):
                    all_msgs.extend(parse_twitter_archive(fpath, self_ids))
                elif lower.endswith(".json"):
                    msgs = parse_instagram_json(fpath, self_ids)
                    if not msgs:
                        msgs = parse_discord_json(fpath, self_ids, default_self_name=default_self_name)
                    all_msgs.extend(msgs)
            except Exception as exc:
                print(f"[soulkiller.ingest] Warning: skipped {fpath}: {exc}")
    return all_msgs
