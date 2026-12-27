from dataclasses import dataclass
from datetime import datetime, timezone
import email.utils
import json
import os
from pathlib import Path
import re
from typing import Dict, List, Set

from soulkiller.ingest.privacy import scrub_sensitive_text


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


def clean_message_text(text: str, scrub_pii: bool = True) -> str:
    if not text:
        return ""
    text = text.replace("\r\n", "\n").strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    if scrub_pii:
        text, _ = scrub_sensitive_text(text, enabled=True)
    return text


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
        # Twitter `created_at` RFC-2822 format e.g. "Fri Nov 06 21:14:05 +0000 2026"
        try:
            dt = email.utils.parsedate_to_datetime(ts_str)
            if dt is not None:
                return dt.timestamp()
        except (TypeError, ValueError):
            pass
    return datetime.now(timezone.utc).timestamp()


def _strip_js_export_prefix(raw: str) -> str:
    if "=" in raw[:90] and not raw.lstrip().startswith(("[", "{")):
        return raw.split("=", 1)[1].strip().rstrip(";")
    return raw


# --- 1. Discord Parser (DiscordChatExporter JSON & Official GDPR Data Package) ---
def parse_discord_json(
    filepath: str,
    self_ids: Set[str],
    default_self_name: str = "self",
    scrub_pii: bool = True,
) -> List[RawMessage]:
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
            text = clean_message_text(m.get("content", ""), scrub_pii=scrub_pii)
            if not text:
                continue
            ref_text = ""
            ref_id = (m.get("reference") or {}).get("messageId")
            if ref_id and ref_id in msg_lookup:
                ref_author = (msg_lookup[ref_id].get("author") or {}).get("name", "someone")
                ref_body = clean_message_text(msg_lookup[ref_id].get("content", ""), scrub_pii=scrub_pii)[:120]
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
        parent = Path(filepath).parent
        channel_label = f"channel_{parent.name}"
        sibling_meta = parent / "channel.json"
        if sibling_meta.exists():
            try:
                cmeta = json.loads(sibling_meta.read_text(encoding="utf-8"))
                cname = cmeta.get("name") or f"dm_{cmeta.get('id', parent.name)}"
                gname = (cmeta.get("guild") or {}).get("name")
                channel_label = f"{gname}/#{cname}" if gname else cname
            except Exception:
                pass
        thread_id = f"discord_pkg::{parent.name}"
        parsed_rows = []
        for m in data:
            text = clean_message_text(m.get("Contents", ""), scrub_pii=scrub_pii)
            if not text:
                continue
            parsed_rows.append((parse_iso_timestamp(m.get("Timestamp", 0)), text))
        parsed_rows.sort(key=lambda item: item[0])

        last_ts = -1e18
        for ts, text in parsed_rows:
            if (ts - last_ts) > 180.0:
                out.append(RawMessage(
                    timestamp=ts - 5.0,
                    sender="channel_context",
                    is_self=False,
                    text=f"[Active conversation in {channel_label}]",
                    platform="discord",
                    channel=channel_label,
                    thread_id=thread_id,
                ))
            out.append(RawMessage(
                timestamp=ts,
                sender=default_self_name,
                is_self=True,
                text=text,
                platform="discord",
                channel=channel_label,
                thread_id=thread_id,
            ))
            last_ts = ts
    return sorted(out, key=lambda x: x.timestamp)


# --- 2. Instagram / Meta Messenger Export Parser ---
def parse_instagram_json(filepath: str, self_ids: Set[str], scrub_pii: bool = True) -> List[RawMessage]:
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not (isinstance(data, dict) and "participants" in data and "messages" in data):
        return []
    title = fix_meta_mojibake(data.get("title", Path(filepath).parent.name))
    thread_id = f"instagram::{Path(filepath).parent.name}"
    out: List[RawMessage] = []
    for m in data["messages"]:
        sender = fix_meta_mojibake(m.get("sender_name", "unknown"))
        text = clean_message_text(fix_meta_mojibake(m.get("content", "")), scrub_pii=scrub_pii)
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


# --- 3. Twitter / X Archive DMs (`direct-messages.js`) & Public Posts/Replies (`tweets.js`) ---
def parse_twitter_archive(
    filepath: str,
    self_ids: Set[str],
    default_self_name: str = "self",
    scrub_pii: bool = True,
) -> List[RawMessage]:
    with open(filepath, "r", encoding="utf-8") as f:
        raw = _strip_js_export_prefix(f.read().strip())
    data = json.loads(raw)
    out: List[RawMessage] = []
    if not isinstance(data, list):
        return out

    # Check if `tweets.js` archive (`[{"tweet": {...}}, ...]`)
    if data and isinstance(data[0], dict) and "tweet" in data[0]:
        tweet_by_id: Dict[str, Dict] = {}
        for entry in data:
            tw = entry.get("tweet") or {}
            if "id_str" in tw:
                tweet_by_id[str(tw["id_str"])] = tw

        for entry in data:
            tw = entry.get("tweet") or {}
            full_text = str(tw.get("full_text") or tw.get("text") or "").strip()
            # Skip pure retweets (not authored by target user)
            if not full_text or full_text.startswith("RT @"):
                continue
            # Strip leading `@handle ` mentions in replies
            cleaned_body = re.sub(r"^(?:@[A-Za-z0-9_]+\s+)+", "", full_text).strip()
            cleaned_body = clean_message_text(cleaned_body, scrub_pii=scrub_pii)
            if not cleaned_body:
                continue

            ts = parse_iso_timestamp(tw.get("created_at", 0))
            tid = str(tw.get("id_str", ts))
            reply_to_id = tw.get("in_reply_to_status_id_str")
            reply_to_user = tw.get("in_reply_to_screen_name")

            # Synthetic prompt turn representing either parent tweet context or timeline thought trigger
            if reply_to_id and str(reply_to_id) in tweet_by_id:
                parent_txt = clean_message_text(tweet_by_id[str(reply_to_id)].get("full_text", ""), scrub_pii=scrub_pii)
                prompt_sender = reply_to_user or default_self_name
                if not is_target_user(prompt_sender, self_ids):
                    out.append(RawMessage(
                        timestamp=ts - 15.0,
                        sender=prompt_sender,
                        is_self=False,
                        text=parent_txt,
                        platform="twitter",
                        channel="x_timeline:replies",
                        thread_id=f"twitter_reply::{tid}",
                    ))
                else:
                    # Self-thread continuation
                    out.append(RawMessage(
                        timestamp=ts - 15.0,
                        sender="timeline_context",
                        is_self=False,
                        text=f"[Continuing your X thread after: \"{parent_txt[:140]}\"]",
                        platform="twitter",
                        channel="x_timeline:thread",
                        thread_id=f"twitter_thread::{tid}",
                    ))
            elif reply_to_user:
                out.append(RawMessage(
                    timestamp=ts - 15.0,
                    sender=reply_to_user,
                    is_self=False,
                    text=f"[Replying to @{reply_to_user} on X]",
                    platform="twitter",
                    channel=f"x_reply:@{reply_to_user}",
                    thread_id=f"twitter_ext_reply::{tid}",
                ))
            else:
                out.append(RawMessage(
                    timestamp=ts - 15.0,
                    sender="timeline_prompt",
                    is_self=False,
                    text="post a raw thought or update to your X timeline",
                    platform="twitter",
                    channel="x_timeline:post",
                    thread_id=f"twitter_post::{tid}",
                ))

            out.append(RawMessage(
                timestamp=ts,
                sender=default_self_name,
                is_self=True,
                text=cleaned_body,
                platform="twitter",
                channel="x_timeline",
                thread_id=(
                    f"twitter_reply::{tid}" if (reply_to_id and str(reply_to_id) in tweet_by_id and not is_target_user(reply_to_user or default_self_name, self_ids))
                    else f"twitter_thread::{tid}" if (reply_to_id and str(reply_to_id) in tweet_by_id)
                    else f"twitter_ext_reply::{tid}" if reply_to_user
                    else f"twitter_post::{tid}"
                ),
            ))
        return sorted(out, key=lambda x: x.timestamp)

    # Otherwise `direct-messages.js`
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
            text = clean_message_text(mc.get("text", ""), scrub_pii=scrub_pii)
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


# --- 4. Telegram Desktop JSON Export (`result.json`) ---
def parse_telegram_json(filepath: str, self_ids: Set[str], scrub_pii: bool = True) -> List[RawMessage]:
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        return []

    # Telegram exports either a single chat dict or `{"chats": {"list": [...]}}`
    chats = []
    if "chats" in data and isinstance(data["chats"], dict) and "list" in data["chats"]:
        chats = data["chats"]["list"]
    elif "messages" in data and "type" in data and str(data.get("type", "")).endswith(("chat", "group", "supergroup")):
        chats = [data]
    else:
        return []

    out: List[RawMessage] = []
    for chat in chats:
        cname = str(chat.get("name") or chat.get("id") or "chat")
        cid = str(chat.get("id", cname))
        for m in chat.get("messages", []):
            if m.get("type") != "message":
                continue
            sender = str(m.get("from") or m.get("from_id") or "unknown")
            raw_text = m.get("text", "")
            if isinstance(raw_text, list):
                parts = [seg if isinstance(seg, str) else str(seg.get("text", "")) for seg in raw_text]
                raw_text = "".join(parts)
            text = clean_message_text(str(raw_text), scrub_pii=scrub_pii)
            if not text:
                continue
            ts = parse_iso_timestamp(m.get("date_unixtime") or m.get("date", 0))
            out.append(RawMessage(
                timestamp=ts,
                sender=sender,
                is_self=is_target_user(sender, self_ids),
                text=text,
                platform="telegram",
                channel=f"tg:{cname}",
                thread_id=f"telegram::{cid}",
            ))
    return sorted(out, key=lambda x: x.timestamp)


# --- 5. WhatsApp Text Export (`_chat.txt` / `WhatsApp Chat *.txt`) ---
WHATSAPP_LINE_RE = re.compile(
    r"^\[?(\d{1,2}/\d{1,2}/\d{2,4}),?\s+(\d{1,2}:\d{2}(?::\d{2})?(?:\s*[APap][Mm])?)\]?\s*(?:-|\u2013)?\s*([^:]+):\s*(.*)$"
)

def parse_whatsapp_txt(filepath: str, self_ids: Set[str], scrub_pii: bool = True) -> List[RawMessage]:
    chat_title = Path(filepath).stem.replace("WhatsApp Chat with ", "").strip() or "chat"
    thread_id = f"whatsapp::{chat_title}"
    entries: List[Dict] = []

    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.rstrip("\r\n").lstrip("\u200e\ufeff")
            m = WHATSAPP_LINE_RE.match(line)
            if m:
                d_str, t_str, sender, body = m.groups()
                entries.append({"dt": f"{d_str} {t_str}", "sender": sender.strip(), "body": body})
            elif entries and line.strip():
                entries[-1]["body"] += "\n" + line

    out: List[RawMessage] = []
    base_ts = 1735689600.0
    for idx, item in enumerate(entries):
        body_low = item["body"].strip().lower()
        if not body_low or "<media omitted>" in body_low or "image omitted" in body_low or "end-to-end encrypted" in body_low:
            continue
        ts = base_ts + idx * 45.0
        for fmt in ("%m/%d/%y %H:%M:%S", "%m/%d/%Y %H:%M:%S", "%m/%d/%y %H:%M", "%m/%d/%Y %H:%M", "%m/%d/%y %I:%M:%S %p", "%m/%d/%y %I:%M %p"):
            try:
                ts = datetime.strptime(item["dt"].upper(), fmt).replace(tzinfo=timezone.utc).timestamp()
                break
            except ValueError:
                continue
        text = clean_message_text(item["body"], scrub_pii=scrub_pii)
        if not text:
            continue
        out.append(RawMessage(
            timestamp=ts,
            sender=item["sender"],
            is_self=is_target_user(item["sender"], self_ids),
            text=text,
            platform="whatsapp",
            channel=f"wa:{chat_title}",
            thread_id=thread_id,
        ))
    return sorted(out, key=lambda x: x.timestamp)


# --- 6. Universal JSONL Parser ---
def parse_universal_jsonl(filepath: str, self_ids: Set[str], scrub_pii: bool = True) -> List[RawMessage]:
    out: List[RawMessage] = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            sender = str(row.get("sender", "unknown"))
            text = clean_message_text(str(row.get("text", "")), scrub_pii=scrub_pii)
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


def extract_text_logs_from_zip(zip_path: str, extract_root: str) -> str:
    """
    Streams ONLY text message logs (.json, .jsonl, direct-messages*.js, tweet*.js, *chat*.txt)
    out of large Discord / Instagram / Twitter / WhatsApp export .zip archives, skipping gigabytes
    of photos/videos and blocking path-traversal entries.
    """
    import zipfile

    zpath = Path(zip_path)
    out_dir = Path(extract_root) / zpath.stem
    marker = out_dir / ".soulkiller_unpacked"
    if marker.exists():
        return str(out_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_resolved = out_dir.resolve()

    with zipfile.ZipFile(zpath, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            name_low = Path(member.filename).name.lower()
            is_text_payload = (
                name_low.endswith((".json", ".jsonl"))
                or (name_low.endswith(".txt") and ("whatsapp" in name_low or "_chat" in name_low or "chat" in name_low))
                or (name_low.endswith(".js") and ("direct-messages" in name_low or "tweet" in name_low))
            )
            if not is_text_payload:
                continue
            dest_file = (out_dir / member.filename).resolve()
            if not str(dest_file).startswith(str(out_resolved)):
                continue
            dest_file.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src, open(dest_file, "wb") as dst:
                dst.write(src.read())

    marker.write_text("ok\n", encoding="utf-8")
    return str(out_dir)


def discover_and_load_exports(
    upload_dir: str,
    self_ids: Set[str],
    default_self_name: str = "self",
    scrub_pii: bool = True,
) -> List[RawMessage]:
    all_msgs: List[RawMessage] = []
    if not os.path.exists(upload_dir):
        return all_msgs

    # First pass: transparently unpack text logs from any .zip export archives
    zip_cache_root = os.path.join(upload_dir, ".extracted_zips")
    for root, dirs, files in os.walk(upload_dir):
        if ".extracted_zips" in Path(root).parts:
            continue
        for fname in sorted(files):
            if fname.lower().endswith(".zip"):
                zfull = os.path.join(root, fname)
                try:
                    extract_text_logs_from_zip(zfull, zip_cache_root)
                except Exception as exc:
                    print(f"[soulkiller.ingest] Warning: could not unpack {zfull}: {exc}")

    for root, _, files in os.walk(upload_dir):
        for fname in sorted(files):
            fpath = os.path.join(root, fname)
            lower = fname.lower()
            if lower in ("channel.json", ".soulkiller_unpacked") or lower.endswith(".zip"):
                continue
            try:
                if lower.endswith(".jsonl"):
                    all_msgs.extend(parse_universal_jsonl(fpath, self_ids, scrub_pii=scrub_pii))
                elif lower.endswith(".txt") and ("whatsapp" in lower or "_chat" in lower):
                    all_msgs.extend(parse_whatsapp_txt(fpath, self_ids, scrub_pii=scrub_pii))
                elif lower.startswith("message_") and lower.endswith(".json"):
                    all_msgs.extend(parse_instagram_json(fpath, self_ids, scrub_pii=scrub_pii))
                elif ("direct-messages" in lower or "tweet" in lower) and (lower.endswith(".js") or lower.endswith(".json")):
                    all_msgs.extend(parse_twitter_archive(fpath, self_ids, default_self_name=default_self_name, scrub_pii=scrub_pii))
                elif lower.endswith(".json"):
                    msgs = parse_instagram_json(fpath, self_ids, scrub_pii=scrub_pii)
                    if not msgs:
                        msgs = parse_telegram_json(fpath, self_ids, scrub_pii=scrub_pii)
                    if not msgs:
                        msgs = parse_discord_json(fpath, self_ids, default_self_name=default_self_name, scrub_pii=scrub_pii)
                    all_msgs.extend(msgs)
            except Exception as exc:
                print(f"[soulkiller.ingest] Warning: skipped {fpath}: {exc}")
    return all_msgs
