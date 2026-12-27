"""
Google Drive Dataset Sync (`soulkiller.ingest.drive_sync`):
Pulls personal DM export archives (.zip, .json, .js, .jsonl, .txt) from a Google Drive
folder or file ID/URL into `./soulkiller_raw_exports` using strictly read-only operations
(or resolves mounted `/content/drive/MyDrive/...` paths when running inside Google Colab).
"""

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import List


ALLOWED_ARCHIVE_EXTENSIONS = (".zip", ".json", ".jsonl", ".js", ".txt")


def extract_drive_id(url_or_id: str) -> str:
    """Extracts a Google Drive file/folder ID from a Drive URL or returns a raw ID unchanged."""
    s = url_or_id.strip()
    m = re.search(r"/(?:folders|d)/([A-Za-z0-9_-]{15,})", s)
    if m:
        return m.group(1)
    m_q = re.search(r"[?&]id=([A-Za-z0-9_-]{15,})", s)
    if m_q:
        return m_q.group(1)
    return s


def _resolve_gdrive_bin() -> str:
    on_path = shutil.which("gdrive")
    if on_path:
        return on_path
    fallback = "/opt/antigravity/plugins/gdrive/skills/gdrive/scripts/gdrive"
    if os.path.exists(fallback):
        return fallback
    raise RuntimeError(
        "Could not find `gdrive` CLI on PATH. Inside Google Colab, mount Drive at `/content/drive` "
        "and point `data.upload_dir` directly to `/content/drive/MyDrive/<YourFolder>`."
    )


def sync_drive_exports(
    drive_url_or_id: str,
    dest_dir: str = "./soulkiller_raw_exports",
) -> List[Path]:
    """
    Downloads supported personal message export files (.zip, .json, .jsonl, .js, .txt)
    from a Google Drive folder or single file ID using strictly `gdrive readonly` commands.
    """
    # If the user passed a local/Colab-mounted Drive filesystem path, copy or link directly
    maybe_path = Path(drive_url_or_id)
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    downloaded: List[Path] = []

    if maybe_path.exists():
        if maybe_path.is_file():
            target = dest / maybe_path.name
            if maybe_path.resolve() != target.resolve():
                shutil.copy2(maybe_path, target)
            downloaded.append(target)
        else:
            for root, _, files in os.walk(maybe_path):
                for fname in sorted(files):
                    if fname.lower().endswith(ALLOWED_ARCHIVE_EXTENSIONS):
                        src_f = Path(root) / fname
                        rel = src_f.relative_to(maybe_path)
                        target = dest / rel
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(src_f, target)
                        downloaded.append(target)
        return downloaded

    gdrive_bin = _resolve_gdrive_bin()
    target_id = extract_drive_id(drive_url_or_id)

    info_proc = subprocess.run(
        [gdrive_bin, "readonly", "info", target_id],
        capture_output=True,
        text=True,
        check=True,
    )
    info_out = info_proc.stdout

    is_folder = "application/vnd.google-apps.folder" in info_out or "folder" in info_out.lower()
    if not is_folder:
        # Single file download: extract name if printed, else fallback to `<id>.zip`
        name_match = re.search(r"(?:Name|name)\s*:\s*(.+)", info_out)
        fname = name_match.group(1).strip() if name_match else f"{target_id}.zip"
        out_file = dest / Path(fname).name
        subprocess.run(
            [gdrive_bin, "readonly", "download", target_id, "--out", str(out_file)],
            check=True,
        )
        downloaded.append(out_file)
        return downloaded

    # List folder items (readonly)
    ls_proc = subprocess.run(
        [gdrive_bin, "readonly", "ls", target_id, "--max", "200"],
        capture_output=True,
        text=True,
        check=True,
    )
    # Parse table/JSON lines for file IDs + filenames ending with allowed archive extensions
    for line in ls_proc.stdout.splitlines():
        line_s = line.strip()
        if not line_s:
            continue
        # Try JSON row first if CLI outputs JSON
        if line_s.startswith("{"):
            try:
                obj = json.loads(line_s)
                fid, fname = obj.get("id"), obj.get("name", "")
                if fid and fname.lower().endswith(ALLOWED_ARCHIVE_EXTENSIONS):
                    out_f = dest / Path(fname).name
                    subprocess.run([gdrive_bin, "readonly", "download", fid, "--out", str(out_f)], check=True)
                    downloaded.append(out_f)
                continue
            except json.JSONDecodeError:
                pass

        # Whitespace/columnar table fallback: match a Drive ID token + filename ending with valid ext
        tokens = line_s.split()
        if len(tokens) >= 2 and any(line_s.lower().endswith(ext) for ext in ALLOWED_ARCHIVE_EXTENSIONS):
            fid = tokens[0]
            # Find filename at end of line
            fname_match = re.search(r"([^\s/\\]+(?:\.zip|\.jsonl|\.json|\.js|\.txt))$", line_s, re.IGNORECASE)
            fname = fname_match.group(1) if fname_match else f"{fid}.zip"
            if re.match(r"^[A-Za-z0-9_-]{15,}$", fid):
                out_f = dest / Path(fname).name
                subprocess.run([gdrive_bin, "readonly", "download", fid, "--out", str(out_f)], check=True)
                downloaded.append(out_f)

    return downloaded
