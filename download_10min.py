from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

URL = "https://cwaopendata.s3.ap-northeast-1.amazonaws.com/Observation/O-A0003-001.json"
ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "data" / "10min" / "10mrain.json"
ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
UTC = timezone.utc
CUTOFF = datetime.now(UTC) - timedelta(days=7)


def parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(UTC)


def within_window(item: dict) -> bool:
    try:
        return parse_time(item["sent"]) >= CUTOFF
    except (KeyError, TypeError, ValueError):
        return False


# Keep valid existing snapshots if the live download is temporarily unavailable.
snapshots: dict[str, dict] = {}
if ARCHIVE.exists():
    try:
        existing = json.loads(ARCHIVE.read_text(encoding="utf-8"))
        for item in existing.get("snapshots", []):
            if within_window(item):
                snapshots[item["sent"]] = item
    except (OSError, json.JSONDecodeError, AttributeError):
        print("既有 10mrain.json 無法讀取，將重新建立歸檔")

response = requests.get(URL, timeout=60)
response.raise_for_status()
latest = response.json()
root = latest.get("cwaopendata", {})
if not root.get("sent") or not isinstance(root.get("dataset", {}).get("Station"), list):
    raise ValueError("A003 回應缺少 sent 或 Station 欄位，停止更新歸檔")

sent = root["sent"]
if within_window({"sent": sent}):
    snapshots[sent] = latest

ordered = [snapshots[key] for key in sorted(snapshots, key=parse_time)]
archive = {
    "source": URL,
    "updated_at": datetime.now(UTC).isoformat(),
    "retention_days": 7,
    "snapshots": ordered,
}
ARCHIVE.write_text(json.dumps(archive, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
print(f"已更新 {ARCHIVE}，保留 {len(ordered)} 筆時間快照")
