from __future__ import annotations

import csv
import io
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

URL = "https://cwaopendata.s3.ap-northeast-1.amazonaws.com/Observation/O-A0003-001.json"
ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "data" / "10min" / "10mrain.csv"
ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
UTC = timezone.utc
CUTOFF = datetime.now(UTC) - timedelta(days=3)
FIELDS = ["timestamp", "station_id", "station_name", "temperature_c"]


def parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(UTC)


def read_existing() -> dict[tuple[str, str], dict[str, str]]:
    rows: dict[tuple[str, str], dict[str, str]] = {}
    if not ARCHIVE.exists():
        return rows
    try:
        with ARCHIVE.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                try:
                    when = parse_time(row["timestamp"])
                    if when >= CUTOFF:
                        key = (when.isoformat(), row["station_id"])
                        rows[key] = {
                            "timestamp": when.isoformat(),
                            "station_id": row["station_id"],
                            "station_name": row["station_name"],
                            "temperature_c": row["temperature_c"],
                        }
                except (KeyError, TypeError, ValueError):
                    continue
    except (OSError, csv.Error):
        print("既有 CSV 無法讀取，將重新建立歸檔")
    return rows


response = requests.get(URL, timeout=60)
response.raise_for_status()
payload = response.json()
root = payload.get("cwaopendata", {})
stations = root.get("dataset", {}).get("Station")
if not isinstance(stations, list):
    raise ValueError("A003 回應缺少 Station 清單，停止更新 CSV")

rows = read_existing()
added = 0
for station in stations:
    try:
        timestamp = parse_time(station["ObsTime"]["DateTime"]).isoformat()
        temperature = station["WeatherElement"]["AirTemperature"]
        temperature_value = float(temperature)
        station_id = str(station["StationId"])
        key = (timestamp, station_id)
        rows[key] = {
            "timestamp": timestamp,
            "station_id": station_id,
            "station_name": str(station.get("StationName", "")),
            "temperature_c": str(temperature_value),
        }
        added += 1
    except (KeyError, TypeError, ValueError):
        continue

ordered = sorted(rows.values(), key=lambda row: (row["timestamp"], row["station_id"]))
with ARCHIVE.open("w", encoding="utf-8-sig", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(ordered)

print(f"已更新 {ARCHIVE}：目前保留 {len(ordered)} 筆測站溫度資料（最近 3 天），本次讀取 {added} 站")
