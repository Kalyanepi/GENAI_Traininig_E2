# monitoring.py
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Any, Optional

LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)
JSONL_PATH = LOG_DIR / "travel_planner.jsonl"


@dataclass
class Metrics:
    total_requests: int = 0
    failed_api_calls: int = 0

def new_session_id() -> str:
    return str(uuid.uuid4())

def log_event(event_type: str, session_id: str, payload: Dict[str, Any]) -> None:
    record = {
        "ts": time.time(),
        "event_type": event_type,
        "session_id": session_id,
        "payload": payload,
    }
    with JSONL_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

def safe_call(event_name: str, session_id: str, fn, metrics: Metrics, **kwargs):
    try:
        return fn(**kwargs)
    except Exception as e:
        metrics.failed_api_calls += 1
        log_event("failed_api_call", session_id, {"event": event_name, "error": repr(e)})
        raise