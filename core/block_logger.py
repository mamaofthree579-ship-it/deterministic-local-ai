import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

BLOCK_DIR = Path("blocks")
BLOCK_DIR.mkdir(exist_ok=True)
CHAIN_FILE = BLOCK_DIR / "state_chain.jsonl"

def append_verified_block(module: str, payload: dict, source_ref: str = "LOCAL_DETERMINISTIC") -> dict:
    prev_hash = "0" * 64
    if CHAIN_FILE.exists():
        lines = CHAIN_FILE.read_text(encoding="utf-8").strip().splitlines()
        if lines:
            prev_hash = json.loads(lines[-1])["block_hash"]

    record = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "module": module,
        "source_ref": source_ref,
        "payload": payload,
        "prev_hash": prev_hash,
    }
    raw_bytes = json.dumps(record, sort_keys=True).encode("utf-8")
    record["block_hash"] = hashlib.sha256(raw_bytes).hexdigest()

    with CHAIN_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return record
