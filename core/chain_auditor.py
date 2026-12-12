import hashlib
import json
from core.block_logger import CHAIN_FILE

def audit_block_chain() -> dict:
    if not CHAIN_FILE.exists():
        return {"valid": True, "blocks_checked": 0, "message": "Chain empty."}

    lines = CHAIN_FILE.read_text(encoding="utf-8").strip().splitlines()
    expected_prev_hash = "0" * 64

    for idx, line in enumerate(lines):
        record = json.loads(line)
        recorded_hash = record.pop("block_hash")

        if record["prev_hash"] != expected_prev_hash:
            return {"valid": False, "corrupted_index": idx, "reason": "Broken prev_hash link"}

        recomputed_hash = hashlib.sha256(
            json.dumps(record, sort_keys=True).encode("utf-8")
        ).hexdigest()

        if recomputed_hash != recorded_hash:
            return {"valid": False, "corrupted_index": idx, "reason": "SHA-256 payload mismatch"}

        expected_prev_hash = recorded_hash

    return {"valid": True, "blocks_checked": len(lines), "head_hash": expected_prev_hash}
