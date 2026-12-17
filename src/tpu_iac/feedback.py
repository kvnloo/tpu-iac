"""AODL observation feedback receipt builder and atomic JSONL ledger.

Pure stdlib, zero private identifiers, never imports cli. Connects fail-closed
Cloud TPU Spot runs directly back into an AODL `observation` edge & stateStore
for repeatable multi-round policy optimization and theory experimentation.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

SCHEMA = "aodl.tpu_observation.v1"


def build_observation_receipt(
    *,
    run_id: str,
    theory_id: str,
    round_index: int,
    zone: str,
    accelerator: str,
    spot: bool = True,
    wall_sec: float = 0.0,
    uncapped_cost_usd: float = 0.0,
    budget_cap_usd: float = 10.0,
    teardown_verified_zero: bool = False,
    not_found_readings: int = 0,
    gamma_violations: int = 0,
    heldout_lift: float = 0.0,
    metrics: Optional[Dict[str, Any]] = None,
    artifact_uri: str = "",
    timestamp_utc: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a fail-closed `aodl.tpu_observation.v1` receipt for AODL observation edges."""
    if not run_id or not run_id.strip():
        raise ValueError("run_id must be non-empty")
    if not theory_id or not theory_id.strip():
        raise ValueError("theory_id must be non-empty")
    if round_index < 0:
        raise ValueError("round_index must be >= 0")
    if wall_sec < 0 or uncapped_cost_usd < 0 or budget_cap_usd <= 0:
        raise ValueError("wall_sec/uncapped_cost_usd must be >= 0 and budget_cap_usd > 0")

    refusals: List[str] = []
    if not spot:
        refusals.append("non_spot_tpu_refused")
    if not teardown_verified_zero or not_found_readings < 2:
        refusals.append("teardown_not_verified_zero_2x_not_found")
    if uncapped_cost_usd > budget_cap_usd:
        refusals.append("uncapped_cost_exceeds_budget_cap")
    if gamma_violations != 0:
        refusals.append("gamma_t_invariant_violations_nonzero")
    if heldout_lift <= 0.0:
        refusals.append("non_positive_heldout_lift")

    eligible = len(refusals) == 0
    if not teardown_verified_zero or not_found_readings < 2:
        hint = "halt_and_audit_teardown"
    elif eligible:
        hint = "promote_shadow_candidate"
    else:
        hint = "iterate_next_theory_round"

    body: Dict[str, Any] = {
        "schema": SCHEMA,
        "timestamp_utc": timestamp_utc or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "run_id": run_id.strip(),
        "theory_id": theory_id.strip(),
        "round_index": int(round_index),
        "zone": zone.strip(),
        "accelerator": accelerator.strip(),
        "spot": bool(spot),
        "wall_sec": round(float(wall_sec), 3),
        "uncapped_cost_usd": round(float(uncapped_cost_usd), 4),
        "budget_cap_usd": round(float(budget_cap_usd), 4),
        "teardown_verified_zero": bool(teardown_verified_zero),
        "not_found_readings": int(not_found_readings),
        "gamma_violations": int(gamma_violations),
        "heldout_lift": round(float(heldout_lift), 6),
        "metrics": dict(metrics or {}),
        "artifact_uri": artifact_uri.strip(),
        "promotion_eligible": eligible,
        "refusal_reasons": refusals,
        "next_round_hint": hint,
    }
    digest = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    body["receipt_sha256"] = digest
    return body


def append_observation_receipt(ledger_path: Path, receipt: Dict[str, Any]) -> None:
    """Atomically append one receipt line under an exclusive flock."""
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(receipt, sort_keys=True) + "\n"
    with ledger_path.open("a", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            fh.write(line)
            fh.flush()
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
