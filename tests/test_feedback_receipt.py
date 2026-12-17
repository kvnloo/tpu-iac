"""Offline tests for AODL observation feedback receipts (fail-closed)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from tpu_iac import cli, feedback

ROOT = Path(__file__).resolve().parent.parent


def test_receipt_eligible_when_all_gates_pass():
    r = feedback.build_observation_receipt(
        run_id="tpu-run-001",
        theory_id="T1-pareto",
        round_index=1,
        zone="us-east1-d",
        accelerator="v6e-8",
        spot=True,
        wall_sec=142.5,
        uncapped_cost_usd=0.28,
        budget_cap_usd=5.0,
        teardown_verified_zero=True,
        not_found_readings=2,
        gamma_violations=0,
        heldout_lift=0.226,
        metrics={"ips_ok": 0.808},
        artifact_uri="gs://my-bucket/runs/t1",
        timestamp_utc="2026-12-17T00:00:00Z",
    )
    assert r["schema"] == "aodl.tpu_observation.v1"
    assert r["promotion_eligible"] is True
    assert r["refusal_reasons"] == []
    assert r["next_round_hint"] == "promote_shadow_candidate"
    assert len(r["receipt_sha256"]) == 64


@pytest.mark.parametrize(
    "overrides,expected_reason,expected_hint",
    [
        ({"teardown_verified_zero": False, "not_found_readings": 2}, "teardown_not_verified_zero_2x_not_found", "halt_and_audit_teardown"),
        ({"teardown_verified_zero": True, "not_found_readings": 1}, "teardown_not_verified_zero_2x_not_found", "halt_and_audit_teardown"),
        ({"uncapped_cost_usd": 12.0, "budget_cap_usd": 10.0}, "uncapped_cost_exceeds_budget_cap", "iterate_next_theory_round"),
        ({"gamma_violations": 1}, "gamma_t_invariant_violations_nonzero", "iterate_next_theory_round"),
        ({"heldout_lift": -0.02}, "non_positive_heldout_lift", "iterate_next_theory_round"),
        ({"spot": False}, "non_spot_tpu_refused", "iterate_next_theory_round"),
    ],
)
def test_receipt_fails_closed(overrides, expected_reason, expected_hint):
    kw = dict(
        run_id="tpu-run-fail",
        theory_id="T2-check",
        round_index=0,
        zone="us-central1-b",
        accelerator="v6e-8",
        spot=True,
        wall_sec=60.0,
        uncapped_cost_usd=0.5,
        budget_cap_usd=5.0,
        teardown_verified_zero=True,
        not_found_readings=2,
        gamma_violations=0,
        heldout_lift=0.1,
    )
    kw.update(overrides)
    r = feedback.build_observation_receipt(**kw)
    assert r["promotion_eligible"] is False
    assert expected_reason in r["refusal_reasons"]
    assert r["next_round_hint"] == expected_hint


def test_cli_feedback_receipt_strict_and_ledger(tmp_path, capsys):
    ledger = tmp_path / "obs.jsonl"
    metrics = tmp_path / "m.json"
    metrics.write_text(json.dumps({"lcb90_ok": 0.715}), encoding="utf-8")
    rc = cli.main([
        "feedback-receipt",
        "--run-id", "run-a",
        "--theory-id", "T1",
        "--round", "2",
        "--zone", "us-east1-d",
        "--accelerator", "v6e-8",
        "--wall-sec", "90",
        "--cost-usd", "0.20",
        "--budget-cap-usd", "4.0",
        "--teardown-verified-zero",
        "--not-found-readings", "2",
        "--gamma-violations", "0",
        "--heldout-lift", "0.15",
        "--metrics-json", str(metrics),
        "--ledger-out", str(ledger),
        "--strict",
        "--json",
    ])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["promotion_eligible"] is True
    assert out["metrics"]["lcb90_ok"] == 0.715
    lines = ledger.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1

    # Strict mode returns 2 when teardown is unverified
    rc2 = cli.main([
        "feedback-receipt",
        "--run-id", "run-b",
        "--theory-id", "T1",
        "--round", "3",
        "--zone", "us-east1-d",
        "--accelerator", "v6e-8",
        "--heldout-lift", "0.20",
        "--strict",
    ])
    assert rc2 == 2


def test_aodl_kernel_blueprint_bash_syntax():
    bp = ROOT / "blueprints" / "aodl-policy-kernel" / "run_tpu_kernel.sh"
    assert bp.is_file()
    res = subprocess.run(["bash", "-n", str(bp)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
