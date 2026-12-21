"""Offline tests for workload routing, the Factory ROI gate and their preflight/ledger hooks. No cloud calls."""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
LIB = ROOT / "bin" / "tpu_exp_lib.sh"

sys.path.insert(0, str(SRC))
from tpu_iac import cli as iac  # noqa: E402
from tpu_iac import roi  # noqa: E402

TPU_PATTERNS = ["batched_calibration", "dense_matmul", "batched_discrete_enum", "full_model_ste", "homogeneous_eval"]
CPU_PATTERNS = ["irregular_constrained", "lp_kkt_polish", "exact_certification", "branch_heavy_search", "orchestration"]
MLX_PATTERNS = ["mlx_packed_inference", "mlx_goodput_eval", "mlx_parity_check"]
LAUNCH = ["preflight", "--type", "v6e-8", "--zone", "us-south1-a", "--ttl-min", "60", "--ceiling-usd", "100", "--dry-run", "--json"]


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("TPU_IAC_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("TPU_IAC_LEDGER", str(tmp_path / "ledger.jsonl"))
    # Any attempt to reach gcloud from these code paths fails loudly.
    monkeypatch.setenv("TPU_IAC_GCLOUD", "/nonexistent/gcloud")
    for name in ("GCP_PROJECT_ID", "GCS_BUCKET", "TPU_IAC_CREDIT_EXPIRY", "TPU_IAC_PRICING"):
        monkeypatch.delenv(name, raising=False)

    def no_cloud(*args, **kwargs):
        raise AssertionError("routing and ROI must not call gcloud or the network")

    monkeypatch.setattr(iac, "run_gcloud", no_cloud)
    monkeypatch.setattr(iac, "http_fetch", no_cloud)


def run(capsys, *argv):
    code = iac.main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def run_json(capsys, *argv):
    code, out, err = run(capsys, *argv)
    assert out, err
    return code, json.loads(out)


def codes(items):
    return {e["code"] for e in items}


def write_rows(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return str(path)


def reserved(run_id, usd, **extra):
    return dict({"event": "reserved", "run_id": run_id, "name": run_id, "reserved_usd": usd}, **extra)


def settled(run_id, usd, usage="observed", reserved_usd=None, **extra):
    return dict({"event": "settled", "run_id": run_id, "name": run_id, "actual_est_usd": usd, "usage": usage,
                 "reserved_usd": usd if reserved_usd is None else reserved_usd}, **extra)


class TestPlacement:
    def test_pattern_table_is_exact(self):
        by_target = {}
        for name, (target, _) in roi.PATTERNS.items():
            by_target.setdefault(target, []).append(name)
        assert by_target == {"tpu": TPU_PATTERNS, "cpu": CPU_PATTERNS, "apple_silicon_mlx": MLX_PATTERNS}

    @pytest.mark.parametrize("pattern,target", [(p, "tpu") for p in TPU_PATTERNS] + [(p, "cpu") for p in CPU_PATTERNS]
                             + [(p, "apple_silicon_mlx") for p in MLX_PATTERNS])
    def test_every_class(self, capsys, pattern, target):
        code, body = run_json(capsys, "route", "--pattern", pattern, "--json")
        assert code == 0 and body["ok"]
        assert body["placement"] == body["recommended_placement"] == target

    @pytest.mark.parametrize("pattern", TPU_PATTERNS)
    def test_strict_allows_tpu_patterns(self, capsys, pattern):
        assert run(capsys, "route", "--pattern", pattern, "--strict")[0] == 0

    @pytest.mark.parametrize("pattern", CPU_PATTERNS + MLX_PATTERNS)
    @pytest.mark.parametrize("flags", [[], ["--allow-tpu-override"], ["--has-cpu-comparator"]])
    def test_strict_refuses_without_both_flags(self, capsys, pattern, flags):
        code, body = run_json(capsys, "route", "--pattern", pattern, "--strict", "--json", *flags)
        assert code == iac.EXIT_REFUSED and not body["ok"]
        assert codes(body["errors"]) == {"wrong_placement"}
        assert body["placement"] != "tpu"

    @pytest.mark.parametrize("pattern", CPU_PATTERNS + MLX_PATTERNS)
    def test_override_with_comparator(self, capsys, pattern):
        code, body = run_json(capsys, "route", "--pattern", pattern, "--strict", "--allow-tpu-override",
                              "--has-cpu-comparator", "--json")
        assert code == 0 and body["override_applied"]
        assert body["placement"] == "tpu" and body["recommended_placement"] != "tpu"
        assert any("comparator" in w for w in body["warnings"])

    def test_override_alone_is_ignored_with_warning(self, capsys):
        code, body = run_json(capsys, "route", "--pattern", "orchestration", "--allow-tpu-override", "--json")
        assert code == 0 and body["placement"] == "cpu"
        assert any("ignored" in w for w in body["warnings"])

    @pytest.mark.parametrize("share,warns", [("0", False), ("0.35", False), ("0.3501", True), ("1", True)])
    def test_compile_share_threshold(self, capsys, share, warns):
        code, body = run_json(capsys, "route", "--pattern", "dense_matmul", "--compile-share-est", share, "--json")
        assert code == 0
        assert any("compile share" in w for w in body["warnings"]) is warns

    @pytest.mark.parametrize("share", ["-0.1", "1.5", "nan", "inf", "lots"])
    def test_bad_compile_share_refused(self, capsys, share):
        code, _, err = run(capsys, "route", "--pattern", "dense_matmul", "--compile-share-est=" + share)
        assert code == iac.EXIT_REFUSED and "bad_number" in err

    @pytest.mark.parametrize("argv", [["route"], ["route", "--pattern", "quantum_annealing"]])
    def test_unknown_or_missing_pattern_refused(self, capsys, argv):
        code, _, err = run(capsys, *argv)
        assert code == iac.EXIT_REFUSED and "unknown_pattern" in err

    def test_spec_file_inline_and_flag_precedence(self, capsys, tmp_path):
        path = tmp_path / "spec.json"
        path.write_text(json.dumps({"pattern": "lp_kkt_polish", "strict": True, "compile_share_est": 0.5,
                                    "model": "Qwen/Qwen2.5-7B-Instruct"}), encoding="utf-8")
        code, body = run_json(capsys, "route", "--spec", str(path), "--json")
        assert code == iac.EXIT_REFUSED and body["compile_share_est"] == 0.5
        code, body = run_json(capsys, "route", "--spec", str(path), "--pattern", "dense_matmul",
                              "--compile-share-est", "0.1", "--json")
        assert code == 0 and body["placement"] == "tpu" and body["compile_share_est"] == 0.1
        code, body = run_json(capsys, "route", "--spec", '{"pattern": "mlx_parity_check"}', "--json")
        assert code == 0 and body["placement"] == "apple_silicon_mlx"

    def test_spec_cannot_switch_off_strict(self, capsys):
        spec = '{"pattern": "orchestration", "strict": false}'
        assert run(capsys, "route", "--spec", spec, "--strict")[0] == iac.EXIT_REFUSED

    @pytest.mark.parametrize("spec", [
        "{not json", "[1]", '{"pattern": "dense_matmul", "strcit": true}',
        '{"pattern": "orchestration", "allow_tpu_override": "false"}', "/nonexistent/spec.json",
    ])
    def test_bad_spec_refused(self, capsys, spec):
        code, _, err = run(capsys, "route", "--spec", spec)
        assert code == iac.EXIT_REFUSED and "bad_spec" in err

    def test_text_output(self, capsys):
        code, out, _ = run(capsys, "route", "--pattern", "lp_kkt_polish", "--strict")
        assert code == iac.EXIT_REFUSED
        assert "route REFUSED: lp_kkt_polish -> cpu" in out and "refuse[wrong_placement]" in out


class TestFactoryRoi:
    FULL = ["roi", "--tpu-compute-usd", "10", "--compile-overhead-usd", "2", "--failed-alloc-usd", "3",
            "--eval-usd", "4", "--verification-usd", "1", "--json"]

    def test_all_in_cost_and_roi(self, capsys):
        code, body = run_json(capsys, *self.FULL, "--expected-savings-usd", "100", "--validated-improvements", "5")
        assert code == 0
        assert body["all_in_offline_cost_usd"] == 20.0
        assert body["factory_roi"] == 5.0
        assert body["search_productivity_per_usd"] == 0.25
        assert body["savings_source"] == "direct" and body["tpu_compute_source"] == "direct"
        assert not any("counted as $0" in w for w in body["warnings"])

    def test_derived_token_savings(self, capsys):
        code, body = run_json(capsys, *self.FULL, "--decode-work-ratio", "0.6", "--baseline-cost-per-1m-tokens", "0.20",
                              "--lifetime-tokens-millions", "5000")
        assert code == 0
        # 0.20 $/1M * 5000 M * (1 - 0.6)
        assert body["expected_lifetime_inference_savings_usd"] == 400.0
        assert body["factory_roi"] == 20.0 and body["savings_source"] == "derived"

    def test_ratio_above_one_is_negative_savings_and_fails_gate(self, capsys):
        code, body = run_json(capsys, *self.FULL, "--decode-work-ratio", "1.5", "--baseline-cost-per-1m-tokens", "1",
                              "--lifetime-tokens-millions", "100", "--min-factory-roi", "0")
        assert code == iac.EXIT_REFUSED and body["factory_roi"] == -2.5
        assert any("negative" in w for w in body["warnings"])

    @pytest.mark.parametrize("flags", [
        ["--decode-work-ratio", "0.5"],
        ["--expected-savings-usd", "1", "--decode-work-ratio", "0.5"],
        ["--decode-work-ratio", "0", "--baseline-cost-per-1m-tokens", "1", "--lifetime-tokens-millions", "1"],
        ["--decode-work-ratio", "0.5", "--baseline-cost-per-1m-tokens=-1", "--lifetime-tokens-millions", "1"],
        ["--expected-savings-usd", "nan"],
    ])
    def test_bad_savings_inputs_refused(self, capsys, flags):
        code, _, err = run(capsys, *self.FULL, *flags)
        assert code == iac.EXIT_REFUSED and "REFUSED[" in err

    @pytest.mark.parametrize("flag", ["--compile-overhead-usd=-5", "--eval-usd=nan", "--verification-usd=inf",
                                      "--failed-alloc-usd=free", "--min-factory-roi=nan", "--validated-improvements=-1"])
    def test_bad_numbers_refused(self, capsys, flag):
        code, _, err = run(capsys, "roi", "--tpu-compute-usd", "1", flag)
        assert code == iac.EXIT_REFUSED and "bad_number" in err

    @pytest.mark.parametrize("minimum,expected", [("4.99", 0), ("5", 0), ("5.000001", 2)])
    def test_min_factory_roi_boundary(self, capsys, minimum, expected):
        code, body = run_json(capsys, *self.FULL, "--expected-savings-usd", "100", "--min-factory-roi", minimum)
        assert code == expected
        assert codes(body["violations"]) == ({"factory_roi_below_min"} if expected else set())

    @pytest.mark.parametrize("minimum,expected", [("0.25", 0), ("0.26", 2)])
    def test_min_validated_per_usd(self, capsys, minimum, expected):
        code, body = run_json(capsys, *self.FULL, "--validated-improvements", "5", "--min-validated-per-usd", minimum)
        assert code == expected
        assert codes(body["violations"]) == ({"search_productivity_below_min"} if expected else set())

    def test_gates_fail_closed_on_missing_inputs(self, capsys):
        code, body = run_json(capsys, *self.FULL, "--min-factory-roi", "1", "--min-validated-per-usd", "0")
        assert code == iac.EXIT_REFUSED
        assert codes(body["violations"]) == {"factory_roi_unavailable", "search_productivity_unavailable"}

    def test_zero_cost_cannot_pass_a_gate(self, capsys):
        code, body = run_json(capsys, "roi", "--tpu-compute-usd", "0", "--expected-savings-usd", "9",
                              "--min-factory-roi", "1", "--json")
        assert code == iac.EXIT_REFUSED and body["factory_roi"] is None

    def test_trials_per_min_is_secondary_and_never_gates(self, capsys):
        args = self.FULL + ["--validated-improvements", "0", "--min-validated-per-usd", "0.1", "--trials-per-min", "1000000"]
        code, body = run_json(capsys, *args)
        assert code == iac.EXIT_REFUSED
        assert body["secondary_non_gating"] == {"trials_per_min": 1000000.0, "gating": False}
        _, out, _ = run(capsys, "roi", "--tpu-compute-usd", "1", "--trials-per-min", "7")
        assert "secondary, non-gating: trials_per_min=7.0" in out

    def test_omitted_components_are_flagged(self, capsys):
        _, body = run_json(capsys, "roi", "--tpu-compute-usd", "1", "--json")
        assert any("counted as $0" in w and "eval_usd" in w for w in body["warnings"])

    def test_compute_from_pricing(self, capsys):
        quote = iac.price_quote(iac.load_pricing(), "v6e-8", "us-south1-a", 90)
        code, body = run_json(capsys, "roi", "--accelerator", "v6e-8", "--zone", "us-south1-a", "--ttl-min", "90",
                              "--eval-usd", "1", "--json")
        assert code == 0 and body["tpu_compute_source"] == "pricing"
        assert body["tpu_compute_usd"] == quote["compute_usd"]
        assert body["all_in_offline_cost_usd"] == pytest.approx(quote["compute_usd"] + 1)

    def test_pricing_path_refuses_forbidden_region(self, capsys):
        argv = ["roi", "--accelerator", "v6e-8", "--zone", "us-east5-a", "--ttl-min", "10", "--allow-expensive-zone"]
        code, _, err = run(capsys, *argv)
        assert code == iac.EXIT_REFUSED and "forbidden_region" in err

    def test_pricing_path_keeps_trap_region_guard(self, capsys):
        argv = ["roi", "--accelerator", "v5litepod-8", "--zone", "us-south1-a", "--ttl-min", "10"]
        code, _, err = run(capsys, *argv)
        assert code == iac.EXIT_REFUSED and "trap_region" in err
        assert run(capsys, *argv, "--allow-expensive-zone")[0] == 0

    @pytest.mark.parametrize("argv", [
        ["roi", "--expected-savings-usd", "10"],
        ["roi", "--accelerator", "v6e-8", "--zone", "us-south1-a"],
        ["roi", "--tpu-compute-usd", "1", "--accelerator", "v6e-8", "--zone", "us-south1-a", "--ttl-min", "1"],
        ["roi", "--tpu-compute-usd", "1", "--ledger", "x.jsonl"],
    ])
    def test_exactly_one_compute_source(self, capsys, argv):
        code, _, err = run(capsys, *argv)
        assert code == iac.EXIT_REFUSED and "compute_source" in err


class TestRoiFromLedger:
    def test_conservative_compute_failed_creates_and_improvements(self, capsys, tmp_path):
        path = write_rows(tmp_path / "campaign.jsonl", [
            reserved("a", 8.0), settled("a", 3.0, reserved_usd=8.0, validated_improvements=2),
            reserved("b", 5.0), settled("b", 0.0, usage="unobserved", reserved_usd=5.0),
            reserved("c", 4.0),
            reserved("d", 6.0), settled("d", 0.0, usage="confirmed_zero", reserved_usd=6.0, failed_create_usd=0.5),
            {"event": "note", "failed_create_usd": 0.5, "validated_improvements": 1},
        ])
        code, body = run_json(capsys, "roi", "--ledger", path, "--expected-savings-usd", "26", "--json")
        assert code == 0 and body["tpu_compute_source"] == "ledger"
        assert body["tpu_compute_usd"] == 12.0  # 3 observed + 5 unobserved bound + 4 open + 0 confirmed zero
        assert body["failed_alloc_usd"] == 1.0
        assert body["all_in_offline_cost_usd"] == 13.0 and body["factory_roi"] == 2.0
        assert body["validated_improvements"] == 3.0
        assert any("open reservations" in w for w in body["warnings"])
        assert any("unobserved runs" in w for w in body["warnings"])

    def test_explicit_flags_override_ledger(self, capsys, tmp_path):
        path = write_rows(tmp_path / "l.jsonl", [settled("a", 2.0, failed_create_usd=1.0, validated_improvements=9)])
        _, body = run_json(capsys, "roi", "--ledger", path, "--failed-alloc-usd", "3", "--validated-improvements", "1", "--json")
        assert body["failed_alloc_usd"] == 3.0 and body["validated_improvements"] == 1.0
        assert any("overrides" in w for w in body["warnings"])

    @pytest.mark.parametrize("text", [
        None, "", '{"event": "note"}\n', '{"event": "settled", "run_id": "a", "actual_est_usd": 1}\ntruncated{\n',
        '[1]\n', '{"event": "settled", "run_id": "a"}\n', '{"event": "settled", "run_id": "a", "actual_est_usd": -1}\n',
    ])
    def test_unusable_ledger_fails_closed(self, capsys, tmp_path, text):
        path = tmp_path / "bad.jsonl"
        if text is not None:
            path.write_text(text, encoding="utf-8")
        code, _, err = run(capsys, "roi", "--ledger", str(path), "--expected-savings-usd", "10")
        assert code == iac.EXIT_REFUSED and "REFUSED[" in err

    def test_reads_rows_written_by_the_engine(self, capsys):
        quote = iac.price_quote(iac.load_pricing(), "v6e-8", "us-south1-a", 60)
        iac.ledger_reserve(quote, {"run_id": "r1", "node": "exp1", "qr": "exp1-qr"})
        _, body = run_json(capsys, "roi", "--ledger", str(iac.ledger_path()), "--json")
        assert body["tpu_compute_usd"] == quote["reserved_usd"]


class TestPreflightIntegration:
    def test_unchanged_without_new_flags(self, capsys):
        code, body = run_json(capsys, *LAUNCH)
        assert code == 0
        assert set(body) == {"ok", "errors", "warnings", "cost"}

    @pytest.mark.parametrize("pattern", TPU_PATTERNS)
    def test_tpu_pattern_passes(self, capsys, pattern):
        code, body = run_json(capsys, *LAUNCH, "--workload-pattern", pattern)
        assert code == 0 and body["workload_route"]["placement"] == "tpu"

    @pytest.mark.parametrize("pattern", ["exact_certification", "mlx_goodput_eval"])
    def test_off_tpu_pattern_refused_then_overridden(self, capsys, pattern):
        for flags in ([], ["--has-cpu-comparator"], ["--allow-tpu-override"]):
            code, body = run_json(capsys, *LAUNCH, "--workload-pattern", pattern, *flags)
            assert code == iac.EXIT_REFUSED and "wrong_placement" in codes(body["errors"]), flags
        code, body = run_json(capsys, *LAUNCH, "--workload-pattern", pattern, "--has-cpu-comparator", "--allow-tpu-override")
        assert code == 0 and body["workload_route"]["override_applied"]

    def test_unknown_pattern_refused(self, capsys):
        code, body = run_json(capsys, *LAUNCH, "--workload-pattern", "mystery")
        assert code == iac.EXIT_REFUSED and "unknown_pattern" in codes(body["errors"])

    def test_roi_gate(self, capsys):
        cost = run_json(capsys, *LAUNCH)[1]["cost"]["cost_usd"]
        code, body = run_json(capsys, *LAUNCH, "--expected-savings-usd", str(cost * 10), "--min-factory-roi", "5")
        assert code == 0 and body["factory_roi"] == pytest.approx(10, rel=1e-4)
        assert any("all-in" in w for w in body["warnings"])
        code, body = run_json(capsys, *LAUNCH, "--expected-savings-usd", str(cost), "--min-factory-roi", "5")
        assert code == iac.EXIT_REFUSED and codes(body["errors"]) == {"factory_roi_below_min"}

    @pytest.mark.parametrize("flags,code_name", [
        (["--min-factory-roi", "2"], "factory_roi_unavailable"),
        (["--min-factory-roi", "nan", "--expected-savings-usd", "1"], "bad_number"),
        (["--expected-savings-usd", "plenty"], "bad_number"),
    ])
    def test_roi_gate_fails_closed(self, capsys, flags, code_name):
        code, body = run_json(capsys, *LAUNCH, *flags)
        assert code == iac.EXIT_REFUSED and code_name in codes(body["errors"])

    def test_gate_never_relaxes_existing_guardrails(self, capsys):
        argv = [a if a != "60" else "241" for a in LAUNCH]
        code, body = run_json(capsys, *argv, "--workload-pattern", "dense_matmul", "--expected-savings-usd", "1000000",
                              "--min-factory-roi", "1")
        assert code == iac.EXIT_REFUSED and "ttl_label_range" in codes(body["errors"])

    def test_refused_gate_skips_smoke_command(self, capsys, tmp_path):
        marker = tmp_path / "ran"
        smoke = "%s -c 'open(%r, \"w\")'" % (sys.executable, str(marker))
        code, _ = run_json(capsys, *LAUNCH, "--workload-pattern", "orchestration", "--smoke-cmd", smoke)
        assert code == iac.EXIT_REFUSED and not marker.exists()

    def test_raw_gcloud_command_is_gated_too(self, capsys):
        command = ("gcloud compute tpus queued-resources create q --zone=us-south1-a --accelerator-type=v6e-8 "
                   "--spot --internal-ips --labels=ttl-min=60")
        code, body = run_json(capsys, "preflight", "--gcloud-cmd", command, "--workload-pattern", "orchestration", "--json")
        assert code == iac.EXIT_REFUSED and codes(body["errors"]) == {"wrong_placement"}


class TestLedgerIntegration:
    BASE_KEYS = {"path", "records", "reserved_usd", "actual_est_usd", "open_reservations", "unobserved_usage"}

    def test_no_new_keys_without_new_fields(self, capsys):
        write_rows(iac.ledger_path(), [reserved("a", 2.0), settled("a", 1.0)])
        code, body = run_json(capsys, "ledger", "--json")
        assert code == 0 and set(body) == self.BASE_KEYS

    def test_surfaces_failed_creates_and_productivity(self, capsys):
        write_rows(iac.ledger_path(), [
            reserved("a", 9.0), settled("a", 3.0, reserved_usd=9.0, validated_improvements=2),
            {"event": "note", "failed_create_usd": 1.0, "validated_improvements": 6},
        ])
        _, body = run_json(capsys, "ledger", "--json")
        assert body["failed_create_usd"] == 1.0
        assert body["validated_improvements_per_usd"] == 2.0
        assert body["actual_est_usd"] == 3.0 and body["reserved_usd"] == 9.0
        _, out, _ = run(capsys, "ledger")
        assert "failed_create_usd=1.0" in out and "validated_improvements_per_usd=2.0" in out

    def test_surfaces_latest_stated_ratio(self, capsys):
        write_rows(iac.ledger_path(), [{"event": "note", "validated_improvements_per_usd": 0.5},
                                       {"event": "note", "validated_improvements_per_usd": 0.75}])
        assert run_json(capsys, "ledger", "--json")[1]["validated_improvements_per_usd"] == 0.75

    def test_unreadable_new_fields_are_counted_not_fatal(self, capsys):
        write_rows(iac.ledger_path(), [settled("a", 1.0, failed_create_usd="oops")])
        code, body = run_json(capsys, "ledger", "--json")
        assert code == 0 and body["invalid_ledger_fields"] == 1 and "failed_create_usd" not in body


class TestShellAndHygiene:
    def sh(self, body):
        env = dict(os.environ, TPU_IAC_PY=sys.executable)
        return subprocess.run(["bash", "-c", "source %s; %s" % (LIB, body)], capture_output=True, text=True, env=env, timeout=60)

    def test_route_wrapper(self):
        out = self.sh("tpu_iac_route --pattern dense_matmul --json")
        assert out.returncode == 0, out.stderr
        assert json.loads(out.stdout)["placement"] == "tpu"
        assert self.sh("tpu_iac_route --pattern orchestration --strict").returncode == iac.EXIT_REFUSED

    def test_roi_wrapper(self):
        out = self.sh("tpu_iac_roi --tpu-compute-usd 2 --expected-savings-usd 8 --json")
        assert out.returncode == 0, out.stderr
        assert json.loads(out.stdout)["factory_roi"] == 4.0
        assert self.sh("tpu_iac_roi --tpu-compute-usd 2 --min-factory-roi 1").returncode == iac.EXIT_REFUSED

    def test_help_lists_new_commands(self, capsys):
        with pytest.raises(SystemExit):
            iac.main(["--help"])
        out = capsys.readouterr().out
        assert "route" in out and "roi" in out
        for command in ("route", "roi", "preflight"):
            with pytest.raises(SystemExit) as exc:
                iac.main([command, "--help"])
            assert exc.value.code == 0

    def test_readme_documents_every_pattern(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        for pattern in roi.PATTERNS:
            assert "`%s`" % pattern in text

    def test_module_is_python39_stdlib_and_independent_of_cli(self):
        tree = ast.parse((SRC / "tpu_iac" / "roi.py").read_text(encoding="utf-8"), feature_version=(3, 9))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.add(node.module)
        assert imported <= {"__future__", "json", "decimal", "pathlib", "typing"}

    def test_new_files_name_only_the_public_model(self):
        for rel in ("src/tpu_iac/roi.py", "tests/test_roi_and_routing.py", "README.md"):
            text = (ROOT / rel).read_text(encoding="utf-8")
            for name in re.findall(r"Qwen/[A-Za-z0-9][A-Za-z0-9._-]*", text):
                assert name.rstrip(".") == "Qwen/Qwen2.5-7B-Instruct", (rel, name)

    def test_hygiene_suite_passes(self):
        out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_hygiene.py"],
                             cwd=str(ROOT), capture_output=True, text=True, timeout=120)
        assert out.returncode == 0, out.stdout + out.stderr
