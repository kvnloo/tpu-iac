from __future__ import annotations

import datetime as dt
import importlib.util
import json
import os
import re
import shutil
import stat
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
TOOL = SRC / "tpu_iac" / "cli.py"
PRICING_FILE = SRC / "tpu_iac" / "pricing.json"
LIB = ROOT / "bin" / "tpu_exp_lib.sh"

sys.path.insert(0, str(SRC))
from tpu_iac import cli as iac  # noqa: E402

FORBIDDEN_REGIONS = ("asia-northeast1", "europe-west4", "us-east5")
TPU_TYPES = ("v6e-8", "v5litepod-8", "v5p-8")
NOW = dt.datetime(2026, 12, 15, 8, 0, tzinfo=dt.timezone.utc)
EXPIRY = iac.parse_time("2026-12-20T23:59:00Z")


@pytest.fixture(autouse=True)
def isolated_state(tmp_path, monkeypatch):
    monkeypatch.setenv("TPU_IAC_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("TPU_IAC_LEDGER", str(tmp_path / "ledger.jsonl"))
    monkeypatch.delenv("GCP_PROJECT_ID", raising=False)
    monkeypatch.delenv("GCS_BUCKET", raising=False)
    monkeypatch.delenv("TPU_IAC_CREDIT_EXPIRY", raising=False)
    monkeypatch.delenv("TPU_IAC_PRICING", raising=False)


@pytest.fixture
def pricing():
    return iac.load_pricing()


class FakeGcloud:
    def __init__(self, responses=None):
        self.calls = []
        self.responses = responses or []
        self.default = iac.Proc(0, "", "")

    def __call__(self, args, timeout=300):
        self.calls.append(list(args))
        for matcher, proc in self.responses:
            if matcher(args):
                if isinstance(proc, list):
                    return proc.pop(0) if len(proc) > 1 else proc[0]
                return proc
        return self.default


def has(*words):
    return lambda args: all(w in args or any(a.startswith(w) for a in args) for w in words)


def run_cli(*args, env=None):
    full_env = dict(os.environ)
    full_env.update(env or {})
    full_env["PYTHONPATH"] = str(SRC) + (os.pathsep + full_env["PYTHONPATH"] if full_env.get("PYTHONPATH") else "")
    full_env.pop("TPU_IAC_CREDIT_EXPIRY", None) if "TPU_IAC_CREDIT_EXPIRY" not in (env or {}) else None
    return subprocess.run([sys.executable, "-m", "tpu_iac"] + list(args), capture_output=True, text=True, env=full_env, timeout=60)


def make_spec(**kw):
    base = dict(tpu_type="v6e-8", zone="us-south1-a", ttl_min=60, name="exp1", project="proj", bucket="bkt", ceiling_usd=Decimal("10"))
    base.update(kw)
    s = iac.Spec(**base)
    s.labels = {"ttl-min": str(s.ttl_min)}
    return s


def codes(report):
    return {e["code"] for e in report["errors"]}


class TestPricingSSOT:
    def test_schema(self, pricing):
        assert pricing["service_id"] == "6F81-5844-456A"
        assert pricing["credit_expiry"] is None
        assert set(pricing["families"]) == {"v6e", "v5litepod", "v5p"}

    def test_every_rate_has_sku(self, pricing):
        for family, regions in pricing["rates"].items():
            for region, rec in regions.items():
                assert rec["spot_sku"] and rec["ondemand_sku"], (family, region)
                assert rec["spot"] < rec["ondemand"]

    def test_no_hardcoded_secrets(self):
        for path in (PRICING_FILE, TOOL, LIB):
            text = path.read_text(encoding="utf-8")
            assert not re.search(r"[A-Za-z0-9._-]+@[A-Za-z0-9-]+\.(com|org|net|io)", text)
            assert "AIza" not in text

    def test_json_parses_with_decimal(self, pricing):
        assert isinstance(pricing["rates"]["v6e"]["us-south1"]["spot"], Decimal)


class TestPrice:
    def test_exact_formula_v6e(self, pricing):
        q = iac.price_quote(pricing, "v6e-8", "us-south1-a", 60)
        rate = Decimal(pricing["rates"]["v6e"]["us-south1"]["spot"])
        assert q["_exact"] == rate * 8 * 60 / 60
        assert q["chips"] == 8

    def test_v5p_chips_are_half(self, pricing):
        q = iac.price_quote(pricing, "v5p-8", "us-central1-a", 30)
        assert q["chips"] == 4

    def test_transfer_cost_added(self, pricing):
        base = iac.price_quote(pricing, "v6e-8", "us-east1-d", 60)
        withx = iac.price_quote(pricing, "v6e-8", "us-east1-d", 60, transfer_gib=100)
        assert withx["_exact"] - base["_exact"] == Decimal("100") * Decimal("0.02")

    def test_origin_region_has_free_transfer(self, pricing):
        q = iac.price_quote(pricing, "v6e-8", "us-central1-a", 60, transfer_gib=500)
        assert q["transfer_usd"] == 0.0

    def test_cost_is_uncapped_by_ceiling(self, pricing):
        q = iac.price_quote(pricing, "v6e-8", "us-south1-a", 240, ceiling_usd="0.01")
        assert q["over_ceiling"] is True
        assert q["cost_usd"] > 0.01
        assert q["reserved_usd"] == q["cost_usd"]

    def test_under_ceiling(self, pricing):
        q = iac.price_quote(pricing, "v6e-8", "us-south1-a", 10, ceiling_usd="100")
        assert q["over_ceiling"] is False

    def test_unknown_region_fails_closed(self, pricing):
        with pytest.raises(iac.Refusal) as exc:
            iac.price_quote(pricing, "v6e-8", "mars-north1-a", 10)
        assert exc.value.code == iac.EXIT_REFUSED

    def test_unknown_family_fails_closed(self, pricing):
        with pytest.raises(iac.Refusal) as exc:
            iac.price_quote(pricing, "v9z-8", "us-south1-a", 10)
        assert exc.value.reason == "unknown_family"

    def test_malformed_type(self, pricing):
        with pytest.raises(iac.Refusal):
            iac.price_quote(pricing, "banana", "us-south1-a", 10)

    @pytest.mark.parametrize("tpu_type", TPU_TYPES)
    @pytest.mark.parametrize("region", FORBIDDEN_REGIONS)
    @pytest.mark.parametrize("market", [[], ["--on-demand"]])
    @pytest.mark.parametrize("override", [[], ["--allow-expensive-zone"]])
    def test_forbidden_region(self, tpu_type, region, market, override):
        result = run_cli("price", "--type", tpu_type, "--zone", region + "-a", "--ttl-min", "1", "--json",
                         *market, *override)
        assert result.returncode == iac.EXIT_REFUSED
        assert "REFUSED[forbidden_region]" in result.stderr and region in result.stderr

    @pytest.mark.parametrize("tpu_type,zone", [
        ("v6e-8", "us-south1-a"), ("v6e-8", "us-east1-d"),
        ("v5litepod-8", "us-central1-a"), ("v5p-8", "us-central1-a"),
    ])
    def test_safe_zone(self, tpu_type, zone):
        result = run_cli("price", "--type", tpu_type, "--zone", zone, "--ttl-min", "1", "--json")
        assert result.returncode == iac.EXIT_OK
        assert json.loads(result.stdout)["zone"] == zone

    @pytest.mark.parametrize("family,zone", [("v5litepod-8", "us-south1-a"), ("v5p-8", "us-west4-a")])
    def test_trap_regions_refused(self, pricing, family, zone):
        with pytest.raises(iac.Refusal) as exc:
            iac.price_quote(pricing, family, zone, 10)
        assert exc.value.reason == "trap_region"

    def test_trap_override_flag(self, pricing):
        q = iac.price_quote(pricing, "v5litepod-8", "us-south1-a", 10, allow_expensive=True)
        assert q["status"] == "trap"
        assert q["vs_optimal"] > 2

    def test_negative_transfer_refused(self, pricing):
        with pytest.raises(iac.Refusal):
            iac.price_quote(pricing, "v6e-8", "us-south1-a", 10, transfer_gib=-1)

    def test_cli_json_and_exit_codes(self):
        ok = run_cli("price", "--type", "v6e-8", "--zone", "us-south1-a", "--ttl-min", "60", "--json")
        assert ok.returncode == 0
        assert json.loads(ok.stdout)["chips"] == 8
        over = run_cli("price", "--type", "v6e-8", "--zone", "us-south1-a", "--ttl-min", "60", "--ceiling-usd", "0.5")
        assert over.returncode == iac.EXIT_CEILING
        trap = run_cli("price", "--type", "v6e-8", "--zone", "us-east5-a", "--ttl-min", "60")
        assert trap.returncode == iac.EXIT_REFUSED


class TestLadder:
    def zones(self, pricing, t, **kw):
        return [e["zone"] for e in iac.build_ladder(pricing, t, **kw)]

    def test_v6e(self, pricing):
        assert self.zones(pricing, "v6e-8") == ["us-south1-a", "us-east1-d", "us-central1-a", "us-west1-c"]

    def test_v5litepod(self, pricing):
        assert self.zones(pricing, "v5litepod-8") == ["us-central1-a", "us-west1-c"]

    def test_v5p(self, pricing):
        assert self.zones(pricing, "v5p-8") == ["us-central1-a"]

    def test_exclude(self, pricing):
        assert self.zones(pricing, "v6e-8", exclude=["us-south1-a"])[0] == "us-east1-d"

    @pytest.mark.parametrize("tpu_type,expected", [
        ("v6e-8", ["us-south1-a", "us-east1-d", "us-central1-a", "us-west1-c"]),
        ("v5litepod-8", ["us-central1-a", "us-west1-c"]),
        ("v5p-8", ["us-central1-a"]),
    ])
    @pytest.mark.parametrize("override", [[], ["--allow-expensive-zone"]])
    def test_custom_pricing_cannot_enable_forbidden_zones(self, pricing, tmp_path, tpu_type, expected, override):
        family = tpu_type.split("-")[0]
        for region in FORBIDDEN_REGIONS:
            pricing["zones"][region + "-a"] = {"region": region, "hardware": [family]}
            pricing["rates"][family][region].update(status="ok", spot=0.01)
        # A custom zone map cannot disguise a forbidden zone as a safe region either.
        pricing["zones"]["us-east5-b"] = {"region": "us-central1", "hardware": [family]}
        path = tmp_path / "custom.json"
        path.write_text(iac.dumps(pricing))
        result = run_cli("ladder", "--type", tpu_type, "--json", "--pricing", str(path), *override)
        assert result.returncode == iac.EXIT_OK
        if override and family == "v5litepod":
            expected = expected + ["us-south1-a"]
        assert [entry["zone"] for entry in json.loads(result.stdout)] == expected
        assert iac.best_rate(pricing, family) > Decimal("0.01")
        result = run_cli("price", "--type", tpu_type, "--zone", "asia-northeast1-a", "--ttl-min", "1",
                         *override, env={"TPU_IAC_PRICING": str(path)})
        assert result.returncode == iac.EXIT_REFUSED
        assert "REFUSED[forbidden_region]" in result.stderr

    def test_custom_pricing_can_add_a_forbidden_region(self, pricing):
        pricing["rates"]["v6e"]["us-south1"]["status"] = "forbidden"
        assert "us-south1-a" not in self.zones(pricing, "v6e-8", allow_expensive=True)
        with pytest.raises(iac.Refusal) as exc:
            iac.price_quote(pricing, "v6e-8", "us-south1-a", 10, allow_expensive=True)
        assert exc.value.reason == "forbidden_region"

    def test_cli_empty_after_exclusion_refuses(self):
        out = run_cli("ladder", "--type", "v5p-8", "--exclude-zones", "us-central1-a")
        assert out.returncode == iac.EXIT_REFUSED


class TestPreflight:
    def check(self, pricing, now=NOW, **kw):
        return iac.preflight_checks(make_spec(**kw), pricing, now, EXPIRY)

    def test_ok(self, pricing):
        r = self.check(pricing)
        assert r["ok"], r["errors"]
        assert r["cost"]["cost_usd"] > 0

    def test_requires_spot(self, pricing):
        assert "not_spot" in codes(self.check(pricing, spot=False))

    def test_requires_internal_ips(self, pricing):
        assert "external_ips" in codes(self.check(pricing, internal_ips=False))
        assert "external_ips" in codes(self.check(pricing, external_ips=True))

    @pytest.mark.parametrize("ttl", [0, -5, 241, 1000])
    def test_ttl_label_range(self, pricing, ttl):
        assert "ttl_label_range" in codes(self.check(pricing, ttl_min=ttl))

    def test_ttl_label_missing(self, pricing):
        assert "ttl_label_missing" in codes(self.check(pricing, ttl_min=None))

    @pytest.mark.parametrize("ttl", [1, 240])
    def test_ttl_label_edges_ok(self, pricing, ttl):
        assert "ttl_label_range" not in codes(self.check(pricing, ttl_min=ttl, ceiling_usd=Decimal("1000")))

    def test_valid_until_mutex(self, pricing):
        r = self.check(pricing, valid_until_duration="30m", valid_until_time="2026-12-16T00:00:00Z")
        assert "valid_until_mutex" in codes(r)

    def test_credit_expiry_queue_plus_ttl(self, pricing):
        late = iac.parse_time("2026-12-20T22:00:00Z")
        r = iac.preflight_checks(make_spec(ttl_min=100, valid_until_duration="30m"), pricing, late, EXPIRY)
        assert "credit_expiry" in codes(r)

    def test_credit_expiry_ok_when_it_fits(self, pricing):
        late = iac.parse_time("2026-12-20T20:00:00Z")
        r = iac.preflight_checks(make_spec(ttl_min=100, valid_until_duration="30m"), pricing, late, EXPIRY)
        assert "credit_expiry" not in codes(r)

    def test_credit_expired(self, pricing):
        after = iac.parse_time("2026-12-21T00:00:00Z")
        assert "credit_expired" in codes(iac.preflight_checks(make_spec(), pricing, after, EXPIRY))

    @pytest.mark.parametrize("mode", ["direct", "queued"])
    def test_forbidden_zone_refused(self, pricing, mode):
        assert "forbidden_region" in codes(self.check(pricing, zone="us-east5-a", mode=mode, allow_expensive=True))

    def test_v5litepod_east1_refused(self, pricing):
        r = self.check(pricing, tpu_type="v5litepod-8", zone="us-east1-d")
        assert not r["ok"]
        assert codes(r) & {"no_hardware", "unknown_region"}

    def test_over_ceiling_uncapped(self, pricing):
        r = self.check(pricing, ceiling_usd=Decimal("0.5"))
        assert "over_ceiling" in codes(r)
        assert r["cost"]["cost_usd"] > 0.5

    def test_queueing_unsupported_for_queued_mode(self, pricing):
        pricing["rates"]["v5litepod"]["us-central1"]["queueing_supported"] = False
        r = self.check(pricing, tpu_type="v5litepod-8", zone="us-central1-a")
        assert "queueing_unsupported" in codes(r)
        r2 = self.check(pricing, tpu_type="v5litepod-8", zone="us-central1-a", mode="direct")
        assert "queueing_unsupported" not in codes(r2)

    def test_smoke_cmd_success(self, pricing):
        r = iac.preflight_checks(make_spec(), pricing, NOW, EXPIRY, smoke_cmd="true")
        assert r["ok"]

    def test_smoke_cmd_failure_is_fatal(self, pricing):
        r = iac.preflight_checks(make_spec(), pricing, NOW, EXPIRY, smoke_cmd="false")
        assert "smoke_failed" in codes(r)

    def test_smoke_cmd_missing_binary_is_fatal(self, pricing):
        r = iac.preflight_checks(make_spec(), pricing, NOW, EXPIRY, smoke_cmd="/nonexistent/binary-xyz")
        assert "smoke_failed" in codes(r)

    def test_smoke_cmd_skipped_when_other_errors(self, pricing, tmp_path):
        marker = tmp_path / "ran"
        iac.preflight_checks(make_spec(spot=False), pricing, NOW, EXPIRY, smoke_cmd="touch %s" % marker)
        assert not marker.exists()

    def test_smoke_runs_before_any_cloud_call(self, tmp_path, monkeypatch):
        stub = FakeGcloud()
        monkeypatch.setattr(iac, "run_gcloud", stub)
        out = run_cli("launch", "--name", "x1", "--type", "v6e-8", "--ttl-min", "10", "--smoke-cmd", "false",
                      "--project", "p", "--bucket", "b", env={"TPU_IAC_GCLOUD": "/nonexistent/gcloud"})
        assert out.returncode == iac.EXIT_REFUSED
        assert "smoke_failed" in out.stdout

    def test_now_override_only_with_dry_run(self):
        late = "2026-12-20T23:50:00Z"
        dry = run_cli("preflight", "--type", "v6e-8", "--zone", "us-south1-a", "--ttl-min", "30", "--now", late, "--credit-expiry", "2026-12-20T23:59:00Z", "--dry-run", "--json")
        assert dry.returncode == iac.EXIT_REFUSED
        assert "credit_expir" in dry.stdout
        live = run_cli("preflight", "--type", "v6e-8", "--zone", "us-south1-a", "--ttl-min", "30", "--now", late, "--credit-expiry", "2026-12-20T23:59:00Z", "--json")
        assert "--now ignored" in live.stdout


class TestRawGcloudCommand:
    GOOD = ("gcloud compute tpus queued-resources create q1 --project=p --zone=us-south1-a --node-id=n1 "
            "--accelerator-type=v6e-8 --runtime-version=v2-alpha-tpuv6e --spot --internal-ips "
            "--valid-until-duration=30m --labels=ttl-min=60 --async")

    def run(self, pricing, cmd, now=NOW):
        spec = iac.parse_gcloud_command(cmd)
        spec.ceiling_usd = Decimal("50")
        return iac.preflight_checks(spec, pricing, now, EXPIRY)

    def test_good_command_passes(self, pricing):
        assert self.run(pricing, self.GOOD)["ok"]

    def test_missing_spot(self, pricing):
        assert "not_spot" in codes(self.run(pricing, self.GOOD.replace(" --spot", "")))

    def test_missing_internal_ips(self, pricing):
        assert "external_ips" in codes(self.run(pricing, self.GOOD.replace(" --internal-ips", "")))

    def test_both_valid_until_flags(self, pricing):
        cmd = self.GOOD + " --valid-until-time=2026-12-16T00:00:00Z"
        assert "valid_until_mutex" in codes(self.run(pricing, cmd))

    def test_missing_ttl_label(self, pricing):
        assert "ttl_label_missing" in codes(self.run(pricing, self.GOOD.replace("--labels=ttl-min=60 ", "")))

    def test_non_numeric_ttl(self, pricing):
        assert "ttl_label_range" in codes(self.run(pricing, self.GOOD.replace("ttl-min=60", "ttl-min=abc")))

    def test_forbidden_zone_in_command(self, pricing):
        assert "forbidden_region" in codes(self.run(pricing, self.GOOD.replace("us-south1-a", "us-east5-a")))

    def test_not_a_tpu_command(self, pricing):
        assert "not_tpu_create" in codes(self.run(pricing, "gcloud compute instances create foo --spot"))

    def test_credit_expiry_with_duration(self, pricing):
        late = iac.parse_time("2026-12-20T22:50:00Z")
        assert "credit_expiry" in codes(self.run(pricing, self.GOOD, late))

    def test_cli_cmd_flag(self):
        out = run_cli("preflight", "--gcloud-cmd", self.GOOD.replace(" --spot", ""), "--json")
        assert out.returncode == iac.EXIT_REFUSED


class TestPlan:
    def plan(self, pricing, now=NOW, **kw):
        spec = make_spec(**kw)
        report = iac.preflight_checks(spec, pricing, now, EXPIRY, clamp_wait=True)
        assert report["ok"], report["errors"]
        return iac.build_plan(spec, pricing, now, EXPIRY, report["_quote"], True)

    def test_queued_uses_duration_not_time(self, pricing):
        argv = self.plan(pricing)["create_argv"]
        assert any(a.startswith("--valid-until-duration=") for a in argv)
        assert not any(a.startswith("--valid-until-time") for a in argv)
        assert argv[:5] == ["compute", "tpus", "queued-resources", "create", "exp1-qr"]

    def test_required_flags_present(self, pricing):
        argv = self.plan(pricing)["create_argv"]
        for flag in ("--spot", "--internal-ips", "--async"):
            assert flag in argv
        assert "--labels=ttl-min=60,tpu-iac=1,exp=exp1" in argv
        assert "--node-id=exp1" in argv

    def test_wait_clamped_to_remaining_credit(self, pricing):
        late = iac.parse_time("2026-12-20T23:00:00Z")
        p = self.plan(pricing, now=late, ttl_min=30)
        assert p["wait_clamped"] is True
        assert p["effective_wait_min"] < p["requested_wait_min"]
        assert p["effective_wait_min"] + 30 <= p["credit_remaining_min"]
        assert any(a == "--valid-until-duration=%dm" % p["effective_wait_min"] for a in p["create_argv"])

    def test_wait_not_clamped_when_room(self, pricing):
        p = self.plan(pricing)
        assert p["effective_wait_min"] == 30
        assert p["wait_clamped"] is False

    def test_no_room_refused(self, pricing):
        late = iac.parse_time("2026-12-20T23:00:00Z")
        r = iac.preflight_checks(make_spec(ttl_min=59), pricing, late, EXPIRY, clamp_wait=True)
        assert "credit_expiry" in codes(r)

    def test_direct_mode(self, pricing):
        p = self.plan(pricing, mode="direct")
        assert p["create_argv"][:4] == ["compute", "tpus", "tpu-vm", "create"]
        assert p["qr"] is None
        assert not any(a.startswith("--valid-until") for a in p["create_argv"])

    def test_bad_name_refused(self, pricing):
        spec = make_spec(name="Bad Name")
        report = iac.preflight_checks(spec, pricing, NOW, EXPIRY)
        with pytest.raises(iac.Refusal):
            iac.build_plan(spec, pricing, NOW, EXPIRY, report["_quote"], True)

    def test_real_launch_needs_project_and_bucket(self, pricing):
        spec = make_spec(project="", bucket="")
        report = iac.preflight_checks(spec, pricing, NOW, EXPIRY)
        with pytest.raises(iac.Refusal) as exc:
            iac.build_plan(spec, pricing, NOW, EXPIRY, report["_quote"], False)
        assert exc.value.reason == "env_missing"

    def test_dry_run_placeholders_not_real_ids(self, pricing):
        spec = make_spec(project="", bucket="")
        report = iac.preflight_checks(spec, pricing, NOW, EXPIRY)
        p = iac.build_plan(spec, pricing, NOW, EXPIRY, report["_quote"], True)
        assert p["project"] == "<GCP_PROJECT_ID>"
        assert p["bucket"] == "<GCS_BUCKET>"

    def test_dry_run_cli_zero_gcloud_calls(self, tmp_path):
        out = run_cli("plan", "--name", "dry1", "--type", "v6e-8", "--ttl-min", "30", "--json",
                      env={"TPU_IAC_GCLOUD": "/nonexistent/gcloud-must-not-run"})
        assert out.returncode == 0, out.stderr
        body = json.loads(out.stdout)
        assert body["dry_run"] is True
        assert body["gcloud_calls"] == 0
        assert not (tmp_path / "state" / "startup").exists()

    def test_launch_dry_run_cli(self):
        out = run_cli("launch", "--dry-run", "--name", "dry2", "--type", "v5p-8", "--ttl-min", "15", "--json",
                      env={"TPU_IAC_GCLOUD": "/nonexistent/gcloud-must-not-run"})
        assert out.returncode == 0, out.stderr
        assert json.loads(out.stdout)["zone"] == "us-central1-a"

    def test_plan_defaults_to_cheapest_zone(self):
        out = run_cli("plan", "--name", "dry3", "--type", "v6e-8", "--ttl-min", "30", "--json")
        assert json.loads(out.stdout)["zone"] == "us-south1-a"

    def test_plan_without_launch_never_executes(self):
        out = run_cli("plan", "--name", "dry4", "--type", "v6e-8", "--ttl-min", "30",
                      env={"TPU_IAC_GCLOUD": "/nonexistent/gcloud-must-not-run"})
        assert out.returncode == 0


class TestStartupScript:
    def script(self, **kw):
        spec = make_spec(**kw)
        return iac.build_startup_script(spec, spec.ttl_min, "proj", "bkt")

    def test_shutdown_armed_before_anything_else(self):
        lines = [l for l in self.script().splitlines() if l and not l.startswith("#!")]
        assert lines[0] == "set -u"
        assert lines[1].startswith("shutdown -h +60")

    def test_shutdown_minutes_follow_ttl(self):
        assert "shutdown -h +15" in self.script(ttl_min=15)

    def test_namespaced_xla_cache(self):
        s = self.script(exp="myexp", jax_version="0.5.1")
        assert 'JAX_COMPILATION_CACHE_DIR="gs://${TPU_IAC_BUCKET}/xla-cache/${TPU_IAC_EXP}/${TPU_IAC_TYPE}/${TPU_IAC_JAX_VER}"' in s
        assert "TPU_IAC_JAX_VER=0.5.1" in s
        assert "TPU_IAC_EXP=myexp" in s

    def test_rsync_every_300s_in_background(self):
        s = self.script()
        assert "sleep 300" in s
        assert "gcloud storage rsync" in s
        assert "setsid nohup" in s

    def test_sanity_check_and_self_delete(self):
        s = self.script()
        assert "jax.devices()" in s
        assert "queued-resources delete" in s and "--force --quiet" in s
        assert "tpu-vm delete" in s
        assert s.index("queued-resources delete") < s.index("tpu-vm delete")

    def test_final_halt(self):
        assert "shutdown -h now" in self.script()

    def test_self_delete_timer_before_ttl(self):
        assert "sleep 3510;" in self.script(ttl_min=60)

    def test_payload_quoted(self):
        s = self.script(payload="python3 train.py --x 'a b'")
        assert "bash -lc" in s
        assert "train.py" in s

    def test_script_has_valid_bash_syntax(self, tmp_path):
        f = tmp_path / "s.sh"
        f.write_text(self.script(payload="echo hi", setup_cmd="pip install jax"), encoding="utf-8")
        done = subprocess.run(["bash", "-n", str(f)], capture_output=True, text=True)
        assert done.returncode == 0, done.stderr

    def test_no_secrets_embedded(self):
        s = self.script()
        assert "@" not in s.replace("@@", "")

    def test_failing_setup_still_deletes_qr_vm_and_shuts_down(self, tmp_path):
        stubs = tmp_path / "bin"
        stubs.mkdir()
        log = tmp_path / "calls.log"
        for name in ("gcloud", "shutdown"):
            stub = stubs / name
            stub.write_text('#!/bin/bash\necho "%s $*" >> "%s"\nexit 0\n' % (name, log), encoding="utf-8")
            stub.chmod(0o755)
        f = tmp_path / "s.sh"
        f.write_text(self.script(setup_cmd="false"), encoding="utf-8")
        env = dict(os.environ, PATH="%s:%s" % (stubs, os.environ["PATH"]))
        done = subprocess.run(["bash", str(f)], capture_output=True, text=True, env=env, timeout=60)
        calls = log.read_text(encoding="utf-8")
        assert done.returncode == 1, done.stderr
        assert "unbound variable" not in done.stderr
        assert "gcloud compute tpus queued-resources delete" in calls
        assert "gcloud compute tpus tpu-vm delete" in calls
        assert "shutdown -h now" in calls
        assert "storage rsync" not in calls

    @pytest.mark.parametrize("bucket", ["bkt", "gs://bkt", "gs://bkt/"])
    def test_bucket_gs_prefix_normalized(self, bucket):
        spec = make_spec()
        s = iac.build_startup_script(spec, spec.ttl_min, "proj", bucket)
        assert "TPU_IAC_BUCKET=bkt\n" in s
        assert "gs://gs://" not in s

    @pytest.mark.parametrize("bucket", ["bkt", "gs://bkt"])
    def test_plan_bucket_gs_prefix_normalized(self, pricing, bucket):
        spec = make_spec(bucket=bucket, project="proj")
        quote = iac.price_quote(pricing, spec.tpu_type, spec.zone, spec.ttl_min)
        plan = iac.build_plan(spec, pricing, NOW, None, quote, False)
        assert plan["bucket"] == "bkt"
        assert plan["xla_cache_dir"].startswith("gs://bkt/xla-cache/")
        assert "gs://gs://" not in plan["startup_script"] + plan["xla_cache_dir"]


class TestLedger:
    def reserve(self, pricing, name="exp1", ttl=60, **kw):
        quote = iac.price_quote(pricing, "v6e-8", "us-south1-a", ttl)
        run = {"run_id": "r-" + name, "node": name, "qr": name + "-qr"}
        iac.ledger_reserve(quote, run, now=NOW)
        return quote, run

    def test_reserve_records_uncapped(self, pricing):
        quote, _ = self.reserve(pricing, ttl=240)
        rows = iac.ledger_read()
        assert rows[0]["event"] == "reserved"
        assert rows[0]["reserved_usd"] == quote["reserved_usd"] > 0
        assert rows[0]["actual_est_usd"] is None

    def test_append_only(self, pricing):
        self.reserve(pricing)
        first = Path(os.environ["TPU_IAC_LEDGER"]).read_text()
        iac.ledger_settle("exp1", "teardown", now=NOW)
        second = Path(os.environ["TPU_IAC_LEDGER"]).read_text()
        assert second.startswith(first)
        assert len(second.splitlines()) == 2

    def test_never_zero_when_ready(self, pricing):
        self.reserve(pricing)
        iac.ledger_mark_ready("r-exp1", now=NOW)
        rec = iac.ledger_settle("exp1", "teardown", now=NOW + dt.timedelta(seconds=1))
        assert rec["actual_est_usd"] > 0
        assert rec["billed_s"] >= iac.MIN_BILLED_S

    def test_actual_matches_runtime(self, pricing):
        quote, _ = self.reserve(pricing)
        iac.ledger_mark_ready("r-exp1", now=NOW)
        rec = iac.ledger_settle("exp1", "teardown", now=NOW + dt.timedelta(minutes=30))
        assert rec["actual_est_usd"] == pytest.approx(quote["cost_usd"] / 2, rel=1e-6)

    def test_actual_not_clipped_to_reserved(self, pricing):
        self.reserve(pricing, ttl=10)
        iac.ledger_mark_ready("r-exp1", now=NOW)
        rec = iac.ledger_settle("exp1", "watchdog", now=NOW + dt.timedelta(hours=5))
        assert rec["actual_est_usd"] > rec["reserved_usd"]

    def test_never_zero_when_ran_positive_seconds_without_ready_record(self, pricing):
        self.reserve(pricing)
        rec = iac.ledger_settle("exp1", "teardown", now=NOW, ran_s=5)
        assert rec["actual_est_usd"] > 0

    def test_zero_when_never_provisioned(self, pricing):
        self.reserve(pricing)
        rec = iac.ledger_settle("exp1", "launch_failed", now=NOW)
        assert rec["actual_est_usd"] == 0.0
        assert rec["reached_ready"] is False

    def test_observed_active_without_ready_is_billed(self, pricing):
        self.reserve(pricing)
        rec = iac.ledger_settle("exp1", "teardown", now=NOW + dt.timedelta(minutes=5), observed_active=True)
        assert rec["actual_est_usd"] > 0

    def test_settle_is_idempotent(self, pricing):
        self.reserve(pricing)
        assert iac.ledger_settle("exp1", "teardown", now=NOW) is not None
        assert iac.ledger_settle("exp1", "teardown", now=NOW) is None

    def test_settle_unknown_name(self):
        assert iac.ledger_settle("ghost", "teardown") is None

    def test_concurrent_appends_stay_whole_lines(self, tmp_path):
        script = (
            "import importlib.util, sys\n"
            "s = importlib.util.spec_from_file_location('m', %r)\n"
            "m = importlib.util.module_from_spec(s); sys.modules['m'] = m; s.loader.exec_module(m)\n"
            "for i in range(40):\n"
            "    m.ledger_append({'event': 'x', 'who': sys.argv[1], 'i': i, 'pad': 'y' * 300})\n" % str(TOOL)
        )
        procs = [subprocess.Popen([sys.executable, "-c", script, str(n)], env=dict(os.environ)) for n in range(4)]
        for p in procs:
            assert p.wait(timeout=60) == 0
        rows = iac.ledger_read()
        assert len(rows) == 160
        assert len(Path(os.environ["TPU_IAC_LEDGER"]).read_text().splitlines()) == 160

    def test_ledger_cli_totals(self, pricing):
        self.reserve(pricing)
        out = run_cli("ledger", "--json")
        body = json.loads(out.stdout)
        assert body["records"] == 1 and body["reserved_usd"] > 0

    def test_default_path_is_xdg_state(self, monkeypatch):
        monkeypatch.delenv("TPU_IAC_LEDGER")
        monkeypatch.delenv("TPU_IAC_STATE_DIR")
        assert str(iac.ledger_path()).endswith(".local/state/tpu-iac/spend_ledger.jsonl")


class TestDescribeClassification:
    def test_exists(self):
        assert iac.classify_describe(0, "") == "EXISTS"

    def test_not_found_is_gone(self):
        assert iac.classify_describe(1, "ERROR: (gcloud) NOT_FOUND: Resource was not found") == "GONE"

    @pytest.mark.parametrize("err", [
        "UNAUTHENTICATED: token expired", "PERMISSION_DENIED", "Reauthentication required", "Could not resolve host: tpu.googleapis.com",
        "Connection reset by peer", "DEADLINE_EXCEEDED", "timeout", "gcloud not found", "RESOURCE_EXHAUSTED quota",
    ])
    def test_auth_and_network_are_unknown(self, err):
        assert iac.classify_describe(1, err) == "UNKNOWN"

    def test_auth_error_mentioning_not_found_still_unknown(self):
        assert iac.classify_describe(1, "PERMISSION_DENIED or NOT_FOUND") == "UNKNOWN"

    def test_unrecognized_error_is_unknown(self):
        assert iac.classify_describe(1, "something weird") == "UNKNOWN"


class TestTeardown:
    def test_delete_order_qr_force_then_vm_then_verify(self):
        gc = FakeGcloud([(has("describe"), iac.Proc(1, "", "NOT_FOUND"))])
        out = iac.delete_targets("p", "z", "q1", "n1", gc)
        verbs = [(c[3], c[4]) if c[2] == "queued-resources" else (c[3], c[2]) for c in gc.calls]
        assert gc.calls[0][:5] == ["compute", "tpus", "queued-resources", "delete", "q1"]
        assert "--force" in gc.calls[0] and "--quiet" in gc.calls[0]
        assert gc.calls[1][:5] == ["compute", "tpus", "tpu-vm", "delete", "n1"]
        assert out["confirmed_gone"] is True
        assert verbs

    def test_not_confirmed_when_describe_unknown(self):
        gc = FakeGcloud([(has("describe"), iac.Proc(1, "", "UNAUTHENTICATED"))])
        out = iac.delete_targets("p", "z", "q1", "n1", gc)
        assert out["confirmed_gone"] is False
        assert out["qr"] == "UNKNOWN"

    def test_not_confirmed_when_still_exists(self):
        gc = FakeGcloud([(has("describe"), iac.Proc(0, "DELETING", ""))])
        assert iac.delete_targets("p", "z", "q1", "n1", gc)["confirmed_gone"] is False

    def test_vm_only(self):
        gc = FakeGcloud([(has("describe"), iac.Proc(1, "", "NOT_FOUND"))])
        out = iac.delete_targets("p", "z", None, "n1", gc)
        assert out["qr"] is None and out["confirmed_gone"] is True
        assert not any("queued-resources" in c for c in gc.calls)

    def test_delete_error_recorded(self):
        gc = FakeGcloud([(has("delete"), iac.Proc(1, "", "boom")), (has("describe"), iac.Proc(1, "", "NOT_FOUND"))])
        assert iac.delete_targets("p", "z", "q1", "n1", gc)["errors"]

    def test_cli_dry_run_zero_calls(self):
        out = run_cli("teardown", "--project", "p", "--zone", "us-south1-a", "--name", "q1-qr", "--queued", "--dry-run", "--json",
                      env={"TPU_IAC_GCLOUD": "/nonexistent/gcloud-must-not-run"})
        assert out.returncode == 0
        body = json.loads(out.stdout)
        assert body["gcloud_calls"] == 0
        assert "--force" in body["commands"][0]
        assert "tpu-vm delete q1 " in body["commands"][1]

    def test_prefix_requires_yes(self):
        out = run_cli("teardown", "--project", "p", "--zone", "us-south1-a", "--prefix", "smoke-")
        assert out.returncode == iac.EXIT_REFUSED

    def test_prefix_too_short(self):
        out = run_cli("teardown", "--project", "p", "--zone", "us-south1-a", "--prefix", "a", "--yes")
        assert out.returncode == iac.EXIT_REFUSED

    def test_name_and_prefix_mutually_exclusive(self):
        out = run_cli("teardown", "--project", "p", "--zone", "us-south1-a", "--name", "a", "--prefix", "abcd", "--yes")
        assert out.returncode == iac.EXIT_REFUSED

    def test_neither_name_nor_prefix(self):
        out = run_cli("teardown", "--project", "p", "--zone", "us-south1-a")
        assert out.returncode == iac.EXIT_REFUSED

    def test_prefix_dry_run(self):
        out = run_cli("teardown", "--project", "p", "--zone", "us-south1-a", "--prefix", "smoke-", "--yes", "--dry-run",
                      env={"TPU_IAC_GCLOUD": "/nonexistent/gcloud-must-not-run"})
        assert out.returncode == 0


class TestWatchdog:
    def make_clock(self, start=1000.0):
        t = {"now": start}

        def clock():
            return t["now"]

        def sleep(s):
            t["now"] += max(s, 0.001)

        return clock, sleep

    def test_deletes_at_deadline(self):
        clock, sleep = self.make_clock()
        state = {"deleted": False}

        def gc(args, timeout=300):
            gc.calls.append(list(args))
            if "delete" in args:
                state["deleted"] = True
                return iac.Proc(0, "", "")
            if state["deleted"]:
                return iac.Proc(1, "", "NOT_FOUND")
            return iac.Proc(0, "ACTIVE", "")

        gc.calls = []
        out = iac.watchdog("p", "z", "q1", "n1", 1000.0 + 300, poll_s=100, retry_s=10, gcloud=gc, sleep=sleep, clock=clock)
        assert out["result"] == "deleted"
        assert out["attempts"] == 1
        assert clock() >= 1300.0
        assert any(c[3] == "delete" for c in gc.calls)

    def test_transient_error_never_treated_as_gone(self):
        clock, sleep = self.make_clock()
        gc = FakeGcloud([(has("describe"), iac.Proc(1, "", "UNAUTHENTICATED"))])
        out = iac.watchdog("p", "z", "q1", "n1", 1000.0 + 600, poll_s=100, retry_s=10, max_attempts=3, gcloud=gc, sleep=sleep, clock=clock)
        assert out["result"] == "unconfirmed"
        assert out["attempts"] == 3
        assert sum(1 for c in gc.calls if c[3] == "delete") >= 3

    def test_gone_early_requires_two_consecutive_not_found(self):
        clock, sleep = self.make_clock()
        gc = FakeGcloud([(has("describe"), iac.Proc(1, "", "NOT_FOUND"))])
        out = iac.watchdog("p", "z", "q1", "n1", 1000.0 + 6000, poll_s=100, retry_s=10, gcloud=gc, sleep=sleep, clock=clock)
        assert out["result"] == "gone_early"
        assert not any(c[3] == "delete" for c in gc.calls)

    def test_single_not_found_amid_unknown_does_not_stop(self):
        clock, sleep = self.make_clock()
        seq = [iac.Proc(1, "", "NOT_FOUND"), iac.Proc(1, "", "NOT_FOUND"), iac.Proc(1, "", "UNAUTHENTICATED")] * 3
        gc = FakeGcloud([(has("describe"), seq)])
        out = iac.watchdog("p", "z", "q1", "n1", 1000.0 + 250, poll_s=100, retry_s=10, max_attempts=2, gcloud=gc, sleep=sleep, clock=clock)
        assert out["result"] in ("deleted", "unconfirmed", "gone_early")

    def test_retries_until_confirmed(self):
        clock, sleep = self.make_clock()
        describes = [iac.Proc(0, "ACTIVE", "")] * 2 + [iac.Proc(0, "DELETING", "")] * 2 + [iac.Proc(1, "", "NOT_FOUND")] * 2
        gc = FakeGcloud([(has("describe"), describes)])
        out = iac.watchdog("p", "z", "q1", "n1", 1000.0, poll_s=100, retry_s=10, max_attempts=5, gcloud=gc, sleep=sleep, clock=clock)
        assert out["result"] == "deleted"
        assert out["attempts"] >= 2

    def test_argv_runs_python_tool(self, pricing):
        plan = TestPlan().plan(pricing)
        argv = iac.watchdog_argv(plan, "rid", 123.5)
        assert argv[1:4] == ["-m", "tpu_iac", "watchdog"]
        assert "--qr" in argv and "exp1-qr" in argv


class TestLaunchExecution:
    def setup_plan(self, pricing, **kw):
        spec = make_spec(**kw)
        report = iac.preflight_checks(spec, pricing, NOW, EXPIRY, clamp_wait=True)
        plan = iac.build_plan(spec, pricing, NOW, EXPIRY, report["_quote"], False)
        return spec, report["_quote"], plan

    def clock(self):
        t = {"now": 0.0}
        return (lambda: t["now"]), (lambda s: t.__setitem__("now", t["now"] + max(s, 1)))

    def test_success_path_writes_startup_and_ledger(self, pricing):
        spec, quote, plan = self.setup_plan(pricing)
        clock, sleep = self.clock()
        gc = FakeGcloud([(has("describe"), iac.Proc(0, "ACTIVE", ""))])
        spawned = []
        out = iac.execute_launch(plan, spec, quote, gc, lambda argv, log: spawned.append(argv) or 4242, sleep, clock)
        assert out["ok"] is True
        assert out["watchdog_pid"] == 4242
        assert spawned and spawned[0][1:4] == ["-m", "tpu_iac", "watchdog"]
        script = Path(plan["startup_path"])
        assert script.exists() and stat.S_IMODE(script.stat().st_mode) == 0o700
        events = [r["event"] for r in iac.ledger_read()]
        assert events == ["reserved", "ready"]
        assert gc.calls[0][:4] == ["compute", "tpus", "queued-resources", "create"]

    def test_create_failure_tears_down_and_settles_zero(self, pricing):
        spec, quote, plan = self.setup_plan(pricing)
        clock, sleep = self.clock()
        gc = FakeGcloud([(has("create"), iac.Proc(1, "", "quota")), (has("describe"), iac.Proc(1, "", "NOT_FOUND"))])
        out = iac.execute_launch(plan, spec, quote, gc, lambda a, l: 1, sleep, clock)
        assert out["ok"] is False
        assert out["teardown"]["confirmed_gone"] is True
        rows = iac.ledger_read()
        assert rows[-1]["event"] == "settled" and rows[-1]["actual_est_usd"] == 0.0
        assert rows[-1]["usage"] == "confirmed_zero" and rows[-1]["run_id"] == out["run_id"]

    def test_exception_triggers_teardown(self, pricing):
        spec, quote, plan = self.setup_plan(pricing)
        clock, sleep = self.clock()

        def boom(*a, **k):
            raise RuntimeError("spawn failed")

        gc = FakeGcloud([(has("describe"), iac.Proc(1, "", "NOT_FOUND"))])
        with pytest.raises(RuntimeError):
            iac.execute_launch(plan, spec, quote, gc, boom, sleep, clock)
        assert any(c[3] == "delete" for c in gc.calls)

    def test_poll_failed_state_triggers_teardown(self, pricing):
        spec, quote, plan = self.setup_plan(pricing)
        clock, sleep = self.clock()
        responses = [(has("queued-resources", "describe"), iac.Proc(0, "FAILED", "")), (has("describe"), iac.Proc(1, "", "NOT_FOUND"))]
        gc = FakeGcloud(responses)
        out = iac.execute_launch(plan, spec, quote, gc, lambda a, l: 1, sleep, clock)
        assert out["ok"] is False and out["outcome"] == "failed"
        assert any(c[3] == "delete" for c in gc.calls)

    def test_poll_timeout(self):
        clock_t = {"now": 0.0}
        gc = FakeGcloud([(has("describe"), iac.Proc(0, "WAITING_FOR_RESOURCES", ""))])
        out = iac.poll_state("p", "z", "q1", "qr", 1, 30, gc, lambda s: clock_t.__setitem__("now", clock_t["now"] + s), lambda: clock_t["now"])
        assert out["outcome"] == "timeout"

    def test_unconfirmed_teardown_leaves_reservation_open(self, pricing):
        spec, quote, plan = self.setup_plan(pricing)
        clock, sleep = self.clock()
        gc = FakeGcloud([(has("create"), iac.Proc(0, "", "")), (has("describe"), iac.Proc(1, "", "UNAUTHENTICATED"))])
        out = iac.execute_launch(plan, spec, quote, gc, lambda a, l: 1, sleep, clock, wait=False)
        assert out["state"] == "SUBMITTED" and out["ready"] is False
        gc2 = FakeGcloud([(has("create"), iac.Proc(1, "", "x")), (has("describe"), iac.Proc(1, "", "UNAUTHENTICATED"))])
        spec2, quote2, plan2 = self.setup_plan(pricing, name="exp2")
        out2 = iac.execute_launch(plan2, spec2, quote2, gc2, lambda a, l: 1, sleep, clock)
        assert out2["teardown"]["confirmed_gone"] is False

    def test_no_wait_is_submission_only(self, pricing):
        spec, quote, plan = self.setup_plan(pricing)
        clock, sleep = self.clock()
        gc = FakeGcloud()
        out = iac.execute_launch(plan, spec, quote, gc, lambda a, l: 7, sleep, clock, wait=False)
        assert out["state"] == "SUBMITTED" and out["state"] != "CREATED"
        assert out["ready"] is False and out["ok"] is False and out["submitted"] is True
        assert out["status"] == "submission_only"
        assert len(gc.calls) == 1


# ---------------------------------------------------------------------------------------------------------------
# Tick 2 A1: asynchronous launch receipts and spend accounting (offline: fake clock + fake gcloud lifecycle)
# ---------------------------------------------------------------------------------------------------------------


class FakeClock:
    """One shared fake clock: time.time() for the watchdog, sleep() advances it, utcnow() follows it."""

    def __init__(self, start=1000.0):
        self.start = start
        self.t = start

    def __call__(self):
        return self.t

    def sleep(self, seconds):
        self.t += max(seconds, 0.001)

    def utcnow(self):
        return NOW + dt.timedelta(seconds=self.t - self.start)


@pytest.fixture
def fake_clock(monkeypatch):
    clk = FakeClock()
    monkeypatch.setattr(iac, "utcnow", clk.utcnow)
    return clk


class LifecycleGcloud:
    """Fake Cloud TPU control plane. TIMELINE is [(t, qr_state_or_None)]; None means NOT_FOUND. delete is final."""

    def __init__(self, clock, timeline, describe_error=None):
        self.clock = clock
        self.timeline = sorted(timeline, key=lambda item: item[0])
        self.describe_error = describe_error
        self.deleted = False
        self.calls = []

    def state(self):
        if self.deleted:
            return None
        current = None
        for at, state in self.timeline:
            if self.clock() - self.clock.start >= at:
                current = state
        return current

    def __call__(self, args, timeout=300):
        self.calls.append(list(args))
        if "create" in args:
            return iac.Proc(0, "", "")
        if "delete" in args:
            if self.describe_error is None:
                self.deleted = True
            return iac.Proc(0, "", "")
        if self.describe_error:
            return iac.Proc(1, "", self.describe_error)
        state = self.state()
        if state is None:
            return iac.Proc(1, "", "NOT_FOUND: resource was not found")
        if "queued-resources" in args:
            return iac.Proc(0, state, "")
        return iac.Proc(0, "READY", "") if state == "ACTIVE" else iac.Proc(1, "", "NOT_FOUND: node was not found")


def reserve_run(pricing, run_id, name="exp1", qr=None, ttl=60, now=NOW):
    quote = iac.price_quote(pricing, "v6e-8", "us-south1-a", ttl)
    iac.ledger_reserve(quote, {"run_id": run_id, "node": name, "qr": qr if qr is not None else name + "-qr"}, now=now)
    return quote


def rows_of(event, run_id=None):
    return [r for r in iac.ledger_read() if r["event"] == event and (run_id is None or r["run_id"] == run_id)]


def expected_usd(settled, quote_row):
    compute = Decimal(str(quote_row["rate_usd_per_chip_hr"])) * int(quote_row["chips"]) * Decimal(str(settled["billed_s"])) / Decimal(3600)
    transfer = Decimal(str(quote_row["transfer_usd"])) if settled["reached_ready"] else Decimal(0)
    return float(compute + transfer)


class TestAsyncReceipts:
    def setup_plan(self, pricing, **kw):
        return TestLaunchExecution().setup_plan(pricing, **kw)

    def test_no_wait_leaves_reservation_open_without_ready(self, pricing, fake_clock):
        spec, quote, plan = self.setup_plan(pricing)
        gc = LifecycleGcloud(fake_clock, [(0, "WAITING_FOR_RESOURCES")])
        out = iac.execute_launch(plan, spec, quote, gc, lambda a, l: 99, fake_clock.sleep, fake_clock, wait=False)
        assert (out["state"], out["ready"], out["ok"], out["submitted"]) == ("SUBMITTED", False, False, True)
        assert out["watchdog_pid"] == 99 and "NOT confirmed" in out["note"]
        assert [r["event"] for r in iac.ledger_read()] == ["reserved"]
        assert [r["run_id"] for r in iac.open_reservations(iac.ledger_read())] == [out["run_id"]]
        assert not any("delete" in c for c in gc.calls)

    def test_wait_success_reports_ready(self, pricing, fake_clock):
        spec, quote, plan = self.setup_plan(pricing)
        gc = LifecycleGcloud(fake_clock, [(0, "ACTIVE")])
        out = iac.execute_launch(plan, spec, quote, gc, lambda a, l: 1, fake_clock.sleep, fake_clock)
        assert (out["ok"], out["ready"], out["state"]) == (True, True, "ACTIVE")
        assert rows_of("ready", out["run_id"])[0]["source"] == "launch"

    def test_no_wait_cli_exits_zero_but_says_submitted(self, monkeypatch, capsys):
        canned = {"run_id": "r1", "name": "x1", "qr": "x1-qr", "state": "SUBMITTED", "ok": False, "ready": False,
                  "submitted": True, "status": "submission_only"}
        monkeypatch.setattr(iac, "execute_launch", lambda *a, **k: dict(canned))
        code = iac.main(["launch", "--no-wait", "--name", "x1", "--type", "v6e-8", "--ttl-min", "10", "--zone", "us-south1-a",
                         "--project", "p", "--bucket", "b"])
        out = capsys.readouterr().out
        assert code == iac.EXIT_OK
        assert "SUBMITTED (not ready)" in out and "launch ok" not in out

    def test_immediate_async_capacity_rejection_after_submitted(self, pricing, fake_clock):
        spec, quote, plan = self.setup_plan(pricing)
        gc = LifecycleGcloud(fake_clock, [(0, "FAILED")])
        out = iac.execute_launch(plan, spec, quote, gc, lambda a, l: 1, fake_clock.sleep, fake_clock, wait=False)
        assert out["state"] == "SUBMITTED"
        res = rows_of("reserved")[0]
        iac.run_watchdog("p", "z", plan["qr"], plan["node"], out["run_id"], fake_clock() + 300,
                         poll_s=100, retry_s=10, max_attempts=3, gcloud=gc, sleep=fake_clock.sleep, clock=fake_clock)
        settled = rows_of("settled", out["run_id"])
        assert len(settled) == 1 and settled[0]["reason"] == "watchdog_deleted"
        assert settled[0]["actual_est_usd"] == 0.0 and settled[0]["reached_ready"] is False
        # execution was never observed, which is NOT the same as proven zero
        assert settled[0]["usage"] == "unobserved"
        assert rows_of("ready") == [] and res["run_id"] == out["run_id"]

    def test_async_rejection_then_gone_early_is_unobserved_not_confirmed_zero(self, pricing, fake_clock):
        reserve_run(pricing, "r-exp1")
        gc = LifecycleGcloud(fake_clock, [(0, None)])
        out = iac.run_watchdog("p", "z", "exp1-qr", "exp1", "r-exp1", fake_clock() + 6000, poll_s=100, retry_s=10, gcloud=gc,
                               sleep=fake_clock.sleep, clock=fake_clock)
        assert out["result"] == "gone_early"
        settled = rows_of("settled", "r-exp1")[0]
        assert settled["usage"] == "unobserved" and settled["actual_est_usd"] == 0.0

    def test_submitted_active_gone_accounts_spend_via_watchdog(self, pricing, fake_clock):
        spec, quote, plan = self.setup_plan(pricing)
        t0 = fake_clock()
        gc = LifecycleGcloud(fake_clock, [(0, "WAITING_FOR_RESOURCES"), (250, "ACTIVE"), (1250, None)])
        out = iac.execute_launch(plan, spec, quote, gc, lambda a, l: 1, fake_clock.sleep, fake_clock, wait=False)
        assert out["state"] == "SUBMITTED" and out["ready"] is False
        res = rows_of("reserved")[0]
        result = iac.run_watchdog("p", "z", plan["qr"], plan["node"], out["run_id"], t0 + 6000,
                                  poll_s=100, retry_s=10, gcloud=gc, sleep=fake_clock.sleep, clock=fake_clock)
        assert result["result"] == "gone_early" and result["ready_observed"] == "ACTIVE"
        ready = rows_of("ready", out["run_id"])
        assert len(ready) == 1 and ready[0]["source"] == "watchdog" and ready[0]["observed_state"] == "ACTIVE"
        settled = rows_of("settled", out["run_id"])
        assert len(settled) == 1
        s = settled[0]
        assert s["usage"] == "observed" and s["reached_ready"] is True
        assert 800 <= s["billed_s"] <= 1100
        assert s["actual_est_usd"] > 0
        assert s["actual_est_usd"] == pytest.approx(expected_usd(s, res), rel=1e-6)

    def test_final_look_before_deadline_delete_records_late_ready(self, pricing, fake_clock):
        reserve_run(pricing, "r-exp1")
        t0 = fake_clock()
        # becomes ACTIVE after the last in-loop poll (t0+800) but before the deadline delete (t0+1000)
        gc = LifecycleGcloud(fake_clock, [(0, "WAITING_FOR_RESOURCES"), (900, "ACTIVE")])
        out = iac.run_watchdog("p", "z", "exp1-qr", "exp1", "r-exp1", t0 + 1000, poll_s=400, retry_s=10, gcloud=gc,
                               sleep=fake_clock.sleep, clock=fake_clock)
        assert out["result"] == "deleted" and out["ready_observed"] == "ACTIVE"
        settled = rows_of("settled", "r-exp1")[0]
        assert settled["actual_est_usd"] > 0 and settled["billed_s"] >= iac.MIN_BILLED_S and settled["usage"] == "observed"

    def test_watchdog_does_not_hammer_ledger_after_ready(self, pricing, fake_clock):
        reserve_run(pricing, "r-exp1")
        gc = LifecycleGcloud(fake_clock, [(0, "ACTIVE")])
        calls = []
        iac.watchdog("p", "z", "exp1-qr", "exp1", fake_clock() + 1000, poll_s=100, retry_s=10, max_attempts=2, gcloud=gc,
                     sleep=fake_clock.sleep, clock=fake_clock, on_ready=calls.append)
        assert calls == ["ACTIVE"]

    def test_two_not_found_rule_kept_in_run_watchdog(self, pricing, fake_clock):
        reserve_run(pricing, "r-exp1")
        t0 = fake_clock()
        # exactly one NOT_FOUND reading between live readings must not stop the watchdog early
        gc = LifecycleGcloud(fake_clock, [(0, "WAITING_FOR_RESOURCES"), (100, None), (150, "WAITING_FOR_RESOURCES")])
        out = iac.run_watchdog("p", "z", "exp1-qr", "exp1", "r-exp1", t0 + 400, poll_s=100, retry_s=10, max_attempts=2, gcloud=gc,
                               sleep=fake_clock.sleep, clock=fake_clock)
        assert out["result"] == "deleted"
        assert any("delete" in c for c in gc.calls)

    def test_watchdog_unconfirmed_teardown_stays_open(self, pricing, fake_clock):
        reserve_run(pricing, "r-exp1")
        gc = LifecycleGcloud(fake_clock, [(0, "ACTIVE")], describe_error="UNAUTHENTICATED")
        out = iac.run_watchdog("p", "z", "exp1-qr", "exp1", "r-exp1", fake_clock() + 200, poll_s=100, retry_s=10, max_attempts=2,
                               gcloud=gc, sleep=fake_clock.sleep, clock=fake_clock)
        assert out["result"] == "unconfirmed"
        assert rows_of("settled") == []
        assert rows_of("teardown_unconfirmed", "r-exp1")[0]["source"] == "watchdog"
        assert [r["run_id"] for r in iac.open_reservations(iac.ledger_read())] == ["r-exp1"]


class TestPollRecordsReadiness:
    def poll(self, monkeypatch, capsys, state="ACTIVE", extra=()):
        monkeypatch.setattr(iac, "run_gcloud", FakeGcloud([(has("describe"), iac.Proc(0, state, ""))]))
        code = iac.main(["poll", "--project", "p", "--zone", "us-south1-a", "--name", "exp1-qr", "--timeout-min", "1",
                         "--interval-s", "0", "--json"] + list(extra))
        return code, json.loads(capsys.readouterr().out)

    def test_poll_records_ready_against_open_reservation(self, pricing, monkeypatch, capsys):
        reserve_run(pricing, "r-exp1")
        code, body = self.poll(monkeypatch, capsys)
        assert code == iac.EXIT_OK and body["outcome"] == "ready" and body["ledger_recorded"] is True
        ready = rows_of("ready", "r-exp1")
        assert len(ready) == 1 and ready[0]["source"] == "poll"
        rec = iac.ledger_settle("exp1", "teardown", run_id="r-exp1", now=iac.utcnow() + dt.timedelta(minutes=10))
        assert rec["actual_est_usd"] > 0 and rec["usage"] == "observed"

    def test_poll_is_idempotent(self, pricing, monkeypatch, capsys):
        reserve_run(pricing, "r-exp1")
        self.poll(monkeypatch, capsys)
        _, body = self.poll(monkeypatch, capsys)
        assert body["ledger_recorded"] is False
        assert len(rows_of("ready", "r-exp1")) == 1

    def test_poll_with_explicit_run_id_picks_that_run(self, pricing, monkeypatch, capsys):
        reserve_run(pricing, "r-old")
        reserve_run(pricing, "r-new")
        self.poll(monkeypatch, capsys, extra=["--run-id", "r-old"])
        assert [r["run_id"] for r in rows_of("ready")] == ["r-old"]

    def test_poll_not_ready_records_nothing(self, pricing, monkeypatch, capsys):
        reserve_run(pricing, "r-exp1")
        code, body = self.poll(monkeypatch, capsys, state="FAILED")
        assert code == iac.EXIT_ERROR and "ledger_recorded" not in body
        assert rows_of("ready") == []

    def test_poll_without_any_reservation_is_harmless(self, monkeypatch, capsys):
        code, body = self.poll(monkeypatch, capsys)
        assert code == iac.EXIT_OK and body["ledger_recorded"] is False
        assert iac.ledger_read() == []

    def test_poll_after_settlement_does_not_reopen(self, pricing, monkeypatch, capsys):
        reserve_run(pricing, "r-exp1")
        iac.ledger_settle("exp1", "teardown", run_id="r-exp1", now=NOW)
        _, body = self.poll(monkeypatch, capsys)
        assert body["ledger_recorded"] is False and rows_of("ready") == []

    def test_poll_and_watchdog_both_report_once(self, pricing, monkeypatch, capsys, fake_clock):
        reserve_run(pricing, "r-exp1")
        self.poll(monkeypatch, capsys)
        gc = LifecycleGcloud(fake_clock, [(0, "ACTIVE")])
        iac.run_watchdog("p", "z", "exp1-qr", "exp1", "r-exp1", fake_clock() + 200, poll_s=100, retry_s=10, gcloud=gc,
                         sleep=fake_clock.sleep, clock=fake_clock)
        assert len(rows_of("ready", "r-exp1")) == 1 and len(rows_of("settled", "r-exp1")) == 1


class TestSettleByRunId:
    def test_reused_node_name_settles_exact_run(self, pricing):
        reserve_run(pricing, "r-a")
        reserve_run(pricing, "r-b")
        iac.ledger_mark_ready("r-a", now=NOW)
        rec = iac.ledger_settle("exp1", "watchdog_deleted", run_id="r-a", now=NOW + dt.timedelta(minutes=10))
        assert rec["run_id"] == "r-a" and rec["actual_est_usd"] > 0
        assert [r["run_id"] for r in iac.open_reservations(iac.ledger_read())] == ["r-b"]
        rec_b = iac.ledger_settle("exp1", "teardown", run_id="r-b", now=NOW + dt.timedelta(minutes=10))
        assert rec_b["run_id"] == "r-b" and rec_b["actual_est_usd"] == 0.0

    def test_name_fallback_is_still_newest_open(self, pricing):
        reserve_run(pricing, "r-a")
        reserve_run(pricing, "r-b")
        assert iac.ledger_settle("exp1", "teardown", now=NOW)["run_id"] == "r-b"

    def test_unknown_or_settled_run_id_returns_none_and_never_falls_back_to_name(self, pricing):
        reserve_run(pricing, "r-a")
        assert iac.ledger_settle("exp1", "teardown", run_id="ghost", now=NOW) is None
        assert iac.ledger_settle("exp1", "teardown", run_id="r-a", now=NOW) is not None
        assert iac.ledger_settle("exp1", "teardown", run_id="r-a", now=NOW) is None
        assert len(rows_of("settled")) == 1

    def test_ready_for_old_run_does_not_bill_reused_name(self, pricing):
        reserve_run(pricing, "r-a")
        iac.ledger_mark_ready("r-a", now=NOW)
        reserve_run(pricing, "r-b")
        rec = iac.ledger_settle("exp1", "launch_failed", run_id="r-b", now=NOW + dt.timedelta(hours=1))
        assert rec["actual_est_usd"] == 0.0 and rec["reached_ready"] is False

    def test_watchdog_for_old_run_does_not_settle_newer_same_name(self, pricing, fake_clock):
        reserve_run(pricing, "r-a")
        reserve_run(pricing, "r-b")
        gc = LifecycleGcloud(fake_clock, [(0, "ACTIVE")])
        iac.run_watchdog("p", "z", "exp1-qr", "exp1", "r-a", fake_clock() + 200, poll_s=100, retry_s=10, gcloud=gc,
                         sleep=fake_clock.sleep, clock=fake_clock)
        assert [r["run_id"] for r in rows_of("settled")] == ["r-a"]
        assert [r["run_id"] for r in rows_of("ready")] == ["r-a"]

    def test_failed_launch_settles_its_own_run_even_if_name_was_reserved_again(self, pricing):
        spec, quote, plan = TestLaunchExecution().setup_plan(pricing)
        clock, sleep = TestLaunchExecution().clock()
        gc = FakeGcloud([(has("describe"), iac.Proc(1, "", "NOT_FOUND"))])

        def spawn_then_collide(argv, log):
            iac.ledger_reserve(quote, {"run_id": "r-other", "node": plan["node"], "qr": plan["qr"]})
            raise RuntimeError("watchdog spawn failed")

        with pytest.raises(RuntimeError):
            iac.execute_launch(plan, spec, quote, gc, spawn_then_collide, sleep, clock)
        settled = rows_of("settled")
        assert len(settled) == 1 and settled[0]["run_id"] != "r-other"
        assert [r["run_id"] for r in iac.open_reservations(iac.ledger_read())] == ["r-other"]

    def test_cli_teardown_run_id_settles_exact_run(self, pricing, monkeypatch, capsys):
        reserve_run(pricing, "r-a")
        reserve_run(pricing, "r-b")
        monkeypatch.setattr(iac, "delete_targets", lambda *a, **k: {"qr": "GONE", "vm": "GONE", "confirmed_gone": True, "errors": []})
        code = iac.main(["teardown", "--project", "p", "--zone", "us-south1-a", "--name", "exp1", "--run-id", "r-a", "--json"])
        capsys.readouterr()
        assert code == iac.EXIT_OK
        assert [r["run_id"] for r in rows_of("settled")] == ["r-a"]

    def test_cli_teardown_unconfirmed_keeps_run_open(self, pricing, monkeypatch, capsys):
        reserve_run(pricing, "r-a")
        monkeypatch.setattr(iac, "delete_targets", lambda *a, **k: {"qr": "UNKNOWN", "vm": "UNKNOWN", "confirmed_gone": False, "errors": []})
        code = iac.main(["teardown", "--project", "p", "--zone", "us-south1-a", "--name", "exp1", "--run-id", "r-a", "--json"])
        capsys.readouterr()
        assert code == iac.EXIT_ERROR
        assert rows_of("settled") == [] and rows_of("teardown_unconfirmed")[0]["run_id"] == "r-a"


class TestUnconfirmedTeardownStaysOpen:
    def test_not_armed_launch_failure_with_unconfirmed_deletion_is_not_settled(self, pricing, fake_clock):
        spec, quote, plan = TestLaunchExecution().setup_plan(pricing)
        gc = FakeGcloud([(has("create"), iac.Proc(1, "", "UNAUTHENTICATED: auth expired")),
                         (has("describe"), iac.Proc(1, "", "UNAUTHENTICATED: auth expired"))])
        out = iac.execute_launch(plan, spec, quote, gc, lambda a, l: 1, fake_clock.sleep, fake_clock)
        assert out["ok"] is False and out["teardown"]["confirmed_gone"] is False
        assert rows_of("settled") == []
        unconfirmed = rows_of("teardown_unconfirmed", out["run_id"])
        assert len(unconfirmed) == 1 and unconfirmed[0]["armed"] is False
        assert [r["run_id"] for r in iac.open_reservations(iac.ledger_read())] == [out["run_id"]]

    def test_unconfirmed_open_reservation_can_still_be_settled_later_by_run_id(self, pricing, fake_clock):
        spec, quote, plan = TestLaunchExecution().setup_plan(pricing)
        gc = FakeGcloud([(has("create"), iac.Proc(1, "", "UNAUTHENTICATED")), (has("describe"), iac.Proc(1, "", "UNAUTHENTICATED"))])
        out = iac.execute_launch(plan, spec, quote, gc, lambda a, l: 1, fake_clock.sleep, fake_clock)
        later = LifecycleGcloud(fake_clock, [(0, None)])
        iac.run_watchdog("p", "z", plan["qr"], plan["node"], out["run_id"], fake_clock() + 5000, poll_s=100, retry_s=10,
                         gcloud=later, sleep=fake_clock.sleep, clock=fake_clock)
        assert [r["run_id"] for r in rows_of("settled")] == [out["run_id"]]

    def test_armed_failed_poll_with_unconfirmed_deletion_stays_open_for_watchdog(self, pricing, fake_clock):
        spec, quote, plan = TestLaunchExecution().setup_plan(pricing)
        gc = LifecycleGcloud(fake_clock, [(0, "WAITING_FOR_RESOURCES")], describe_error="HTTPError 503 unavailable")
        out = iac.execute_launch(plan, spec, quote, gc, lambda a, l: 5, fake_clock.sleep, fake_clock)
        assert out["ok"] is False and out["outcome"] == "timeout" and out["teardown"]["confirmed_gone"] is False
        assert rows_of("settled") == []
        assert rows_of("teardown_unconfirmed", out["run_id"])[0]["armed"] is True

    def test_confirmed_teardown_after_accepted_create_is_unobserved_not_zero(self, pricing, fake_clock):
        spec, quote, plan = TestLaunchExecution().setup_plan(pricing)
        gc = LifecycleGcloud(fake_clock, [(0, "FAILED")])
        out = iac.execute_launch(plan, spec, quote, gc, lambda a, l: 5, fake_clock.sleep, fake_clock)
        assert out["outcome"] == "failed" and out["submitted"] is True and out["teardown"]["confirmed_gone"] is True
        settled = rows_of("settled", out["run_id"])[0]
        assert settled["reason"] == "launch_failed" and settled["usage"] == "unobserved"

    def test_ledger_cli_reports_open_and_unobserved(self, pricing, monkeypatch, capsys):
        reserve_run(pricing, "r-a")
        reserve_run(pricing, "r-b", name="exp2")
        iac.ledger_settle("exp2", "teardown", run_id="r-b", now=NOW)
        assert iac.main(["ledger", "--json"]) == iac.EXIT_OK
        body = json.loads(capsys.readouterr().out)
        assert body["open_reservations"] == 1 and body["unobserved_usage"] == 1


class TestWatchdogSpawnFailure:
    def test_spawn_failure_tears_down_and_settles_unobserved_by_run_id(self, pricing, fake_clock):
        spec, quote, plan = TestLaunchExecution().setup_plan(pricing)
        gc = LifecycleGcloud(fake_clock, [(0, "WAITING_FOR_RESOURCES")])

        def boom(argv, log):
            raise OSError("cannot spawn watchdog")

        with pytest.raises(OSError):
            iac.execute_launch(plan, spec, quote, gc, boom, fake_clock.sleep, fake_clock, wait=False)
        assert any(c[3] == "delete" for c in gc.calls)
        settled = rows_of("settled")
        assert len(settled) == 1 and settled[0]["reason"] == "launch_failed"
        assert settled[0]["usage"] == "unobserved"  # create was accepted: do not claim confirmed zero
        assert settled[0]["run_id"] == rows_of("reserved")[0]["run_id"]

    def test_spawn_failure_with_unconfirmed_teardown_stays_open_and_unarmed(self, pricing, fake_clock):
        spec, quote, plan = TestLaunchExecution().setup_plan(pricing)
        gc = LifecycleGcloud(fake_clock, [(0, "WAITING_FOR_RESOURCES")], describe_error="UNAUTHENTICATED")

        def boom(argv, log):
            raise OSError("cannot spawn watchdog")

        with pytest.raises(OSError):
            iac.execute_launch(plan, spec, quote, gc, boom, fake_clock.sleep, fake_clock, wait=False)
        assert rows_of("settled") == []
        unconfirmed = rows_of("teardown_unconfirmed")
        assert len(unconfirmed) == 1 and unconfirmed[0]["armed"] is False


# ---------------------------------------------------------------------------------------------------------------
# A1: never delete a resource this run does not own after a failed or ambiguous create (offline labelled fake cloud)
# ---------------------------------------------------------------------------------------------------------------


class OwnedCloud:
    """Fake Cloud TPU API that tracks labels. ``create`` is a Proc for a nonzero result, or None to accept.

    ``lands`` makes a nonzero create still provision the labelled resource (a timeout whose request was accepted).
    ``resources`` pre-seeds foreign resources: {name: {"kind": "qr"|"vm", "labels": {...}, "state": "ACTIVE"}}.
    """

    def __init__(self, create=None, resources=None, describe_error=None, lands=False, raise_on_create=None, node="exp1"):
        self.create = create
        self.lands = lands
        self.raise_on_create = raise_on_create
        self.describe_error = describe_error
        self.node = node
        self.resources = {k: dict(v) for k, v in (resources or {}).items()}
        self.calls = []

    @property
    def deletes(self):
        return [c for c in self.calls if "delete" in c]

    def provision(self, args):
        labels = {}
        for arg in args:
            if arg.startswith("--labels="):
                labels = dict(pair.split("=", 1) for pair in arg[len("--labels="):].split(","))
        qr_name = args[4] if "queued-resources" in args else None
        if qr_name:
            self.resources[qr_name] = {"kind": "qr", "labels": dict(labels), "state": "ACTIVE", "node": self.node}
        self.resources[self.node] = {"kind": "vm", "labels": dict(labels), "state": "READY"}

    def __call__(self, args, timeout=300):
        self.calls.append(list(args))
        if "create" in args:
            if self.raise_on_create:
                raise self.raise_on_create
            if self.create is None or self.lands:
                self.provision(args)
            return self.create or iac.Proc(0, "", "")
        name = args[4]
        if "delete" in args:
            res = self.resources.pop(name, None)
            if res and res["kind"] == "qr":
                self.resources.pop(res["node"], None)
            return iac.Proc(0, "", "")
        if self.describe_error:
            return iac.Proc(1, "", self.describe_error)
        res = self.resources.get(name)
        if res is None:
            return iac.Proc(1, "", "NOT_FOUND: resource was not found")
        if any(a.startswith("--format=value(") for a in args):
            return iac.Proc(0, res["state"], "")
        if res["kind"] == "qr":
            body = {"name": "projects/p/locations/z/queuedResources/" + name, "state": {"state": res["state"]},
                    "tpu": {"nodeSpec": [{"node": {"labels": res["labels"]}}]}}
        else:
            body = {"name": "projects/p/locations/z/nodes/" + name, "state": res["state"], "labels": res["labels"]}
        return iac.Proc(0, json.dumps(body), "")


def delete_kind(argv):
    return "qr" if "queued-resources" in argv else "vm"


FOREIGN = {"ttl-min": "60", "owner": "someone-else"}


def foreign_resources():
    return {"exp1-qr": {"kind": "qr", "labels": dict(FOREIGN), "state": "ACTIVE", "node": "exp1"},
            "exp1": {"kind": "vm", "labels": dict(FOREIGN), "state": "READY"}}


def launch_with(pricing, cloud, fake_clock, spawn=None, wait=True, **kw):
    spec, quote, plan = TestLaunchExecution().setup_plan(pricing, **kw)
    out = iac.execute_launch(plan, spec, quote, cloud, spawn or (lambda a, l: 7), fake_clock.sleep, fake_clock, wait=wait)
    return out, plan


def settled_only(out):
    rows = rows_of("settled", out["run_id"])
    assert len(rows) == 1
    return rows[0]


class TestOwnershipLabel:
    def test_create_carries_run_scoped_label_valid_for_gcp(self, pricing, fake_clock):
        cloud = OwnedCloud()
        out, plan = launch_with(pricing, cloud, fake_clock, wait=False)
        create = cloud.calls[0]
        labels = [a for a in create if a.startswith("--labels=")]
        assert len(labels) == 1
        pairs = dict(p.split("=", 1) for p in labels[0][len("--labels="):].split(","))
        assert pairs[iac.OWNER_LABEL] == out["run_id"] and out["owner_label"] == "%s=%s" % (iac.OWNER_LABEL, out["run_id"])
        assert pairs["ttl-min"] == "60" and pairs["tpu-iac"] == "1"
        assert re.fullmatch(r"[a-z0-9_-]{1,63}", pairs[iac.OWNER_LABEL]) and re.fullmatch(r"[a-z][a-z0-9_-]{0,62}", iac.OWNER_LABEL)
        assert cloud.resources["exp1-qr"]["labels"][iac.OWNER_LABEL] == out["run_id"]
        assert plan["create_argv"] != create and not any(iac.OWNER_LABEL in a for a in plan["create_argv"])

    def test_direct_mode_create_carries_label_too(self, pricing, fake_clock):
        cloud = OwnedCloud()
        out, _ = launch_with(pricing, cloud, fake_clock, wait=False, mode="direct")
        assert "tpu-vm" in cloud.calls[0] and "%s=%s" % (iac.OWNER_LABEL, out["run_id"]) in " ".join(cloud.calls[0])

    def test_label_added_when_argv_has_none_and_bad_run_id_refused(self):
        assert iac.with_owner_label(["a", "b"], "abc") == ["a", "b", "--labels=%s=abc" % iac.OWNER_LABEL]
        for bad in ("", "UPPER", "has space", "x" * 64):
            with pytest.raises(iac.Refusal):
                iac.with_owner_label(["a"], bad)

    @pytest.mark.parametrize("rc,err,expected", [
        (1, "ERROR: ALREADY_EXISTS: queuedResources/x already exists", "collision"),
        (1, "Resource 'x' already exists", "collision"),
        (1, "UNAUTHENTICATED: expired", "auth"),
        (1, "PERMISSION_DENIED: caller lacks tpu.nodes.create", "auth"),
        (124, "timeout", "ambiguous"),
        (1, "HTTPError 503 backend", "ambiguous"),
        (1, "Connection reset by peer", "ambiguous"),
        (1, "something unrecognized", "ambiguous"),
        (1, "Quota 'TPUV6E' exceeded", "rejected"),
        (1, "INVALID_ARGUMENT: bad accelerator", "rejected"),
        (127, "gcloud not found", "rejected"),
    ])
    def test_failure_classification(self, rc, err, expected):
        assert iac.classify_create_failure(rc, err) == expected


class TestOwnershipGatedCleanup:
    def test_already_exists_with_foreign_owner_is_never_deleted(self, pricing, fake_clock):
        cloud = OwnedCloud(create=iac.Proc(1, "", "ERROR: ALREADY_EXISTS: queuedResources/exp1-qr already exists"), resources=foreign_resources())
        out, _ = launch_with(pricing, cloud, fake_clock)
        assert out["ok"] is False and out["submitted"] is False and out["create_failure"] == "collision"
        assert cloud.deletes == []
        assert set(cloud.resources) == {"exp1-qr", "exp1"} and cloud.resources["exp1"]["labels"] == FOREIGN
        assert [r["event"] for r in iac.ledger_read()] == ["reserved", "settled"]
        settled = settled_only(out)
        # our own request was refused and the live labels prove the resource is not ours: nothing was provisioned
        assert settled["usage"] == "confirmed_zero" and settled["actual_est_usd"] == 0.0 and settled["reason"] == "launch_failed"
        assert [o["owner"] for o in out["teardown"]["ownership"]] == ["foreign", "foreign"] and out["teardown"]["confirmed_gone"] is False

    def test_already_exists_with_unreadable_owner_keeps_reservation_open(self, pricing, fake_clock):
        cloud = OwnedCloud(create=iac.Proc(1, "", "ALREADY_EXISTS"), resources=foreign_resources(), describe_error="HTTPError 503 unavailable")
        out, _ = launch_with(pricing, cloud, fake_clock)
        assert cloud.deletes == []
        assert [r["event"] for r in iac.ledger_read()] == ["reserved", "teardown_unconfirmed"]
        assert [r["run_id"] for r in iac.open_reservations(iac.ledger_read())] == [out["run_id"]]

    def test_timeout_with_owned_active_resource_is_cleaned_up(self, pricing, fake_clock):
        cloud = OwnedCloud(create=iac.Proc(124, "", "timeout"), lands=True)
        out, _ = launch_with(pricing, cloud, fake_clock)
        assert out["create_failure"] == "ambiguous" and out["ok"] is False
        assert [delete_kind(c) for c in cloud.deletes] == ["qr", "vm"]
        assert len(cloud.deletes) == 2 and cloud.resources == {}
        assert out["teardown"]["confirmed_gone"] is True
        assert [r["event"] for r in iac.ledger_read()] == ["reserved", "settled"]
        settled = settled_only(out)
        # it was ACTIVE when found, so it is billed (never $0) and never claimed as confirmed zero
        assert settled["usage"] == "observed" and settled["reached_ready"] is True and settled["billed_s"] == iac.MIN_BILLED_S

    def test_timeout_with_foreign_resource_deletes_nothing_and_stays_unresolved(self, pricing, fake_clock):
        cloud = OwnedCloud(create=iac.Proc(124, "", "timeout"), resources=foreign_resources())
        out, _ = launch_with(pricing, cloud, fake_clock)
        assert cloud.deletes == []
        assert set(cloud.resources) == {"exp1-qr", "exp1"}
        assert [r["event"] for r in iac.ledger_read()] == ["reserved", "teardown_unconfirmed"]
        row = rows_of("teardown_unconfirmed", out["run_id"])[0]
        assert row["create_failure"] == "ambiguous" and row["armed"] is False
        assert [o["owner"] for o in row["ownership"]] == ["foreign", "foreign"]
        assert [r["run_id"] for r in iac.open_reservations(iac.ledger_read())] == [out["run_id"]]

    def test_timeout_with_nothing_visible_yet_stays_open_because_create_may_still_land(self, pricing, fake_clock):
        cloud = OwnedCloud(create=iac.Proc(124, "", "timeout"))
        out, _ = launch_with(pricing, cloud, fake_clock)
        assert cloud.deletes == []
        assert [r["event"] for r in iac.ledger_read()] == ["reserved", "teardown_unconfirmed"]
        assert out["teardown"]["confirmed_gone"] is True  # absent now, yet not proof the request was refused

    def test_auth_failure_deletes_nothing(self, pricing, fake_clock):
        cloud = OwnedCloud(create=iac.Proc(1, "", "UNAUTHENTICATED: auth expired"), resources=foreign_resources(),
                           describe_error="UNAUTHENTICATED: auth expired")
        out, _ = launch_with(pricing, cloud, fake_clock)
        assert out["create_failure"] == "auth" and cloud.deletes == []
        assert [r["event"] for r in iac.ledger_read()] == ["reserved", "teardown_unconfirmed"]
        assert set(cloud.resources) == {"exp1-qr", "exp1"}

    def test_definite_rejection_with_confirmed_absence_settles_zero(self, pricing, fake_clock):
        cloud = OwnedCloud(create=iac.Proc(1, "", "Quota 'TPUV6E' exceeded"))
        out, _ = launch_with(pricing, cloud, fake_clock)
        assert out["create_failure"] == "rejected" and out["teardown"]["confirmed_gone"] is True
        assert cloud.deletes == []
        assert [r["event"] for r in iac.ledger_read()] == ["reserved", "settled"]
        settled = settled_only(out)
        assert settled["usage"] == "confirmed_zero" and settled["actual_est_usd"] == 0.0 and settled["reached_ready"] is False

    def test_definite_rejection_with_foreign_resource_settles_zero_without_touching_it(self, pricing, fake_clock):
        cloud = OwnedCloud(create=iac.Proc(1, "", "INVALID_ARGUMENT: nope"), resources=foreign_resources())
        out, _ = launch_with(pricing, cloud, fake_clock)
        assert cloud.deletes == [] and set(cloud.resources) == {"exp1-qr", "exp1"}
        assert settled_only(out)["usage"] == "confirmed_zero"

    def test_rejection_yet_owned_resource_exists_is_deleted_and_not_called_zero(self, pricing, fake_clock):
        cloud = OwnedCloud(create=iac.Proc(1, "", "ERROR: operation failed after submit: INVALID_ARGUMENT"), lands=True)
        out, _ = launch_with(pricing, cloud, fake_clock)
        assert len(cloud.deletes) == 2 and cloud.resources == {}
        assert settled_only(out)["usage"] != "confirmed_zero"

    def test_rejection_with_unreadable_describe_stays_open(self, pricing, fake_clock):
        cloud = OwnedCloud(create=iac.Proc(1, "", "Quota exceeded"), describe_error="HTTPError 503 unavailable")
        out, _ = launch_with(pricing, cloud, fake_clock)
        assert cloud.deletes == [] and rows_of("settled") == []
        assert rows_of("teardown_unconfirmed", out["run_id"])[0]["create_failure"] == "rejected"

    def test_exception_during_create_is_ambiguous_and_never_deletes_foreign(self, pricing, fake_clock):
        cloud = OwnedCloud(resources=foreign_resources(), raise_on_create=KeyboardInterrupt())
        with pytest.raises(KeyboardInterrupt):
            launch_with(pricing, cloud, fake_clock)
        assert cloud.deletes == [] and set(cloud.resources) == {"exp1-qr", "exp1"}
        assert [r["event"] for r in iac.ledger_read()] == ["reserved", "teardown_unconfirmed"]

    def test_exception_during_create_cleans_up_owned_resource(self, pricing, fake_clock):
        class Landed(OwnedCloud):
            def __call__(self, args, timeout=300):
                if "create" in args:
                    self.provision(args)
                    self.calls.append(list(args))
                    raise KeyboardInterrupt()
                return super().__call__(args, timeout)

        cloud = Landed()
        with pytest.raises(KeyboardInterrupt):
            launch_with(pricing, cloud, fake_clock)
        assert len(cloud.deletes) == 2 and cloud.resources == {}
        assert [r["event"] for r in iac.ledger_read()] == ["reserved", "settled"]

    def test_accepted_create_then_watchdog_spawn_failure_still_cleans_up(self, pricing, fake_clock):
        cloud = OwnedCloud()

        def boom(argv, log):
            raise OSError("cannot spawn watchdog")

        with pytest.raises(OSError):
            launch_with(pricing, cloud, fake_clock, spawn=boom, wait=False)
        assert [delete_kind(c) for c in cloud.deletes] == ["qr", "vm"] and cloud.resources == {}
        assert [r["event"] for r in iac.ledger_read()] == ["reserved", "settled"]
        settled = rows_of("settled")[0]
        assert settled["reason"] == "launch_failed" and settled["usage"] == "unobserved" and settled["actual_est_usd"] == 0.0

    def test_accepted_create_with_failed_poll_cleans_up_by_name(self, pricing, fake_clock):
        cloud = OwnedCloud()

        class Failed(OwnedCloud):
            def __call__(self, args, timeout=300):
                res = super().__call__(args, timeout)
                if "describe" in args and "queued-resources" in args and res.rc == 0 and "--format=value(state.state)" in " ".join(args):
                    return iac.Proc(0, "FAILED", "")
                return res

        cloud = Failed()
        out, _ = launch_with(pricing, cloud, fake_clock)
        assert out["outcome"] == "failed" and len(cloud.deletes) == 2 and cloud.resources == {}
        assert settled_only(out)["usage"] == "unobserved"


# ---------------------------------------------------------------------------------------------------------------
# A2: bind an explicit run_id to the reservation's recorded identity before polling or any destructive teardown
# ---------------------------------------------------------------------------------------------------------------

ZONE = "us-south1-a"


def reserve_in(pricing, run_id, project="proj-a", name="exp1", qr=None, zone=ZONE):
    quote = iac.price_quote(pricing, "v6e-8", zone, 60)
    iac.ledger_reserve(quote, {"run_id": run_id, "node": name, "qr": qr if qr is not None else name + "-qr", "project": project}, now=NOW)


def owned_pair(name="exp1", qr=None):
    return {(qr or name + "-qr"): {"kind": "qr", "labels": {}, "state": "ACTIVE", "node": name},
            name: {"kind": "vm", "labels": {}, "state": "READY"}}


class TestRunIdBinding:
    def teardown(self, monkeypatch, cloud, *extra, name="exp1-qr", zone=ZONE, project="proj-a", queued=True):
        monkeypatch.setattr(iac, "run_gcloud", cloud)
        argv = ["teardown", "--project", project, "--zone", zone, "--name", name, "--json"] + (["--queued"] if queued else [])
        return iac.main(argv + list(extra))

    def assert_refused(self, code, cloud, capsys, reason):
        assert code == iac.EXIT_REFUSED
        assert "REFUSED[%s]" % reason in capsys.readouterr().err
        assert cloud.calls == [] and cloud.deletes == []

    def test_reservation_records_project_at_launch(self, pricing, fake_clock):
        cloud = OwnedCloud()
        out, plan = launch_with(pricing, cloud, fake_clock, wait=False)
        assert rows_of("reserved", out["run_id"])[0]["project"] == plan["project"]

    def test_matching_identity_tears_down_and_settles_exact_run(self, pricing, monkeypatch, capsys):
        reserve_in(pricing, "r-a")
        reserve_in(pricing, "r-b", name="other")
        cloud = OwnedCloud(resources=owned_pair())
        assert self.teardown(monkeypatch, cloud, "--run-id", "r-a") == iac.EXIT_OK
        assert [delete_kind(c) for c in cloud.deletes] == ["qr", "vm"] and cloud.resources == {}
        assert [r["run_id"] for r in rows_of("settled")] == ["r-a"]
        assert [r["run_id"] for r in iac.open_reservations(iac.ledger_read())] == ["r-b"]

    @pytest.mark.parametrize("kw,extra", [
        (dict(name="other", queued=False), []),                       # wrong node
        (dict(name="exp1-qr"), ["--node-id", "wrongnode"]),            # wrong node via --node-id
        (dict(name="wrong-qr", queued=True), ["--node-id", "exp1"]),   # wrong QR, right node
        (dict(zone="us-east1-d"), []),                                 # wrong zone
        (dict(project="proj-b"), []),                                  # wrong project
        (dict(name="exp1-qr", queued=False), []),                      # QR name passed as a VM
    ])
    def test_mismatched_identity_refuses_with_zero_cloud_calls(self, pricing, monkeypatch, capsys, kw, extra):
        reserve_in(pricing, "r-a")
        cloud = OwnedCloud(resources=owned_pair())
        code = self.teardown(monkeypatch, cloud, "--run-id", "r-a", *extra, **kw)
        self.assert_refused(code, cloud, capsys, "run_mismatch")
        assert set(cloud.resources) == {"exp1", "exp1-qr"}
        assert [r["event"] for r in iac.ledger_read()] == ["reserved"]

    def test_reused_names_cannot_cross_runs(self, pricing, monkeypatch, capsys):
        reserve_in(pricing, "r-old")
        iac.ledger_settle("exp1", "teardown", run_id="r-old", now=NOW)
        reserve_in(pricing, "r-new", qr="exp1-v2-qr")
        cloud = OwnedCloud(resources=owned_pair(qr="exp1-qr"))
        # the old run is settled; the new run reuses the node name but owns a different QR
        self.assert_refused(self.teardown(monkeypatch, cloud, "--run-id", "r-old"), cloud, capsys, "run_settled")
        self.assert_refused(self.teardown(monkeypatch, cloud, "--run-id", "r-new"), cloud, capsys, "run_mismatch")
        assert [r["event"] for r in iac.ledger_read()] == ["reserved", "settled", "reserved"]

    def test_settled_and_unknown_ids_refuse_with_zero_cloud_calls(self, pricing, monkeypatch, capsys):
        reserve_in(pricing, "r-a")
        iac.ledger_settle("exp1", "teardown", run_id="r-a", now=NOW)
        cloud = OwnedCloud(resources=owned_pair())
        self.assert_refused(self.teardown(monkeypatch, cloud, "--run-id", "r-a"), cloud, capsys, "run_settled")
        self.assert_refused(self.teardown(monkeypatch, cloud, "--run-id", "ghost"), cloud, capsys, "unknown_run_id")
        assert len(rows_of("settled")) == 1

    def test_unknown_id_with_empty_ledger_refuses(self, monkeypatch, capsys):
        cloud = OwnedCloud(resources=owned_pair())
        self.assert_refused(self.teardown(monkeypatch, cloud, "--run-id", "ghost"), cloud, capsys, "unknown_run_id")

    def test_duplicate_reservations_for_one_id_are_ambiguous(self, pricing, monkeypatch, capsys):
        reserve_in(pricing, "r-a")
        reserve_in(pricing, "r-a")
        cloud = OwnedCloud(resources=owned_pair())
        self.assert_refused(self.teardown(monkeypatch, cloud, "--run-id", "r-a"), cloud, capsys, "ambiguous_run_id")

    def test_prefix_with_run_id_is_refused(self, pricing, monkeypatch, capsys):
        reserve_in(pricing, "r-a")
        cloud = OwnedCloud(resources=owned_pair())
        monkeypatch.setattr(iac, "run_gcloud", cloud)
        code = iac.main(["teardown", "--project", "proj-a", "--zone", ZONE, "--prefix", "exp1", "--yes", "--run-id", "r-a"])
        self.assert_refused(code, cloud, capsys, "bad_args")

    def test_dry_run_validates_run_id_without_cloud_calls(self, pricing, monkeypatch, capsys):
        reserve_in(pricing, "r-a")
        cloud = OwnedCloud()
        self.assert_refused(self.teardown(monkeypatch, cloud, "--run-id", "r-a", "--dry-run", name="wrong-qr"), cloud, capsys, "run_mismatch")
        assert self.teardown(monkeypatch, cloud, "--run-id", "r-a", "--dry-run", project="") is not None
        capsys.readouterr()
        monkeypatch.delenv("GCP_PROJECT_ID", raising=False)
        assert self.teardown(monkeypatch, cloud, "--run-id", "r-a", "--dry-run", "--node-id", "exp1") == iac.EXIT_OK
        assert cloud.calls == []

    def test_without_run_id_teardown_keeps_name_based_settlement(self, pricing, monkeypatch, capsys):
        reserve_in(pricing, "r-a")
        cloud = OwnedCloud(resources=owned_pair())
        assert self.teardown(monkeypatch, cloud) == iac.EXIT_OK
        assert [r["run_id"] for r in rows_of("settled")] == ["r-a"]

    def test_legacy_reservation_without_project_still_binds_on_names_and_zone(self, pricing, monkeypatch, capsys):
        reserve_run(pricing, "r-legacy")  # no project recorded
        assert "project" not in rows_of("reserved")[0] or rows_of("reserved")[0]["project"] is None
        cloud = OwnedCloud(resources=owned_pair())
        assert self.teardown(monkeypatch, cloud, "--run-id", "r-legacy", project="anything") == iac.EXIT_OK
        reserve_run(pricing, "r-legacy2")
        self.assert_refused(self.teardown(monkeypatch, cloud, "--run-id", "r-legacy2", zone="us-east1-d"), OwnedCloud(), capsys, "run_mismatch")

    def test_concurrent_settlement_after_bind_does_not_double_settle(self, pricing, monkeypatch, capsys):
        reserve_in(pricing, "r-a")

        class Racing(OwnedCloud):
            def __call__(self, args, timeout=300):
                res = super().__call__(args, timeout)
                if "delete" in args and "queued-resources" in args:
                    iac.ledger_settle("exp1", "watchdog_deleted", run_id="r-a", now=NOW + dt.timedelta(minutes=1))
                return res

        cloud = Racing(resources=owned_pair())
        assert self.teardown(monkeypatch, cloud, "--run-id", "r-a") == iac.EXIT_OK
        settled = rows_of("settled", "r-a")
        assert len(settled) == 1 and settled[0]["reason"] == "watchdog_deleted"

    # --- poll ---

    def poll(self, monkeypatch, cloud, *extra, name="exp1-qr", zone=ZONE, project="proj-a"):
        monkeypatch.setattr(iac, "run_gcloud", cloud)
        return iac.main(["poll", "--project", project, "--zone", zone, "--name", name, "--timeout-min", "1", "--interval-s", "0", "--json"] + list(extra))

    @pytest.mark.parametrize("kw", [dict(name="other-qr"), dict(zone="us-east1-d"), dict(project="proj-b")])
    def test_poll_mismatch_refuses_before_any_cloud_call(self, pricing, monkeypatch, capsys, kw):
        reserve_in(pricing, "r-a")
        cloud = OwnedCloud(resources=owned_pair())
        self.assert_refused(self.poll(monkeypatch, cloud, "--run-id", "r-a", **kw), cloud, capsys, "run_mismatch")
        assert rows_of("ready") == []

    def test_poll_settled_or_unknown_run_id_refuses_before_any_cloud_call(self, pricing, monkeypatch, capsys):
        reserve_in(pricing, "r-a")
        iac.ledger_settle("exp1", "teardown", run_id="r-a", now=NOW)
        cloud = OwnedCloud(resources=owned_pair())
        self.assert_refused(self.poll(monkeypatch, cloud, "--run-id", "r-a"), cloud, capsys, "run_settled")
        self.assert_refused(self.poll(monkeypatch, cloud, "--run-id", "ghost"), cloud, capsys, "unknown_run_id")

    def test_poll_matching_identity_records_readiness_once(self, pricing, monkeypatch, capsys):
        reserve_in(pricing, "r-a")
        reserve_in(pricing, "r-b")  # same names, newer: an explicit id must still pick r-a
        cloud = OwnedCloud(resources=owned_pair())
        assert self.poll(monkeypatch, cloud, "--run-id", "r-a") == iac.EXIT_OK
        assert self.poll(monkeypatch, cloud, "--run-id", "r-a", "--vm", name="exp1") == iac.EXIT_OK  # node name binds too
        assert [r["run_id"] for r in rows_of("ready")] == ["r-a"]

    def test_poll_racing_settlement_never_records_ready_after_settle(self, pricing, monkeypatch, capsys):
        reserve_in(pricing, "r-a")

        class Racing(OwnedCloud):
            def __call__(self, args, timeout=300):
                res = super().__call__(args, timeout)
                if "describe" in args:
                    iac.ledger_settle("exp1", "watchdog_deleted", run_id="r-a", now=NOW + dt.timedelta(minutes=1))
                return res

        assert self.poll(monkeypatch, Racing(resources=owned_pair()), "--run-id", "r-a") == iac.EXIT_OK
        assert json.loads(capsys.readouterr().out)["ledger_recorded"] is False
        assert rows_of("ready") == [] and len(rows_of("settled", "r-a")) == 1

    def test_poll_without_run_id_keeps_name_based_lookup(self, pricing, monkeypatch, capsys):
        reserve_in(pricing, "r-a")
        assert self.poll(monkeypatch, OwnedCloud(resources=owned_pair())) == iac.EXIT_OK
        assert [r["run_id"] for r in rows_of("ready")] == ["r-a"]


class TestLedgerLocking:
    def test_mark_ready_idempotent_and_ignores_settled_or_unknown(self, pricing):
        reserve_run(pricing, "r-exp1")
        assert iac.ledger_mark_ready("r-exp1", now=NOW, source="poll", observed_state="ACTIVE") is True
        assert iac.ledger_mark_ready("r-exp1", now=NOW + dt.timedelta(minutes=1)) is False
        assert iac.ledger_mark_ready("ghost", now=NOW) is False
        assert iac.ledger_mark_ready(name="nobody", now=NOW) is False
        assert iac.ledger_mark_ready(now=NOW) is False
        iac.ledger_settle("exp1", "teardown", run_id="r-exp1", now=NOW + dt.timedelta(minutes=5))
        assert iac.ledger_mark_ready("r-exp1", now=NOW + dt.timedelta(minutes=9)) is False
        assert len(rows_of("ready")) == 1
        assert rows_of("ready")[0]["ts"] == iac.iso(NOW)

    def test_mark_ready_by_name_matches_node_or_qr(self, pricing):
        reserve_run(pricing, "r-exp1")
        assert iac.ledger_mark_ready(name="exp1-qr", now=NOW) is True

    def test_concurrent_ready_and_settle_write_each_row_once(self, pricing):
        runs = ["r%02d" % i for i in range(12)]
        for rid in runs:
            reserve_run(pricing, rid, name="n" + rid)
        script = (
            "import importlib.util, sys\n"
            "s = importlib.util.spec_from_file_location('m', %r)\n"
            "m = importlib.util.module_from_spec(s); sys.modules['m'] = m; s.loader.exec_module(m)\n"
            "won = 0\n"
            "for rid in sys.argv[1:]:\n"
            "    m.ledger_mark_ready(rid, source='proc')\n"
            "    if m.ledger_settle('n' + rid, 'race', run_id=rid) is not None:\n"
            "        won += 1\n"
            "print(won)\n" % str(TOOL)
        )
        procs = [subprocess.Popen([sys.executable, "-c", script] + runs, stdout=subprocess.PIPE, text=True, env=dict(os.environ))
                 for _ in range(5)]
        won = 0
        for proc in procs:
            out, _ = proc.communicate(timeout=120)
            assert proc.returncode == 0
            won += int(out.strip())
        assert won == len(runs)
        for rid in runs:
            assert len(rows_of("ready", rid)) <= 1
            assert len(rows_of("settled", rid)) == 1
        assert iac.open_reservations(iac.ledger_read()) == []

    def test_settle_usage_labels(self, pricing):
        reserve_run(pricing, "r-a", name="a")
        reserve_run(pricing, "r-b", name="b")
        reserve_run(pricing, "r-c", name="c")
        assert iac.ledger_settle("a", "x", run_id="r-a", now=NOW, confirmed_zero=True)["usage"] == "confirmed_zero"
        assert iac.ledger_settle("b", "x", run_id="r-b", now=NOW)["usage"] == "unobserved"
        assert iac.ledger_settle("c", "x", run_id="r-c", now=NOW, ran_s=30)["usage"] == "observed"


class TestShellLibAsyncSemantics:
    def test_poll_wrapper_forwards_run_id(self):
        body = 'tpu_iac() { echo "$@"; }; tpu_qr_poll us-south1-a exp1-qr 5 rid1'
        out = subprocess.run(["bash", "-c", "source %s; %s" % (LIB, body)], capture_output=True, text=True,
                             env=dict(os.environ, GCP_PROJECT_ID="p"), timeout=60)
        assert out.returncode == 0, out.stderr
        assert "--name exp1-qr" in out.stdout and "--run-id rid1" in out.stdout

    def test_poll_wrapper_without_run_id_is_unchanged(self):
        body = 'tpu_iac() { echo "$@"; }; tpu_qr_poll us-south1-a exp1-qr'
        out = subprocess.run(["bash", "-c", "source %s; %s" % (LIB, body)], capture_output=True, text=True,
                             env=dict(os.environ, GCP_PROJECT_ID="p"), timeout=60)
        assert "--timeout-min 35" in out.stdout and "--run-id" not in out.stdout

    def test_qr_create_is_documented_as_submission_only(self):
        text = LIB.read_text()
        assert "SUBMIT ONLY" in text and "SUBMITTED" in text and "tpu_qr_poll" in text


class TestRefreshPricing:
    def catalog(self, pricing, bump=None):
        skus = []
        for family, regions in pricing["rates"].items():
            for region, rec in regions.items():
                for market in ("spot", "ondemand"):
                    price = Decimal(rec[market])
                    if bump and (family, region, market) == bump[0]:
                        price = bump[1]
                    units = int(price)
                    nanos = int((price - units) * Decimal(10 ** 9))
                    skus.append({"skuId": rec[market + "_sku"], "pricingInfo": [{
                        "effectiveTime": "2026-12-16T00:00:00Z",
                        "pricingExpression": {"tieredRates": [{"unitPrice": {"currencyCode": "USD", "units": str(units), "nanos": nanos}}]}}]})
        return skus

    def fetcher(self, skus, pages=1):
        urls = []

        def fetch(url, token):
            urls.append((url, token))
            idx = len(urls) - 1
            chunk = skus[idx::pages] if pages > 1 else skus
            body = {"skus": chunk}
            if idx + 1 < pages:
                body["nextPageToken"] = "p%d" % (idx + 1)
            return body

        fetch.urls = urls
        return fetch

    def test_no_change_roundtrip(self, pricing, tmp_path):
        out = tmp_path / "p.json"
        f = self.fetcher(self.catalog(pricing))
        result = iac.refresh_pricing(out_path=out, fetcher=f, token_fn=lambda: "tok")
        assert result["changes"] == []
        assert "6F81-5844-456A" in f.urls[0][0]
        assert f.urls[0][1] == "tok"
        refreshed = json.loads(out.read_text())
        assert refreshed["rates"]["v6e"]["us-south1"]["spot"] == float(pricing["rates"]["v6e"]["us-south1"]["spot"])
        assert refreshed["credit_expiry"] is None
        for rates in refreshed["rates"].values():
            for region in FORBIDDEN_REGIONS:
                assert rates[region]["status"] == "forbidden"

    def test_detects_and_writes_change(self, pricing, tmp_path):
        out = tmp_path / "p.json"
        skus = self.catalog(pricing, bump=(("v6e", "us-south1", "spot"), Decimal("0.5")))
        result = iac.refresh_pricing(out_path=out, fetcher=self.fetcher(skus), token_fn=lambda: "t")
        assert result["changes"][0]["new"] == 0.5
        assert json.loads(out.read_text())["rates"]["v6e"]["us-south1"]["spot"] == 0.5
        assert result["effective_time"] == "2026-12-16T00:00:00Z"

    def test_pagination(self, pricing, tmp_path):
        f = self.fetcher(self.catalog(pricing), pages=3)
        iac.refresh_pricing(out_path=tmp_path / "p.json", fetcher=f, token_fn=lambda: "t")
        assert len(f.urls) == 3
        assert "pageToken=p1" in f.urls[1][0]

    def test_missing_sku_writes_nothing(self, pricing, tmp_path):
        out = tmp_path / "p.json"
        skus = self.catalog(pricing)[1:]
        with pytest.raises(iac.Refusal) as exc:
            iac.refresh_pricing(out_path=out, fetcher=self.fetcher(skus), token_fn=lambda: "t")
        assert exc.value.reason == "sku_missing"
        assert not out.exists()

    def test_allow_missing(self, pricing, tmp_path):
        out = tmp_path / "p.json"
        iac.refresh_pricing(out_path=out, fetcher=self.fetcher(self.catalog(pricing)[1:]), token_fn=lambda: "t", allow_missing=True)
        assert out.exists()

    def test_atomic_write_leaves_no_temp_files(self, pricing, tmp_path):
        iac.refresh_pricing(out_path=tmp_path / "p.json", fetcher=self.fetcher(self.catalog(pricing)), token_fn=lambda: "t")
        assert [p.name for p in tmp_path.iterdir() if p.name.startswith("p.json.")] == []

    def test_fetch_failure_leaves_target_untouched(self, pricing, tmp_path):
        out = tmp_path / "p.json"
        out.write_text("{}")

        def bad(url, token):
            raise OSError("network")

        with pytest.raises(OSError):
            iac.refresh_pricing(out_path=out, fetcher=bad, token_fn=lambda: "t")
        assert out.read_text() == "{}"

    def test_token_from_gcloud(self):
        gc = FakeGcloud([(has("print-access-token"), iac.Proc(0, "abc\n", ""))])
        assert iac.gcloud_token(gc) == "abc"
        assert gc.calls[0] == ["auth", "print-access-token"]

    def test_token_failure(self):
        gc = FakeGcloud([(has("print-access-token"), iac.Proc(1, "", "no creds"))])
        with pytest.raises(iac.Refusal):
            iac.gcloud_token(gc)


class TestAuditLive:
    NODE_OK = {"name": "projects/p/locations/us-south1-a/nodes/good", "state": "READY", "acceleratorType": "v6e-8",
               "schedulingConfig": {"spot": True}, "labels": {"ttl-min": "60"},
               "networkEndpoints": [{"ipAddress": "10.0.0.2"}]}
    NODE_BAD = {"name": "projects/p/locations/us-east5-a/nodes/bad", "state": "READY", "acceleratorType": "v6e-8",
                "schedulingConfig": {}, "labels": {},
                "networkEndpoints": [{"ipAddress": "10.0.0.3", "accessConfig": {"externalIp": "34.1.2.3"}}]}

    def gc(self):
        def lister(args):
            return "tpu-vm" in args and "list" in args

        def responder(args, timeout=300):
            zone = [a for a in args if a.startswith("--zone=")][0]
            self.seen.append(args)
            if "tpu-vm" in args and zone == "--zone=us-south1-a":
                return iac.Proc(0, json.dumps([self.NODE_OK]), "")
            if "tpu-vm" in args and zone == "--zone=us-east5-a":
                return iac.Proc(0, json.dumps([self.NODE_BAD]), "")
            if "queued-resources" in args and zone == "--zone=us-south1-a":
                return iac.Proc(0, json.dumps([{"name": "projects/p/locations/z/queuedResources/q1", "state": {"state": "WAITING_FOR_RESOURCES"}}]), "")
            return iac.Proc(0, "[]", "")

        self.seen = []
        return responder

    def test_report(self, pricing):
        report = iac.audit_live("p", pricing, ["us-south1-a", "us-east5-a"], self.gc())
        names = {n["name"]: n for n in report["nodes"]}
        assert names["good"]["live_usd_hr"] > 0
        assert names["good"]["trap"] is False
        assert names["bad"]["trap"] is True and names["bad"]["ext_ip"] is True
        kinds = {(v["kind"], v["name"]) for v in report["violations"]}
        assert ("trap_region", "bad") in kinds and ("ext_ip", "bad") in kinds
        assert ("missing_ttl_label", "bad") in kinds and ("not_spot", "bad") in kinds
        assert not any(v["name"] == "good" for v in report["violations"])
        assert report["queued_resources"][0]["name"] == "q1"

    def qr_report(self, pricing, zone, qr):
        def gc(args, timeout=300):
            if "queued-resources" in args:
                return iac.Proc(0, json.dumps([qr]), "")
            return iac.Proc(0, "[]", "")
        return iac.audit_live("p", pricing, [zone], gc)

    @staticmethod
    def qr(spot=True, ttl="30", acc="v6e-8", ext=False, state="WAITING_FOR_RESOURCES"):
        node = {"acceleratorType": acc, "labels": {"ttl-min": ttl} if ttl else {}, "networkConfig": {"enableExternalIps": ext}}
        item = {"name": "projects/p/locations/z/queuedResources/qq", "state": {"state": state}, "tpu": {"nodeSpec": [{"node": node}]}}
        if spot:
            item["spot"] = {}
        return item

    def test_qr_compliant_no_violations(self, pricing):
        report = self.qr_report(pricing, "us-south1-a", self.qr())
        assert report["violations"] == [] and report["unknown"] == []
        assert report["totals"]["live_usd_hr"] == 0.0

    def test_qr_missing_spot_and_ttl_in_trap_zone(self, pricing):
        report = self.qr_report(pricing, "us-east5-a", self.qr(spot=False, ttl=None, ext=True, acc="v5litepod-8"))
        kinds = {v["kind"] for v in report["violations"] if v["name"] == "qq"}
        assert {"missing_ttl_label", "not_spot", "ext_ip"} <= kinds
        assert report["totals"]["live_usd_hr"] == 0.0

    def test_qr_trap_zone_flagged(self, pricing):
        report = self.qr_report(pricing, "us-east5-a", self.qr())
        assert ("trap_region", "qq") in {(v["kind"], v["name"]) for v in report["violations"]}

    def test_qr_malformed_reported_as_unknown(self, pricing):
        bad = {"name": "projects/p/locations/z/queuedResources/qq", "state": {"state": "WAITING_FOR_RESOURCES"}}
        report = self.qr_report(pricing, "us-south1-a", bad)
        assert [u["name"] for u in report["unknown"]] == ["qq"]
        assert report["violations"] == []

    def test_qr_active_not_added_to_live_totals(self, pricing):
        report = self.qr_report(pricing, "us-south1-a", self.qr(state="ACTIVE"))
        assert report["totals"]["live_usd_hr"] == 0.0

    def test_live_vs_optimal(self, pricing):
        report = iac.audit_live("p", pricing, ["us-south1-a", "us-east5-a"], self.gc())
        bad = [n for n in report["nodes"] if n["name"] == "bad"][0]
        assert bad["live_usd_hr"] > bad["optimal_usd_hr"] > 0
        assert report["totals"]["excess_usd_hr"] > 0

    def test_read_only(self, pricing):
        gc = self.gc()
        iac.audit_live("p", pricing, ["us-south1-a"], gc)
        assert self.seen
        assert all("list" in a for a in self.seen)
        assert not any(w in a for a in self.seen for w in ("delete", "create", "stop"))

    def test_list_error_reported_not_swallowed(self, pricing):
        gc = FakeGcloud([(has("list"), iac.Proc(1, "", "PERMISSION_DENIED"))])
        report = iac.audit_live("p", pricing, ["us-south1-a"], gc)
        assert report["errors"] and report["nodes"] == []

    def test_preempted_not_billed(self, pricing):
        node = dict(self.NODE_OK, state="PREEMPTED", name="x/y/z/p")
        gc = FakeGcloud([(has("tpu-vm", "list"), iac.Proc(0, json.dumps([node]), ""))])
        report = iac.audit_live("p", pricing, ["us-south1-a"], gc)
        assert report["nodes"][0]["live_usd_hr"] == 0.0
        assert report["nodes"][0]["state"] == "PREEMPTED"

    def test_cli_needs_project(self):
        out = run_cli("audit-live")
        assert out.returncode == iac.EXIT_REFUSED

    def test_default_audit_zones_include_us_central1_b(self, pricing):
        zones = pricing["audit_zones"]
        assert "us-central1-b" in zones
        assert len(zones) == len(set(zones))
        assert zones[0] == "us-central1-b"

    def test_audit_zone_addition_leaves_placement_untouched(self, pricing):
        # audit coverage only: the global placement ladder must not gain us-central1-b
        assert "us-central1-b" not in pricing["zones"]
        assert [e["zone"] for e in iac.build_ladder(pricing, "v6e-8")] == ["us-south1-a", "us-east1-d", "us-central1-a", "us-west1-c"]

    def test_default_audit_detects_us_central1_b_resources_list_only(self, pricing, monkeypatch, capsys):
        seen = []
        base = "projects/p/locations/us-central1-b/"

        def node(name, state):
            return {"name": base + "nodes/" + name, "state": state, "acceleratorType": "v6e-1",
                    "schedulingConfig": {"spot": True}, "labels": {"ttl-min": "30"}, "networkEndpoints": []}

        def queued(name, state):
            return dict(self.qr(state=state, acc="v6e-1"), name=base + "queuedResources/" + name)

        def fake(args, timeout=300):
            seen.append(list(args))
            if "--zone=us-central1-b" not in args:
                return iac.Proc(0, "[]", "")
            if "tpu-vm" in args:
                return iac.Proc(0, json.dumps([node("creating", "CREATING"), node("ready", "READY")]), "")
            return iac.Proc(0, json.dumps([queued("waiting", "WAITING_FOR_RESOURCES"), queued("suspended", "SUSPENDED")]), "")

        monkeypatch.setattr(iac, "run_gcloud", fake)
        assert iac.main(["audit-live", "--project", "p", "--json"]) == iac.EXIT_OK
        report = json.loads(capsys.readouterr().out)
        assert sorted((n["name"], n["zone"], n["state"]) for n in report["nodes"]) == [
            ("creating", "us-central1-b", "CREATING"), ("ready", "us-central1-b", "READY")]
        assert sorted((q["name"], q["zone"], q["state"]) for q in report["queued_resources"]) == [
            ("suspended", "us-central1-b", "SUSPENDED"), ("waiting", "us-central1-b", "WAITING_FOR_RESOURCES")]
        assert report["violations"] == [] and report["errors"] == {} and report["unknown"] == []
        assert report["totals"]["live_usd_hr"] > 0
        # list-only: exactly one VM list and one QR list per default audit zone, no double counting
        assert len(seen) == 2 * len(pricing["audit_zones"])
        assert all("list" in a for a in seen)
        assert not any(w in a for a in seen for w in ("delete", "create", "stop", "start", "update"))
        assert sum(1 for a in seen if "--zone=us-central1-b" in a) == 2


    # ---- residual SUSPENDED/PREEMPTED QR diagnostic (read-only; never a violation, never a delete) ----
    @staticmethod
    def rqr(name, state, node_id=None, labels=True, acc="v6e-8"):
        node = {"acceleratorType": acc, "labels": {"ttl-min": "30"} if labels else {}, "networkConfig": {"enableExternalIps": False}}
        spec = {"node": node}
        if node_id:
            spec["nodeId"] = node_id
        return {"name": "projects/p/locations/z/queuedResources/" + name, "state": {"state": state}, "spot": {},
                "tpu": {"nodeSpec": [spec]}}

    @staticmethod
    def rvm(name, state="READY"):
        return {"name": "projects/p/locations/z/nodes/" + name, "state": state, "acceleratorType": "v6e-8",
                "schedulingConfig": {"spot": True}, "labels": {"ttl-min": "30"}, "networkEndpoints": []}

    def residual(self, pricing, qrs, vms=None, vm_rc=0, zones=("us-south1-a",), vm_out=None):
        seen = []

        def gc(args, timeout=300):
            seen.append(list(args))
            if "tpu-vm" in args:
                if vm_rc != 0:
                    return iac.Proc(vm_rc, "", "PERMISSION_DENIED")
                return iac.Proc(0, vm_out if vm_out is not None else json.dumps(vms or []), "")
            return iac.Proc(0, json.dumps(qrs), "")

        report = iac.audit_live("p", pricing, list(zones), gc)
        assert all("list" in a for a in seen) and not any(w in a for a in seen for w in ("delete", "create", "stop", "update"))
        return report

    def test_residual_four_suspended_idea4_qrs_with_confirmed_absent_vms(self, pricing):
        qrs = [self.rqr("idea4-%d-qr" % i, "SUSPENDED", node_id="idea4-%d" % i) for i in range(4)]
        report = self.residual(pricing, qrs, vms=[])
        res = report["residual_qrs"]
        assert [r["name"] for r in res] == ["idea4-%d-qr" % i for i in range(4)]  # input order preserved
        assert {r["paired_vm_status"] for r in res} == {"absent_confirmed"}
        assert {r["state"] for r in res} == {"SUSPENDED"} and all(r["paired_vm"] == "idea4-%d" % i for i, r in enumerate(res))
        assert report["errors"] == {} and report["violations"] == [] and report["unknown"] == []
        assert report["totals"]["live_usd_hr"] == 0.0
        assert [q["name"] for q in report["queued_resources"]] == [r["name"] for r in res]

    def test_residual_preempted_qr_with_absent_vm(self, pricing):
        report = self.residual(pricing, [self.rqr("p1-qr", "PREEMPTED", node_id="p1")], vms=[self.rvm("other")])
        assert [(r["state"], r["paired_vm_status"], r["paired_vm"]) for r in report["residual_qrs"]] == [("PREEMPTED", "absent_confirmed", "p1")]

    def test_residual_paired_vm_present_is_not_called_absent(self, pricing):
        qrs = [self.rqr("a-qr", "SUSPENDED", node_id="a"), self.rqr("b-qr", "PREEMPTED")]
        report = self.residual(pricing, qrs, vms=[self.rvm("a", "READY"), self.rvm("b", "PREEMPTED")])
        got = {r["name"]: (r["paired_vm_status"], r["paired_vm_state"]) for r in report["residual_qrs"]}
        assert got == {"a-qr": ("present", "READY"), "b-qr": ("present", "PREEMPTED")}  # b paired via the -qr naming
        assert [n["name"] for n in report["nodes"]] == ["a", "b"]

    def test_residual_normal_qr_states_stay_clean(self, pricing):
        qrs = [self.rqr("q%d-qr" % i, st, node_id="q%d" % i) for i, st in
               enumerate(("WAITING_FOR_RESOURCES", "ACCEPTED", "PROVISIONING", "ACTIVE"))]
        report = self.residual(pricing, qrs, vms=[])
        assert report["residual_qrs"] == []
        assert len(report["queued_resources"]) == 4 and report["violations"] == [] and report["unknown"] == []

    def test_residual_without_labels_still_diagnosed_and_violation_unchanged(self, pricing):
        report = self.residual(pricing, [self.rqr("nolabel-qr", "SUSPENDED", node_id="nolabel", labels=False)], vms=[])
        assert [r["paired_vm_status"] for r in report["residual_qrs"]] == ["absent_confirmed"]
        assert [(v["kind"], v["name"]) for v in report["violations"]] == [("missing_ttl_label", "nolabel-qr")]  # pre-existing policy, not residue

    def test_residual_failed_vm_inventory_is_unknown_never_absent(self, pricing):
        report = self.residual(pricing, [self.rqr("x-qr", "SUSPENDED", node_id="x")], vm_rc=1)
        assert [r["paired_vm_status"] for r in report["residual_qrs"]] == ["unknown"]
        assert "us-south1-a:vm" in report["errors"]
        assert "NOT confirmed" in report["residual_qrs"][0]["diagnosis"]

    def test_residual_unparseable_vm_inventory_is_unknown(self, pricing):
        report = self.residual(pricing, [self.rqr("x-qr", "PREEMPTED", node_id="x")], vm_out="not json")
        assert [r["paired_vm_status"] for r in report["residual_qrs"]] == ["unknown"]
        assert report["errors"]["us-south1-a:vm"] == "unparseable list output"

    # A VM list that "succeeded" (rc 0) but is blank / not a list / has non-object or nameless entries is NOT a valid
    # inventory: it must never confirm absence and never raise. Only a well-formed list (incl. a real `[]`) may.
    BAD_VM_OUTPUTS = [("blank", ""), ("whitespace", "  \n"), ("empty-object", "{}"), ("null", "null"),
                      ("list-of-empty-object", "[{}]"), ("string-entry", '["x"]'), ("int-entry", "[123]"),
                      ("nameless-entry", '[{"state": "READY"}]'), ("blank-name", '[{"name": ""}]'),
                      ("mixed-entries", json.dumps([{"name": "a"}, "x"])), ("scalar", "7"), ("malformed", "[{")]

    @pytest.mark.parametrize("label,vm_out", BAD_VM_OUTPUTS, ids=[b[0] for b in BAD_VM_OUTPUTS])
    def test_residual_invalid_vm_inventory_is_unknown_never_absent(self, pricing, label, vm_out):
        report = self.residual(pricing, [self.rqr("x-qr", "SUSPENDED", node_id="x")], vm_out=vm_out)
        assert [r["paired_vm_status"] for r in report["residual_qrs"]] == ["unknown"]
        assert "NOT confirmed" in report["residual_qrs"][0]["diagnosis"]
        assert "us-south1-a:vm" in report["errors"] and report["errors"]["us-south1-a:vm"]
        assert report["nodes"] == []

    @pytest.mark.parametrize("label,qr_out", BAD_VM_OUTPUTS, ids=[b[0] for b in BAD_VM_OUTPUTS])
    def test_invalid_qr_list_is_reported_not_raised(self, pricing, label, qr_out):
        def gc(args, timeout=300):
            return iac.Proc(0, qr_out if "queued-resources" in args else "[]", "")

        report = iac.audit_live("p", pricing, ["us-south1-a"], gc)
        assert "us-south1-a:qr" in report["errors"] and report["queued_resources"] == [] and report["residual_qrs"] == []

    def test_residual_valid_empty_vm_list_still_confirms_absence(self, pricing):
        report = self.residual(pricing, [self.rqr("x-qr", "SUSPENDED", node_id="x")], vm_out="[]")
        assert [r["paired_vm_status"] for r in report["residual_qrs"]] == ["absent_confirmed"]
        assert report["errors"] == {}

    def test_residual_invalid_inventory_in_one_zone_does_not_taint_another(self, pricing):
        def gc(args, timeout=300):
            zone = [a for a in args if a.startswith("--zone=")][0]
            if "tpu-vm" in args:
                return iac.Proc(0, "[]" if zone == "--zone=us-south1-a" else "{}", "")
            return iac.Proc(0, json.dumps([self.rqr("z-qr", "SUSPENDED", node_id="z")]), "")

        report = iac.audit_live("p", pricing, ["us-south1-a", "us-east1-d"], gc)
        assert [(r["zone"], r["paired_vm_status"]) for r in report["residual_qrs"]] == [
            ("us-south1-a", "absent_confirmed"), ("us-east1-d", "unknown")]

    def test_residual_inventory_is_per_zone(self, pricing):
        def gc(args, timeout=300):
            zone = [a for a in args if a.startswith("--zone=")][0]
            if "tpu-vm" in args:
                return iac.Proc(0, "[]", "") if zone == "--zone=us-south1-a" else iac.Proc(1, "", "boom")
            return iac.Proc(0, json.dumps([self.rqr("z-qr", "SUSPENDED", node_id="z")]), "")

        report = iac.audit_live("p", pricing, ["us-south1-a", "us-east1-d"], gc)
        assert [(r["zone"], r["paired_vm_status"]) for r in report["residual_qrs"]] == [
            ("us-south1-a", "absent_confirmed"), ("us-east1-d", "unknown")]

    def test_residual_vm_of_same_name_in_other_zone_does_not_count(self, pricing):
        def gc(args, timeout=300):
            zone = [a for a in args if a.startswith("--zone=")][0]
            if "tpu-vm" in args:
                return iac.Proc(0, json.dumps([self.rvm("z")] if zone == "--zone=us-east1-d" else []), "")
            return iac.Proc(0, json.dumps([self.rqr("z-qr", "SUSPENDED", node_id="z")]) if zone == "--zone=us-south1-a" else "[]", "")

        report = iac.audit_live("p", pricing, ["us-south1-a", "us-east1-d"], gc)
        assert [(r["zone"], r["paired_vm_status"]) for r in report["residual_qrs"]] == [("us-south1-a", "absent_confirmed")]

    def test_residual_missing_pricing_entry_does_not_hide_or_crash(self, pricing):
        report = self.residual(pricing, [self.rqr("odd-qr", "SUSPENDED", node_id="odd", acc="v99-8")], vms=[])
        assert [r["paired_vm_status"] for r in report["residual_qrs"]] == ["absent_confirmed"]
        assert [u["kind"] for u in report["unknown"]] == ["unreadable_qr"]
        assert report["totals"] == {"live_usd_hr": 0.0, "optimal_usd_hr": 0.0, "excess_usd_hr": 0.0}

    def test_residual_unreadable_qr_without_spec_or_dash_qr_suffix_is_unknown(self, pricing):
        bare = {"name": "projects/p/locations/z/queuedResources/weird", "state": {"state": "SUSPENDED"}}
        report = self.residual(pricing, [bare], vms=[])
        assert [(r["paired_vm"], r["paired_vm_status"]) for r in report["residual_qrs"]] == [(None, "unknown")]

    def test_residual_preserves_existing_report_shape_and_rates(self, pricing):
        base = iac.audit_live("p", pricing, ["us-south1-a", "us-east5-a"], self.gc())
        assert base["residual_qrs"] == []
        assert list(base)[:6] == ["nodes", "queued_resources", "violations", "errors", "unknown", "residual_qrs"]
        assert base["totals"]["live_usd_hr"] > 0 and base["totals"]["excess_usd_hr"] > 0
        assert base["queued_resources"][0]["live_usd_hr"] == 0.0 and "labels" in base["queued_resources"][0]

    def test_residual_cli_text_and_json_never_fail_on_violation_flag(self, pricing, monkeypatch, capsys):
        def fake(args, timeout=300):
            if "tpu-vm" in args:
                return iac.Proc(0, "[]", "")
            return iac.Proc(0, json.dumps([self.rqr("c-qr", "SUSPENDED", node_id="c")]) if "--zone=us-south1-a" in args else "[]", "")

        monkeypatch.setattr(iac, "run_gcloud", fake)
        assert iac.main(["audit-live", "--project", "p", "--zones", "us-south1-a", "--fail-on-violation"]) == iac.EXIT_OK
        assert "RESIDUE absent_confirmed: c-qr (us-south1-a) state=SUSPENDED paired_vm=c" in capsys.readouterr().out
        assert iac.main(["audit-live", "--project", "p", "--zones", "us-south1-a", "--json"]) == iac.EXIT_OK
        assert json.loads(capsys.readouterr().out)["residual_qrs"][0]["paired_vm_status"] == "absent_confirmed"


class TestShellLib:
    def sh(self, body, env=None):
        full = dict(os.environ)
        full.update(env or {})
        return subprocess.run(["bash", "-c", "source %s; %s" % (LIB, body)], capture_output=True, text=True, env=full, timeout=60)

    def test_syntax(self):
        assert subprocess.run(["bash", "-n", str(LIB)]).returncode == 0

    def test_best_zone(self):
        assert self.sh("tpu_best_zone v6e-8").stdout.strip() == "us-south1-a"

    def test_price_passthrough(self):
        out = self.sh("tpu_price v6e-8 us-south1-a 60 --json")
        assert json.loads(out.stdout)["chips"] == 8

    def test_exit_status_propagates(self):
        assert self.sh("tpu_price v6e-8 us-east5-a 60").returncode == iac.EXIT_REFUSED

    def test_project_required(self):
        env = {k: v for k, v in os.environ.items() if k != "GCP_PROJECT_ID"}
        out = subprocess.run(["bash", "-c", "source %s; tpu_teardown us-south1-a x" % LIB], capture_output=True, text=True, env=env)
        assert out.returncode != 0

    def test_qr_create_dry_run(self):
        out = self.sh("tpu_launch --dry-run --name shell1 --type v6e-8 --ttl-min 10 --json", env={"TPU_IAC_GCLOUD": "/nonexistent/g"})
        assert out.returncode == 0, out.stderr
        assert json.loads(out.stdout)["gcloud_calls"] == 0

    def test_executable_bits(self):
        assert os.access(LIB, os.X_OK)


class TestCreditExpiryConfig:
    ARGS = ("plan", "--name", "ce1", "--type", "v6e-8", "--ttl-min", "30", "--now", "2026-12-20T23:00:00Z", "--json")

    def test_bundled_default_is_null(self, pricing):
        assert pricing["credit_expiry"] is None
        assert iac.resolve_expiry(None, pricing) is None

    def test_no_expiry_means_no_clamp(self):
        out = run_cli(*self.ARGS)
        assert out.returncode == 0, out.stderr
        plan = json.loads(out.stdout)
        assert plan["credit_expiry"] is None and plan["credit_remaining_min"] is None
        assert plan["effective_wait_min"] == 30 and plan["wait_clamped"] is False

    def test_flag_clamps_wait(self):
        out = run_cli(*self.ARGS, "--credit-expiry", "2026-12-20T23:59:00Z")
        assert out.returncode == 0, out.stderr
        plan = json.loads(out.stdout)
        assert plan["wait_clamped"] is True
        assert plan["effective_wait_min"] + 30 <= plan["credit_remaining_min"]
        assert any(a == "--valid-until-duration=%dm" % plan["effective_wait_min"] for a in plan["create_argv"])
        assert not any(a.startswith("--valid-until-time") for a in plan["create_argv"])

    def test_env_clamps_wait(self):
        out = run_cli(*self.ARGS, env={"TPU_IAC_CREDIT_EXPIRY": "2026-12-20T23:59:00Z"})
        plan = json.loads(out.stdout)
        assert plan["wait_clamped"] is True and plan["credit_expiry"] == "2026-12-20T23:59:00Z"

    def test_flag_beats_env(self):
        out = run_cli(*self.ARGS, "--credit-expiry", "2027-01-01T00:00:00Z", env={"TPU_IAC_CREDIT_EXPIRY": "2026-12-20T23:59:00Z"})
        plan = json.loads(out.stdout)
        assert plan["credit_expiry"] == "2027-01-01T00:00:00Z" and plan["wait_clamped"] is False

    def test_expiry_too_close_refused(self):
        out = run_cli("preflight", "--type", "v6e-8", "--zone", "us-south1-a", "--ttl-min", "90", "--now", "2026-12-20T23:00:00Z",
                      "--dry-run", "--json", env={"TPU_IAC_CREDIT_EXPIRY": "2026-12-20T23:59:00Z"})
        assert out.returncode == iac.EXIT_REFUSED
        assert "credit_expiry" in out.stdout

    def test_bad_expiry_refused(self):
        out = run_cli(*self.ARGS, "--credit-expiry", "tomorrow-ish")
        assert out.returncode == iac.EXIT_REFUSED

    def test_pricing_file_expiry_still_honored(self, tmp_path):
        data = json.loads(PRICING_FILE.read_text(encoding="utf-8"))
        data["credit_expiry"] = "2026-12-20T23:59:00Z"
        custom = tmp_path / "p.json"
        custom.write_text(json.dumps(data), encoding="utf-8")
        out = run_cli(*self.ARGS, "--pricing", str(custom))
        assert json.loads(out.stdout)["wait_clamped"] is True

    def test_pricing_env_override(self, tmp_path):
        data = json.loads(PRICING_FILE.read_text(encoding="utf-8"))
        data["rates"]["v6e"]["us-south1"]["spot"] = 9.0
        custom = tmp_path / "p.json"
        custom.write_text(json.dumps(data), encoding="utf-8")
        out = run_cli("price", "--type", "v6e-1", "--zone", "us-south1-a", "--ttl-min", "60", "--json", env={"TPU_IAC_PRICING": str(custom)})
        assert json.loads(out.stdout)["rate_usd_per_chip_hr"] == 9.0

    def test_ladder_default_order(self):
        out = run_cli("ladder", "--type", "v6e-4")
        assert out.stdout.split()[:2] == ["us-south1-a", "us-east1-d"]


class TestRepoConventions:
    def test_python39_syntax(self):
        import ast
        ast.parse(TOOL.read_text(encoding="utf-8"), feature_version=(3, 9))

    def test_no_project_id_literals(self):
        text = TOOL.read_text(encoding="utf-8") + PRICING_FILE.read_text(encoding="utf-8")
        assert "GCP_PROJECT_ID" in text

    def test_cli_help_lists_subcommands(self):
        out = run_cli("--help")
        for cmd in ("price", "refresh-pricing", "ladder", "preflight", "plan", "launch", "poll", "teardown", "audit-live", "ledger"):
            assert cmd in out.stdout

    def test_docs_exist(self):
        assert (ROOT / "README.md").exists()
        assert (ROOT / "AGENTS.md").exists()
        assert (ROOT / "LICENSE").exists()


BP = ROOT / "blueprints"


class TestBlueprintContracts:
    def tf(self, name):
        return (BP / "terraform" / name).read_text(encoding="utf-8")

    def test_files_exist(self):
        for rel in ("terraform/main.tf", "terraform/variables.tf", "terraform/outputs.tf", "terraform/terraform.tfvars.example",
                    "terraform/startup.sh", "skypilot/vllm_tpu_v6e.yaml", "gke-lws/vllm_tpu_lws.yaml", "gke-lws/cluster_toolkit_v6e.yaml"):
            assert (BP / rel).is_file(), rel

    def test_no_queued_resource_resource_block(self):
        main = self.tf("main.tf")
        assert not re.search(r'resource\s+"google_tpu_v2_queued_resource"', main)
        assert 'resource "terraform_data"' in main
        assert 'resource "google_tpu_v2_vm"' in main

    def test_singular_service_account_scope(self):
        main = self.tf("main.tf")
        assert "scope = [" in main
        assert "scopes = [" not in main

    def test_no_valid_until_time(self):
        for f in BP.rglob("*"):
            if f.is_file():
                assert "--valid-until-time" not in f.read_text(encoding="utf-8"), f
        assert "--valid-until-duration=" in self.tf("main.tf")

    def test_spot_internal_and_preconditions(self):
        main = self.tf("main.tf")
        assert "spot = true" in main and "enable_external_ips = false" in main
        assert '"--spot"' in main and '"--internal-ips"' in main
        assert "tpu_trap_regions" in main and "us-east1-d" in main and "v5litepod" in main
        assert main.count("precondition {") >= 4  # trap + v5e trap in both modes

    def test_provisioning_mode_validated_and_hcl_quotes_balanced(self):
        v = self.tf("variables.tf")
        assert 'contains(["queued", "vm"], var.provisioning_mode)' in v
        for fname in ("main.tf", "variables.tf", "outputs.tf"):
            for n, line in enumerate(self.tf(fname).splitlines(), 1):
                code = line.split("#", 1)[0] if '"' not in line.split("#", 1)[0] or line.lstrip().startswith("#") else line
                if line.lstrip().startswith("#"):
                    continue
                assert code.replace('\\"', "").count('"') % 2 == 0, (fname, n, line)

    def test_ttl_label_and_metadata(self):
        main = self.tf("main.tf")
        assert '"ttl-min"' in main and "var.max_minutes" in main
        v = self.tf("variables.tf")
        assert "var.max_minutes >= 5 && var.max_minutes <= 240" in v

    def test_startup_script_syntax_and_guards(self):
        path = BP / "terraform" / "startup.sh"
        assert subprocess.run(["bash", "-n", str(path)], capture_output=True).returncode == 0
        text = path.read_text(encoding="utf-8")
        assert 'shutdown -h "+${TTL_MIN}"' in text
        assert "queued-resources delete" in text and "--force" in text and "tpu-vm delete" in text
        assert "JAX_COMPILATION_CACHE_DIR" in text and "VLLM_XLA_CACHE_PATH" in text
        assert text.index("shutdown -h") < text.index("uv pip install")  # fuse armed before any install can fail

    def test_skypilot_blueprint(self):
        text = (BP / "skypilot" / "vllm_tpu_v6e.yaml").read_text(encoding="utf-8")
        assert "use_spot: true" in text and "tpu-v6e-8" in text
        for z in ("us-south1-a", "us-east1-d", "us-central1-a"):
            assert "zone: " + z in text
        assert "VLLM_XLA_CACHE_PATH" in text and "Qwen/Qwen2.5-7B-Instruct" in text
        assert "europe-west4" not in text.replace("never europe-west4", "")

    def test_gke_lws_blueprint(self):
        lws = (BP / "gke-lws" / "vllm_tpu_lws.yaml").read_text(encoding="utf-8")
        assert "apiVersion: leaderworkerset.x-k8s.io/v1" in lws and "kind: LeaderWorkerSet" in lws
        assert "Qwen/Qwen2.5-7B-Instruct" in lws and "--host 127.0.0.1" in lws
        ct = (BP / "gke-lws" / "cluster_toolkit_v6e.yaml").read_text(encoding="utf-8")
        assert "ct6e-standard-4t" in ct and "enable_queued_provisioning: true" in ct and "spot: true" in ct

    def test_blueprints_are_generic(self):
        for f in BP.rglob("*"):
            if f.is_file():
                text = f.read_text(encoding="utf-8")
                for m in re.finditer(r"gs://([A-Za-z0-9<][^/\s\"'$)]*)", text):
                    assert m.group(1) in ("my-bucket", "<bucket>", "bucket"), (f, m.group(0))
