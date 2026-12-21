"""tpu-iac: fail-closed Cloud TPU Spot and Queued Resource IaC engine.

Pure stdlib, Python 3.9+. Importable and CLI. Prices come from the bundled pricing.json (never
hardcoded in code); refresh them from the Cloud Billing Catalog with `refresh-pricing`.

Commands:
  price --type v6e-8 --zone us-south1-a --ttl-min 60 [--transfer-gib G] [--ceiling-usd C] [--allow-expensive-zone] [--json]
  refresh-pricing [--pricing PATH] [--out PATH] [--allow-missing]
  ladder --type v6e-8 [--exclude-zones Z1,Z2] [--allow-expensive-zone] [--json]
  preflight  (--type T --zone Z --ttl-min M | --config FILE | --gcloud-cmd STR | --gcloud-cmd-file FILE) [--smoke-cmd CMD]
             [--workload-pattern P [--has-cpu-comparator] [--allow-tpu-override]] [--expected-savings-usd S] [--min-factory-roi R]
  plan | launch --name N --type T [--zone Z] --ttl-min M [--direct] [--dry-run] ...
  poll --project P --zone Z --name N [--vm] [--timeout-min M]
  teardown --project P --zone Z --name N [--queued] [--node-id N] [--dry-run] | --prefix PFX --yes
  audit-live --project P [--zones Z1,Z2] [--json] [--fail-on-violation]
  ledger [--json]
  route  (--pattern P | --spec JSON) [--compile-share-est F] [--has-cpu-comparator] [--allow-tpu-override] [--strict] [--json]
  roi    (--tpu-compute-usd X | --accelerator T --zone Z --ttl-min M | --ledger FILE) [--expected-savings-usd S]
         [--validated-improvements N] [--min-factory-roi R] [--min-validated-per-usd V] [--json]
  watchdog ...   (spawned detached by launch)

Exit codes: 0 ok, 1 runtime error, 2 refused (fail closed, including a violated routing/ROI gate), 3 over ceiling (price), 4 timeout.
Environment: GCP_PROJECT_ID, GCS_BUCKET, TPU_IAC_LEDGER, TPU_IAC_STATE_DIR, TPU_IAC_GCLOUD,
TPU_IAC_PRICING (pricing file override), TPU_IAC_CREDIT_EXPIRY (optional ISO time; unset = no expiry clamp).
"""
from __future__ import annotations


import argparse
import datetime as dt
import fcntl
import json
import math
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
try:
    from . import feedback
except ImportError:  # standalone spec_from_file_location load
    import importlib.util as _ilu
    _fb_spec = _ilu.spec_from_file_location("tpu_iac_feedback", str(Path(__file__).resolve().parent / "feedback.py"))
    feedback = _ilu.module_from_spec(_fb_spec)  # type: ignore[assignment]
    assert _fb_spec and _fb_spec.loader
    _fb_spec.loader.exec_module(feedback)
from typing import Any, Callable, Dict, Iterator, List, NamedTuple, Optional, Sequence, Tuple

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_REFUSED = 2
EXIT_CEILING = 3
EXIT_TIMEOUT = 4

BILLING_SERVICE = "6F81-5844-456A"
CATALOG_URL = "https://cloudbilling.googleapis.com/v1/services/%s/skus" % BILLING_SERVICE
DEFAULT_PRICING = Path(__file__).resolve().parent / "pricing.json"
# Custom pricing may add exclusions, but cannot relax the placement policy.
FORBIDDEN_REGIONS = frozenset({"asia-northeast1", "europe-west4", "us-east5"})
MIN_TTL_MIN = 1
MAX_TTL_MIN = 240
DEFAULT_QUEUE_WAIT_MIN = 30
WATCHDOG_GRACE_MIN = 5
SYNC_INTERVAL_S = 300
MIN_BILLED_S = 60
NAME_RE = re.compile(r"^[a-z]([a-z0-9-]{0,56}[a-z0-9])?$")
ZONE_RE = re.compile(r"^[a-z]+-[a-z]+[0-9]+-[a-z]$")
TYPE_RE = re.compile(r"^([a-z0-9]+)-([0-9]+)$")
JAX_VER_RE = re.compile(r"^(auto|[A-Za-z0-9._+-]+)$")
Q6 = Decimal("0.000001")
BOOL_FLAGS = {
    "--spot": True, "--no-spot": False, "--internal-ips": True, "--no-internal-ips": False,
    "--async": True, "--quiet": True, "--force": True, "--preemptible": True,
    "--reserved": True, "--guaranteed": True, "--enable-external-ips": True,
}
AUTH_NET_MARKERS = (
    "UNAUTHENTICATED", "PERMISSION_DENIED", "Reauthentication", "reauthenticate", "401", "403",
    "Could not resolve host", "UNAVAILABLE", "DEADLINE_EXCEEDED", "timeout", "timed out",
    "Connection", "SSL", "gcloud not found", "HTTPError 5", "Internal error", "RESOURCE_EXHAUSTED",
)
NOT_FOUND_MARKERS = ("NOT_FOUND", "was not found", "HTTPError 404", "does not exist")
# Immutable per-run ownership label. Every QR/VM a launch submits carries it, and nothing found after a failed or
# ambiguous submission is deleted unless the live resource carries this run's value.
OWNER_LABEL = "tpu-iac-run-id"
LABEL_VALUE_RE = re.compile(r"^[a-z0-9_-]{1,63}$")
CREATE_COLLISION_MARKERS = ("ALREADY_EXISTS", "already exists")
CREATE_AUTH_MARKERS = ("UNAUTHENTICATED", "PERMISSION_DENIED", "Reauthentication", "reauthenticate", "401", "403")
CREATE_AMBIGUOUS_MARKERS = (
    "timeout", "timed out", "DEADLINE_EXCEEDED", "UNAVAILABLE", "Connection", "Could not resolve host", "SSL",
    "HTTPError 5", "Internal error",
)
CREATE_REJECT_MARKERS = (
    "quota", "Quota", "RESOURCE_EXHAUSTED", "INVALID_ARGUMENT", "FAILED_PRECONDITION", "OUT_OF_RANGE",
    "unrecognized arguments", "Invalid value", "invalid choice",
)


class Refusal(Exception):
    def __init__(self, message: str, reason: str = "refused", code: int = EXIT_REFUSED) -> None:
        super().__init__(message)
        self.reason = reason
        self.code = code


class Proc(NamedTuple):
    rc: int
    out: str
    err: str


def money(value: Any) -> float:
    return float(Decimal(value).quantize(Q6, rounding=ROUND_HALF_UP))


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def parse_time(text: str) -> dt.datetime:
    value = dt.datetime.fromisoformat(text.strip().replace("Z", "+00:00"))
    if value.tzinfo is None:
        value = value.replace(tzinfo=dt.timezone.utc)
    return value.astimezone(dt.timezone.utc)


def iso(value: dt.datetime) -> str:
    return value.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Decimal):
        return float(obj)
    raise TypeError("not serializable: %r" % (obj,))


def dumps(obj: Any, indent: Optional[int] = 2) -> str:
    return json.dumps(obj, indent=indent, default=_json_default, sort_keys=False)


def state_dir() -> Path:
    return Path(os.environ.get("TPU_IAC_STATE_DIR") or (Path.home() / ".local" / "state" / "tpu-iac"))


def ledger_path() -> Path:
    override = os.environ.get("TPU_IAC_LEDGER")
    return Path(override) if override else state_dir() / "spend_ledger.jsonl"


def pricing_path_default() -> Path:
    override = os.environ.get("TPU_IAC_PRICING")
    return Path(override) if override else DEFAULT_PRICING


def resolve_expiry(arg: Optional[str], pricing: Dict[str, Any]) -> Optional[dt.datetime]:
    """Credit expiry from --credit-expiry, then TPU_IAC_CREDIT_EXPIRY, then pricing.json. None means no clamp."""
    raw = arg or os.environ.get("TPU_IAC_CREDIT_EXPIRY") or pricing.get("credit_expiry")
    if not raw:
        return None
    try:
        return parse_time(str(raw))
    except ValueError:
        raise Refusal("bad credit expiry %r (want an ISO time like 2026-12-20T23:59:00Z)" % (raw,), "bad_credit_expiry")


def load_pricing(path: Optional[Any] = None) -> Dict[str, Any]:
    target = Path(path) if path else pricing_path_default()
    try:
        pricing = json.loads(target.read_text(encoding="utf-8"), parse_float=Decimal)
    except (OSError, ValueError) as exc:
        raise Refusal("cannot load pricing SSOT %s: %s" % (target, exc), "pricing_unavailable")
    for key in ("families", "rates", "zones", "transfer"):
        if key not in pricing:
            raise Refusal("pricing SSOT %s is missing %r" % (target, key), "pricing_invalid")
    return pricing


def parse_type(pricing: Dict[str, Any], tpu_type: str) -> Tuple[str, int, int]:
    match = TYPE_RE.match(tpu_type or "")
    if not match:
        raise Refusal("malformed TPU type %r (want e.g. v6e-8)" % (tpu_type,), "unknown_family")
    family, count = match.group(1), int(match.group(2))
    if family not in pricing["families"] or family not in pricing["rates"]:
        raise Refusal("unknown TPU family %r (known: %s)" % (family, ", ".join(sorted(pricing["families"]))), "unknown_family")
    divisor = int(pricing["families"][family].get("chips_divisor", 1))
    if count < divisor or count % divisor:
        raise Refusal("%s is not a valid %s size" % (tpu_type, family), "unknown_family")
    return family, count, count // divisor


def zone_region(zone: str) -> str:
    if not ZONE_RE.match(zone or ""):
        raise Refusal("malformed zone %r" % (zone,), "bad_zone")
    return zone.rsplit("-", 1)[0]


def region_forbidden(region: str, rec: Optional[Dict[str, Any]]) -> bool:
    return region in FORBIDDEN_REGIONS or (rec is not None and rec.get("status") == "forbidden")


def eligible_zones(
    pricing: Dict[str, Any], family: str, allow_expensive: bool = False
) -> Iterator[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    for zone, meta in pricing["zones"].items():
        region = zone_region(zone)
        if region != meta["region"] or family not in meta["hardware"]:
            continue
        rec = pricing["rates"][family].get(region)
        if rec is None or region_forbidden(region, rec):
            continue
        if rec.get("status") == "ok" or allow_expensive:
            yield zone, meta, rec


def eligible_rates(pricing: Dict[str, Any], family: str, market: str = "spot") -> List[Tuple[Decimal, str]]:
    return [(Decimal(rec[market]), zone) for zone, _, rec in eligible_zones(pricing, family)]


def best_rate(pricing: Dict[str, Any], family: str, market: str = "spot") -> Optional[Decimal]:
    rates = eligible_rates(pricing, family, market)
    return min(rates)[0] if rates else None


def price_quote(
    pricing: Dict[str, Any],
    tpu_type: str,
    zone: str,
    ttl_min: Any,
    transfer_gib: Any = 0,
    ceiling_usd: Any = None,
    allow_expensive: bool = False,
    market: str = "spot",
) -> Dict[str, Any]:
    """Exact uncapped worst-case cost: rate * chips * ttl_min/60 + transfer. Never clipped to the ceiling."""
    if market not in ("spot", "ondemand"):
        raise Refusal("market must be spot or ondemand", "bad_market")
    family, count, chips = parse_type(pricing, tpu_type)
    region = zone_region(zone)
    rec = pricing["rates"][family].get(region)
    if region_forbidden(region, rec):
        raise Refusal("TPU placement in %s is forbidden by policy" % region, "forbidden_region")
    if rec is None:
        raise Refusal("no %s price for region %s: fail closed" % (family, region), "unknown_region")
    ttl = Decimal(str(ttl_min))
    if ttl <= 0:
        raise Refusal("ttl-min must be positive", "bad_ttl")
    gib = Decimal(str(transfer_gib or 0))
    if gib < 0:
        raise Refusal("transfer-gib must not be negative", "bad_transfer")
    best = best_rate(pricing, family, market)
    ratio = (Decimal(rec[market]) / best) if best else None
    if rec.get("status") != "ok" and not allow_expensive:
        raise Refusal(
            "%s in %s is a trap region%s%s: pass --allow-expensive-zone to override"
            % (family, region, " (%.2fx optimal)" % ratio if ratio else "", ": " + rec["reason"] if rec.get("reason") else ""),
            "trap_region",
        )
    meta = pricing["zones"].get(zone)
    if meta is not None and family not in meta["hardware"]:
        raise Refusal("%s has no %s hardware (has: %s)" % (zone, family, ", ".join(meta["hardware"])), "no_hardware")
    xfer_rates = pricing["transfer"]["usd_per_gib"]
    if region not in xfer_rates:
        raise Refusal("no transfer rate for region %s: fail closed" % region, "unknown_region")
    rate = Decimal(rec[market])
    compute = rate * chips * ttl / Decimal(60)
    transfer = gib * Decimal(xfer_rates[region])
    total = compute + transfer
    over = ceiling_usd is not None and total > Decimal(str(ceiling_usd))
    return {
        "type": tpu_type, "family": family, "chips": chips, "zone": zone, "region": region, "market": market,
        "rate_usd_per_chip_hr": money(rate), "sku": rec.get(market + "_sku"), "ttl_min": float(ttl),
        "compute_usd": money(compute), "transfer_gib": float(gib), "transfer_usd": money(transfer),
        "cost_usd": money(total), "reserved_usd": money(total),
        "ceiling_usd": None if ceiling_usd is None else float(Decimal(str(ceiling_usd))),
        "over_ceiling": bool(over), "status": rec.get("status"), "vs_optimal": None if ratio is None else float(round(ratio, 2)),
        "queueing_supported": bool(rec.get("queueing_supported", True)),
        "hardware_verified": meta is not None, "effective_time": pricing.get("effective_time"),
        "_exact": total, "_rate": rate, "_transfer": transfer,
    }


def public_quote(quote: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in quote.items() if not k.startswith("_")}


def build_ladder(
    pricing: Dict[str, Any], tpu_type: str, exclude: Sequence[str] = (), allow_expensive: bool = False, market: str = "spot"
) -> List[Dict[str, Any]]:
    family, _, chips = parse_type(pricing, tpu_type)
    out = []
    for zone, meta, rec in eligible_zones(pricing, family, allow_expensive):
        if zone in exclude:
            continue
        out.append({
            "zone": zone, "region": meta["region"], "rate_usd_per_chip_hr": money(rec[market]), "chips": chips,
            "usd_per_hr": money(Decimal(rec[market]) * chips), "status": rec.get("status"),
            "queueing_supported": bool(rec.get("queueing_supported", True)),
            "_sort": (Decimal(rec[market]), int(meta.get("ladder_priority", 99)), zone),
        })
    out.sort(key=lambda e: e["_sort"])
    for entry in out:
        del entry["_sort"]
    return out


def gcloud_token(gcloud: Optional[Callable[..., Proc]] = None) -> str:
    gcloud = gcloud or run_gcloud
    proc = gcloud(["auth", "print-access-token"], 60)
    token = proc.out.strip()
    if proc.rc != 0 or not token:
        raise Refusal("gcloud auth print-access-token failed: %s" % proc.err.strip()[:200], "no_token", EXIT_ERROR)
    return token


def http_fetch(url: str, token: str) -> Dict[str, Any]:
    request = urllib.request.Request(url, headers={"Authorization": "Bearer " + token})
    with urllib.request.urlopen(request, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def sku_unit_price(sku: Dict[str, Any]) -> Tuple[Decimal, Optional[str]]:
    info = sku["pricingInfo"][0]
    expr = info["pricingExpression"]
    tier = expr["tieredRates"][0]["unitPrice"]
    if tier.get("currencyCode", "USD") != "USD":
        raise ValueError("non-USD sku %s" % sku.get("skuId"))
    return Decimal(str(tier.get("units") or 0)) + Decimal(int(tier.get("nanos") or 0)) / Decimal(10 ** 9), info.get("effectiveTime")


def refresh_pricing(
    pricing_path: Optional[Any] = None,
    out_path: Optional[Any] = None,
    fetcher: Optional[Callable[[str, str], Dict[str, Any]]] = None,
    token_fn: Optional[Callable[[], str]] = None,
    allow_missing: bool = False,
) -> Dict[str, Any]:
    """Update every known SKU rate from the live Billing Catalog and write the SSOT atomically."""
    pricing = load_pricing(pricing_path)
    token = (token_fn or gcloud_token)()
    fetch = fetcher or http_fetch
    skus: Dict[str, Dict[str, Any]] = {}
    page = None
    while True:
        url = CATALOG_URL + "?currencyCode=USD&pageSize=5000" + ("&pageToken=" + page if page else "")
        body = fetch(url, token)
        for sku in body.get("skus", []):
            skus[sku.get("skuId", "")] = sku
        page = body.get("nextPageToken")
        if not page:
            break
    changes, missing, effective = [], [], []
    for family, regions in pricing["rates"].items():
        for region, rec in regions.items():
            for market in ("spot", "ondemand"):
                sku_id = rec.get(market + "_sku")
                sku = skus.get(sku_id)
                if sku is None:
                    missing.append(sku_id)
                    continue
                price, effective_time = sku_unit_price(sku)
                if effective_time:
                    effective.append(effective_time)
                if price != Decimal(rec[market]):
                    changes.append({"family": family, "region": region, "market": market, "sku": sku_id,
                                    "old": float(rec[market]), "new": float(price)})
                    rec[market] = price
    if missing and not allow_missing:
        raise Refusal("SKUs missing from live catalog, nothing written: %s" % ", ".join(sorted(set(map(str, missing)))), "sku_missing")
    if effective:
        pricing["effective_time"] = max(effective)
    target = Path(out_path) if out_path else (Path(pricing_path) if pricing_path else pricing_path_default())
    atomic_write(target, dumps(pricing) + "\n")
    return {"out": str(target), "changes": changes, "missing": sorted(set(map(str, missing))), "effective_time": pricing.get("effective_time")}


def atomic_write(target: Path, text: str, mode: int = 0o644) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=target.name + ".", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, str(target))
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def run_gcloud(args: Sequence[str], timeout: int = 300) -> Proc:
    exe = os.environ.get("TPU_IAC_GCLOUD", "gcloud")
    try:
        done = subprocess.run([exe] + list(args), capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return Proc(124, "", "timeout")
    except FileNotFoundError:
        return Proc(127, "", "gcloud not found")
    return Proc(done.returncode, done.stdout, done.stderr)


def classify_describe(rc: int, err: str) -> str:
    """EXISTS / GONE / UNKNOWN. Auth, network and quota errors are UNKNOWN, never GONE."""
    if rc == 0:
        return "EXISTS"
    if any(marker in err for marker in AUTH_NET_MARKERS):
        return "UNKNOWN"
    if any(marker in err for marker in NOT_FOUND_MARKERS):
        return "GONE"
    return "UNKNOWN"


def describe(kind: str, project: str, zone: str, name: str, gcloud: Optional[Callable[..., Proc]] = None) -> Tuple[str, str]:
    gcloud = gcloud or run_gcloud
    if kind == "qr":
        args = ["compute", "tpus", "queued-resources", "describe", name, "--project=" + project, "--zone=" + zone, "--format=value(state.state)"]
    else:
        args = ["compute", "tpus", "tpu-vm", "describe", name, "--project=" + project, "--zone=" + zone, "--format=value(state)"]
    proc = gcloud(args, 120)
    status = classify_describe(proc.rc, proc.err)
    return status, (proc.out.strip() if status == "EXISTS" else proc.err.strip()[:300])


def delete_targets(project: str, zone: str, qr: Optional[str], node: Optional[str], gcloud: Optional[Callable[..., Proc]] = None) -> Dict[str, Any]:
    """Delete the QR (--force) first, then the residual VM, then verify each with describe."""
    gcloud = gcloud or run_gcloud
    result: Dict[str, Any] = {"qr": None, "vm": None, "confirmed_gone": False, "errors": []}
    if qr:
        proc = gcloud(["compute", "tpus", "queued-resources", "delete", qr, "--project=" + project, "--zone=" + zone, "--force", "--quiet"], 900)
        if proc.rc != 0:
            result["errors"].append("qr delete rc=%s: %s" % (proc.rc, proc.err.strip()[:200]))
    if node:
        proc = gcloud(["compute", "tpus", "tpu-vm", "delete", node, "--project=" + project, "--zone=" + zone, "--quiet"], 900)
        if proc.rc != 0:
            result["errors"].append("vm delete rc=%s: %s" % (proc.rc, proc.err.strip()[:200]))
    if qr:
        result["qr"] = describe("qr", project, zone, qr, gcloud)[0]
    if node:
        result["vm"] = describe("vm", project, zone, node, gcloud)[0]
    checked = [s for s in (result["qr"], result["vm"]) if s is not None]
    result["confirmed_gone"] = bool(checked) and all(s == "GONE" for s in checked)
    return result


def classify_create_failure(rc: int, err: str) -> str:
    """Sort a nonzero create result: collision / auth / ambiguous / rejected.

    ``collision`` (ALREADY_EXISTS) means the name was taken by someone else's resource. ``auth`` means the request
    was refused for credentials. ``rejected`` is an explicit API refusal (quota, bad argument) or a call that never
    left the machine. ``ambiguous`` is a transport failure or timeout (or anything unrecognized): the request may
    still have been accepted, so nothing is assumed about what exists.
    """
    if rc == 127:
        return "rejected"
    if any(marker in err for marker in CREATE_COLLISION_MARKERS):
        return "collision"
    if any(marker in err for marker in CREATE_AUTH_MARKERS):
        return "auth"
    if rc == 124 or any(marker in err for marker in CREATE_AMBIGUOUS_MARKERS):
        return "ambiguous"
    if any(marker in err for marker in CREATE_REJECT_MARKERS):
        return "rejected"
    return "ambiguous"


def with_owner_label(argv: Sequence[str], run_id: str) -> List[str]:
    """Return ARGV with the ownership label appended to its --labels value (added when absent)."""
    if not LABEL_VALUE_RE.match(run_id or ""):
        raise Refusal("run id %r is not a valid GCP label value" % run_id, "bad_run_id")
    owner = "%s=%s" % (OWNER_LABEL, run_id)
    out: List[str] = []
    found = False
    for arg in argv:
        if arg.startswith("--labels="):
            arg = arg + "," + owner
            found = True
        out.append(arg)
    if not found:
        out.append("--labels=" + owner)
    return out


def inspect_ownership(kind: str, project: str, zone: str, name: str, run_id: str, gcloud: Optional[Callable[..., Proc]] = None) -> Dict[str, Any]:
    """Read-only look at one resource: does it exist, and does it carry THIS run's ownership label?

    ``owner`` is ``ours`` (label matches), ``foreign`` (readable labels without our value), ``absent`` (confirmed
    NOT_FOUND) or ``unknown`` (auth/network error or unreadable output; never treated as absent or as ours).
    """
    gcloud = gcloud or run_gcloud
    base = ["compute", "tpus", "queued-resources" if kind == "qr" else "tpu-vm", "describe", name]
    proc = gcloud(base + ["--project=" + project, "--zone=" + zone, "--format=json"], 120)
    status = classify_describe(proc.rc, proc.err)
    info: Dict[str, Any] = {"kind": kind, "name": name, "status": status, "owner": "absent" if status == "GONE" else "unknown", "state": None}
    if status != "EXISTS":
        return info
    try:
        data = json.loads(proc.out or "")
    except ValueError:
        return info
    if not isinstance(data, dict):
        return info
    labels: Dict[str, Any] = {}
    if isinstance(data.get("labels"), dict):
        labels.update(data["labels"])
    specs = (data.get("tpu") or {}).get("nodeSpec") if isinstance(data.get("tpu"), dict) else None
    if isinstance(specs, list) and specs and isinstance(specs[0], dict) and isinstance(specs[0].get("node"), dict):
        node_labels = specs[0]["node"].get("labels")
        if isinstance(node_labels, dict):
            labels.update(node_labels)
    state = data.get("state")
    info["state"] = state.get("state") if isinstance(state, dict) else (state if isinstance(state, str) else None)
    info["owner"] = "ours" if labels.get(OWNER_LABEL) == run_id else "foreign"
    return info


def resolve_unaccepted_create(plan: Dict[str, Any], run_id: str, failure: str, gcloud: Optional[Callable[..., Proc]] = None) -> Dict[str, Any]:
    """After a create that was not accepted (rejected, collision, auth or ambiguous), clean up ONLY what this run owns.

    Every resource under the planned names is inspected first; only one whose live labels carry this run's ownership
    label is deleted. Foreign or unreadable resources are never touched. ``settle`` is None to keep the reservation open,
    else the ``ledger_settle`` keyword arguments to close it. Zero is only confirmed for an explicit rejection (or
    collision/auth refusal) when every planned name is either confirmed absent or verified foreign.
    """
    gcloud = gcloud or run_gcloud
    project, zone = plan["project"], plan["zone"]
    targets = ([("qr", plan["qr"])] if plan["qr"] else []) + [("vm", plan["node"])]
    seen = [inspect_ownership(kind, project, zone, name, run_id, gcloud) for kind, name in targets]
    owned = {t["kind"] for t in seen if t["owner"] == "ours"}
    deletion = None
    if owned:
        deletion = delete_targets(project, zone, plan["qr"] if "qr" in owned else None, plan["node"] if "vm" in owned else None, gcloud)
    unknown = any(t["status"] == "UNKNOWN" or (t["status"] == "EXISTS" and t["owner"] == "unknown") for t in seen)
    cleaned = deletion is not None and deletion["confirmed_gone"]
    resolved = not unknown and (deletion is None or cleaned)
    teardown: Dict[str, Any] = {"qr": None, "vm": None, "errors": list(deletion["errors"]) if deletion else []}
    for t in seen:
        teardown[t["kind"]] = (deletion or {}).get(t["kind"]) or t["status"]
    teardown["confirmed_gone"] = all(teardown[t["kind"]] == "GONE" for t in seen)
    teardown["ownership"] = [{"kind": t["kind"], "name": t["name"], "status": t["status"], "owner": t["owner"]} for t in seen]
    settle: Optional[Dict[str, Any]] = None
    if resolved:
        observed = any(t["owner"] == "ours" and t["state"] in QR_OK for t in seen)
        if failure == "ambiguous":
            if cleaned:
                settle = {"confirmed_zero": False, "observed_active": observed}
        else:
            settle = {"confirmed_zero": deletion is None, "observed_active": observed}
    return {"teardown": teardown, "settle": settle}


def ledger_append(record: Dict[str, Any], path: Optional[Any] = None) -> None:
    """Append one JSON line under an exclusive flock; the ledger is never rewritten."""
    target = Path(path) if path else ledger_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    line = (json.dumps(record, default=_json_default, sort_keys=True) + "\n").encode("utf-8")
    fd = os.open(str(target), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            os.write(fd, line)
            os.fsync(fd)
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _parse_rows(text: str) -> List[Dict[str, Any]]:
    rows = []
    for line in text.splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


def ledger_read(path: Optional[Any] = None) -> List[Dict[str, Any]]:
    target = Path(path) if path else ledger_path()
    if not target.exists():
        return []
    return _parse_rows(target.read_text(encoding="utf-8"))


def ledger_txn(fn: Callable[[List[Dict[str, Any]]], Tuple[Any, List[Dict[str, Any]]]], path: Optional[Any] = None) -> Any:
    """Read-decide-append under ONE exclusive flock so concurrent settle/ready calls cannot double-write.

    FN receives the rows read while the lock is held and returns (result, records_to_append).
    """
    target = Path(path) if path else ledger_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(target), os.O_RDWR | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            chunks = []
            while True:
                block = os.read(fd, 1 << 20)
                if not block:
                    break
                chunks.append(block)
            result, records = fn(_parse_rows(b"".join(chunks).decode("utf-8", errors="replace")))
            for record in records:
                os.write(fd, (json.dumps(record, default=_json_default, sort_keys=True) + "\n").encode("utf-8"))
            if records:
                os.fsync(fd)
            return result
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def open_reservations(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    settled = {r.get("run_id") for r in rows if r.get("event") == "settled"}
    return [r for r in rows if r.get("event") == "reserved" and r.get("run_id") not in settled]


def ledger_reserve(quote: Dict[str, Any], run: Dict[str, Any], path: Optional[Any] = None, now: Optional[dt.datetime] = None) -> Dict[str, Any]:
    record = {
        "event": "reserved", "run_id": run["run_id"], "ts": iso(now or utcnow()), "name": run["node"], "qr": run.get("qr"),
        "project": run.get("project"),
        "type": quote["type"], "zone": quote["zone"], "region": quote["region"], "market": quote["market"],
        "chips": quote["chips"], "rate_usd_per_chip_hr": quote["rate_usd_per_chip_hr"], "ttl_min": quote["ttl_min"],
        "transfer_usd": quote["transfer_usd"], "reserved_usd": quote["reserved_usd"], "ceiling_usd": quote["ceiling_usd"],
        "actual_est_usd": None,
    }
    ledger_append(record, path)
    return record


def bind_reservation(
    run_id: str,
    path: Optional[Any] = None,
    project: Optional[str] = None,
    zone: Optional[str] = None,
    node: Optional[str] = None,
    qr: Optional[str] = None,
    name: Optional[str] = None,
) -> Dict[str, Any]:
    """Fail closed unless RUN_ID names exactly one OPEN reservation whose recorded identity matches the caller's.

    Called before any cloud call, so a mistyped or reused run id can neither poll nor delete another run's resources.
    Only the fields the caller supplies are compared: ``node`` and ``qr`` must equal the reservation's, ``name`` may be
    either of them, ``zone`` must match, and ``project`` must match when the reservation recorded one (older rows did
    not). Unknown, settled, duplicated and mismatching ids raise ``Refusal``; the read happens under the ledger lock.
    """
    def txn(rows: List[Dict[str, Any]]) -> Tuple[Tuple[str, List[Dict[str, Any]]], List[Dict[str, Any]]]:
        if any(r.get("event") == "settled" and r.get("run_id") == run_id for r in rows):
            return ("settled", []), []
        return ("open", [r for r in rows if r.get("event") == "reserved" and r.get("run_id") == run_id]), []

    status, matches = ledger_txn(txn, path)
    if status == "settled":
        raise Refusal("run id %r is already settled; refusing to act on it" % run_id, "run_settled")
    if not matches:
        raise Refusal("run id %r has no open reservation in the ledger" % run_id, "unknown_run_id")
    if len(matches) > 1:
        raise Refusal("run id %r matches %d reservations; refusing ambiguous target" % (run_id, len(matches)), "ambiguous_run_id")
    res = matches[0]
    checks = [("project", project, res.get("project"), project is not None and bool(res.get("project"))),
              ("zone", zone, res.get("zone"), zone is not None and bool(res.get("zone"))),
              ("node", node, res.get("name"), node is not None),
              ("qr", qr, res.get("qr"), qr is not None)]
    bad = ["%s %r != reserved %r" % (field, got, want) for field, got, want, active in checks if active and got != want]
    if name is not None and name not in (res.get("name"), res.get("qr")):
        bad.append("name %r is neither reserved node %r nor qr %r" % (name, res.get("name"), res.get("qr")))
    if bad:
        raise Refusal("run id %r does not match the supplied resource: %s" % (run_id, "; ".join(bad)), "run_mismatch")
    return res


def ledger_mark_ready(
    run_id: Optional[str] = None,
    path: Optional[Any] = None,
    now: Optional[dt.datetime] = None,
    name: Optional[str] = None,
    source: Optional[str] = None,
    observed_state: Optional[str] = None,
) -> bool:
    """Record an observed ACTIVE/READY against the original reservation, once, under the ledger lock.

    Target the reservation by RUN_ID; without it, by the newest open reservation whose node or QR name is NAME.
    Returns True only when a new ready row was written. A settled or already-ready run is a no-op, so poll and
    watchdog can both report readiness without double counting.
    """
    stamp = iso(now or utcnow())

    def txn(rows: List[Dict[str, Any]]) -> Tuple[bool, List[Dict[str, Any]]]:
        candidates = open_reservations(rows)
        if run_id:
            candidates = [r for r in candidates if r.get("run_id") == run_id]
        elif name:
            candidates = [r for r in candidates if name in (r.get("name"), r.get("qr"))]
        else:
            candidates = []
        if not candidates:
            return False, []
        target = candidates[-1]["run_id"]
        if any(r.get("event") == "ready" and r.get("run_id") == target for r in rows):
            return False, []
        record: Dict[str, Any] = {"event": "ready", "run_id": target, "ts": stamp}
        if source:
            record["source"] = source
        if observed_state:
            record["observed_state"] = observed_state
        return True, [record]

    return bool(ledger_txn(txn, path))


def ledger_settle(
    name: str,
    reason: str,
    path: Optional[Any] = None,
    now: Optional[dt.datetime] = None,
    ran_s: Optional[float] = None,
    reached_ready: Optional[bool] = None,
    observed_active: bool = False,
    run_id: Optional[str] = None,
    confirmed_zero: bool = False,
) -> Optional[Dict[str, Any]]:
    """Close one open reservation with an uncapped actual estimate, never $0 for a VM that ran.

    With RUN_ID the exact reservation is settled (a reused node NAME can never charge the wrong run, and an
    unknown or already-settled RUN_ID returns None). Without it the newest open reservation for NAME is used.
    The record's ``usage`` separates what was seen: ``observed`` (ready/active/runtime seen), ``confirmed_zero``
    (the caller proved nothing was ever provisioned) and ``unobserved`` (never seen ready, execution unknown).
    """
    now = now or utcnow()

    def txn(rows: List[Dict[str, Any]]) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
        candidates = open_reservations(rows)
        candidates = [r for r in candidates if r.get("run_id") == run_id] if run_id else [r for r in candidates if r.get("name") == name]
        if not candidates:
            return None, []
        res = candidates[-1]
        ready = [r for r in rows if r.get("event") == "ready" and r.get("run_id") == res["run_id"]]
        reached = reached_ready
        if reached is None:
            reached = bool(ready) or observed_active
        seconds = ran_s
        if seconds is None:
            if ready:
                seconds = (now - parse_time(ready[0]["ts"])).total_seconds()
            elif observed_active:
                seconds = (now - parse_time(res["ts"])).total_seconds()
            else:
                seconds = 0.0
        seconds = max(float(seconds), 0.0)
        billed_s = max(seconds, MIN_BILLED_S) if (reached or seconds > 0) else 0.0
        compute = Decimal(str(res["rate_usd_per_chip_hr"])) * int(res["chips"]) * Decimal(str(billed_s)) / Decimal(3600)
        transfer = Decimal(str(res["transfer_usd"])) if reached else Decimal(0)
        usage = "observed" if (reached or seconds > 0) else ("confirmed_zero" if confirmed_zero else "unobserved")
        record = {
            "event": "settled", "run_id": res["run_id"], "ts": iso(now), "name": res.get("name", name), "reason": reason,
            "reached_ready": bool(reached), "usage": usage, "ran_s": round(seconds, 3), "billed_s": round(billed_s, 3),
            "reserved_usd": res["reserved_usd"], "actual_est_usd": money(compute + transfer),
        }
        return record, [record]

    return ledger_txn(txn, path)


def parse_duration_min(text: str) -> Decimal:
    value = text.strip().lower()
    if re.fullmatch(r"[0-9]+", value):
        return Decimal(int(value)) / 60
    match = re.fullmatch(r"(?:([0-9]+)d)?(?:([0-9]+)h)?(?:([0-9]+)m)?(?:([0-9]+)s)?", value)
    if not match or not any(match.groups()):
        raise ValueError("bad duration %r" % text)
    d, h, m, s = (int(g or 0) for g in match.groups())
    return Decimal(d * 1440 + h * 60 + m) + Decimal(s) / 60


@dataclass
class Spec:
    tpu_type: str
    zone: str
    ttl_min: Optional[int]
    name: str = ""
    exp: str = ""
    project: str = ""
    bucket: str = ""
    runtime_version: str = ""
    queue_wait_min: Optional[int] = None
    mode: str = "queued"
    spot: bool = True
    internal_ips: bool = True
    payload: str = ""
    setup_cmd: str = ""
    jax_version: str = "auto"
    transfer_gib: Decimal = Decimal(0)
    ceiling_usd: Optional[Decimal] = None
    allow_expensive: bool = False
    market: str = "spot"
    labels: Dict[str, str] = field(default_factory=dict)
    valid_until_duration: Optional[str] = None
    valid_until_time: Optional[str] = None
    external_ips: bool = False
    raw_error: Optional[str] = None

    @property
    def node(self) -> str:
        return self.name

    @property
    def qr(self) -> str:
        return self.name + "-qr" if self.mode == "queued" else ""


def parse_labels(text: str) -> Dict[str, str]:
    labels = {}
    for pair in filter(None, (text or "").split(",")):
        key, _, value = pair.partition("=")
        labels[key.strip()] = value.strip()
    return labels


def parse_gcloud_command(text: str) -> Spec:
    """Turn a raw `gcloud compute tpus ... create` command into a Spec for preflight."""
    tokens = shlex.split(text)
    if tokens and os.path.basename(tokens[0]) == "gcloud":
        tokens = tokens[1:]
    flags: Dict[str, Any] = {}
    positional: List[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.startswith("--"):
            if "=" in tok:
                key, _, val = tok.partition("=")
                flags[key] = val
            elif tok in BOOL_FLAGS:
                flags[tok] = BOOL_FLAGS[tok]
            elif i + 1 < len(tokens) and not tokens[i + 1].startswith("--"):
                flags[tok] = tokens[i + 1]
                i += 1
            else:
                flags[tok] = True
        else:
            positional.append(tok)
        i += 1
    spec = Spec(tpu_type=str(flags.get("--accelerator-type", "")), zone=str(flags.get("--zone", "")), ttl_min=None)
    if "queued-resources" in positional and "create" in positional:
        spec.mode = "queued"
    elif "tpu-vm" in positional and "create" in positional:
        spec.mode = "direct"
    else:
        spec.raw_error = "not a `gcloud compute tpus queued-resources|tpu-vm create` command"
    spec.name = positional[positional.index("create") + 1] if "create" in positional and positional.index("create") + 1 < len(positional) else ""
    spec.project = str(flags.get("--project", ""))
    spec.spot = bool(flags.get("--spot", False)) and flags.get("--no-spot") is not False
    spec.internal_ips = bool(flags.get("--internal-ips", False)) and flags.get("--no-internal-ips") is not False
    spec.external_ips = bool(flags.get("--enable-external-ips", False))
    spec.labels = parse_labels(str(flags.get("--labels", "")))
    if "--valid-until-duration" in flags:
        spec.valid_until_duration = str(flags["--valid-until-duration"])
    if "--valid-until-time" in flags:
        spec.valid_until_time = str(flags["--valid-until-time"])
    ttl = spec.labels.get("ttl-min")
    if ttl is not None:
        spec.ttl_min = int(ttl) if re.fullmatch(r"-?[0-9]+", ttl) else -1
    return spec


def check_now(now_arg: Optional[str], dry_run: bool, warnings: List[str]) -> dt.datetime:
    if now_arg and dry_run:
        return parse_time(now_arg)
    if now_arg:
        warnings.append("--now ignored: it is honored only with --dry-run")
    return utcnow()


def preflight_checks(
    spec: Spec,
    pricing: Dict[str, Any],
    now: dt.datetime,
    expiry: Optional[dt.datetime],
    clamp_wait: bool = False,
    smoke_cmd: Optional[str] = None,
    smoke_timeout: int = 300,
    gate: Optional[Callable[[Optional[Decimal]], Tuple[List[Dict[str, str]], List[str], Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    errors: List[Dict[str, str]] = []
    warnings: List[str] = []

    def err(code: str, message: str) -> None:
        errors.append({"code": code, "message": message})

    if spec.raw_error:
        err("not_tpu_create", spec.raw_error)
    if not spec.spot:
        err("not_spot", "--spot is required (no on-demand or reserved launches)")
    if not spec.internal_ips or spec.external_ips:
        err("external_ips", "--internal-ips is required (no external IPs)")
    ttl = spec.ttl_min
    if ttl is None:
        err("ttl_label_missing", "ttl-min label is required (1..%d)" % MAX_TTL_MIN)
    elif not MIN_TTL_MIN <= ttl <= MAX_TTL_MIN:
        err("ttl_label_range", "ttl-min=%s is outside %d..%d" % (ttl, MIN_TTL_MIN, MAX_TTL_MIN))
    wait_min: Optional[Decimal] = None
    if spec.valid_until_duration and spec.valid_until_time:
        err("valid_until_mutex", "--valid-until-duration and --valid-until-time are mutually exclusive (gcloud SetValidInterval)")
    elif spec.valid_until_duration:
        try:
            wait_min = parse_duration_min(spec.valid_until_duration)
        except ValueError as exc:
            err("bad_valid_until", str(exc))
    elif spec.valid_until_time:
        try:
            wait_min = Decimal((parse_time(spec.valid_until_time) - now).total_seconds()) / 60
        except ValueError as exc:
            err("bad_valid_until", str(exc))
    elif spec.mode == "queued":
        wait_min = Decimal(spec.queue_wait_min if spec.queue_wait_min is not None else DEFAULT_QUEUE_WAIT_MIN)
    remaining = Decimal((expiry - now).total_seconds()) / 60 if expiry is not None else None
    if remaining is None:
        pass
    elif remaining <= 0:
        err("credit_expired", "credit expiry %s has passed" % iso(expiry))
    elif ttl is not None and MIN_TTL_MIN <= ttl <= MAX_TTL_MIN:
        needed = Decimal(ttl) + (wait_min if (wait_min is not None and not clamp_wait) else (Decimal(1) if spec.mode == "queued" else Decimal(0)))
        if needed > remaining:
            err("credit_expiry", "queue wait + ttl = %s min exceeds %s min left before credit expiry %s"
                % (needed.quantize(Decimal("0.1")), remaining.quantize(Decimal("0.1")), iso(expiry)))
    quote = None
    if ttl is not None and ttl >= 1:
        try:
            quote = price_quote(pricing, spec.tpu_type, spec.zone, ttl, spec.transfer_gib, spec.ceiling_usd, spec.allow_expensive, spec.market)
            if quote["over_ceiling"]:
                err("over_ceiling", "uncapped worst-case cost $%.6f exceeds ceiling $%.6f" % (quote["cost_usd"], quote["ceiling_usd"]))
            if spec.mode == "queued" and not quote["queueing_supported"]:
                err("queueing_unsupported", "%s does not support queueing in %s (GCP code 3): use --direct or another zone" % (quote["family"], quote["region"]))
            if not quote["hardware_verified"]:
                warnings.append("zone %s is not in the hardware map: capacity unverified" % spec.zone)
            if spec.ceiling_usd is None:
                warnings.append("no --ceiling-usd given: cost is not capped by a ceiling")
        except Refusal as exc:
            err(exc.reason, str(exc))
    extra: Dict[str, Any] = {}
    if gate is not None:
        gate_errors, gate_warnings, extra = gate(quote["_exact"] if quote else None)
        errors.extend(gate_errors)
        warnings.extend(gate_warnings)
    if not errors and smoke_cmd:
        try:
            done = subprocess.run(shlex.split(smoke_cmd), capture_output=True, text=True, timeout=smoke_timeout)
            if done.returncode != 0:
                err("smoke_failed", "smoke command exited %d: %s" % (done.returncode, (done.stdout + done.stderr).strip()[-300:]))
        except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
            err("smoke_failed", "smoke command could not complete: %s" % exc)
    return dict({"ok": not errors, "errors": errors, "warnings": warnings, "cost": public_quote(quote) if quote else None, "_quote": quote}, **extra)


STARTUP_TEMPLATE = r'''#!/bin/bash
set -u
shutdown -h +@@TTL@@ "tpu-iac: ttl expired" || true
export TPU_IAC_TTL_MIN=@@TTL@@
export TPU_IAC_PROJECT=@@PROJECT@@
export TPU_IAC_ZONE=@@ZONE@@
export TPU_IAC_QR=@@QR@@
export TPU_IAC_NODE=@@NODE@@
export TPU_IAC_BUCKET=@@BUCKET@@
export TPU_IAC_EXP=@@EXP@@
export TPU_IAC_TYPE=@@TYPE@@
export TPU_IAC_LOCAL_XLA_CACHE=/var/tmp/xla-cache-local
tpu_iac_log() { echo "[tpu-iac $(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"; }
tpu_iac_sync_up() {
  [ -n "${JAX_COMPILATION_CACHE_DIR:-}" ] && [ -d "$TPU_IAC_LOCAL_XLA_CACHE" ] || return 0
  gcloud storage rsync -r "$TPU_IAC_LOCAL_XLA_CACHE" "$JAX_COMPILATION_CACHE_DIR" >/dev/null 2>&1 || true
}
tpu_iac_self_delete() {
  tpu_iac_log "self-delete"
  tpu_iac_sync_up || true
  if [ -n "$TPU_IAC_QR" ]; then
    gcloud compute tpus queued-resources delete "$TPU_IAC_QR" --project="$TPU_IAC_PROJECT" --zone="$TPU_IAC_ZONE" --force --quiet || true
  fi
  gcloud compute tpus tpu-vm delete "$TPU_IAC_NODE" --project="$TPU_IAC_PROJECT" --zone="$TPU_IAC_ZONE" --quiet || true
  shutdown -h now || true
}
@@SETUP@@
@@JAXVER@@
export JAX_COMPILATION_CACHE_DIR="gs://${TPU_IAC_BUCKET}/xla-cache/${TPU_IAC_EXP}/${TPU_IAC_TYPE}/${TPU_IAC_JAX_VER}"
mkdir -p "$TPU_IAC_LOCAL_XLA_CACHE"
gcloud storage rsync -r "$JAX_COMPILATION_CACHE_DIR" "$TPU_IAC_LOCAL_XLA_CACHE" >/dev/null 2>&1 || true
setsid nohup bash -c "$(declare -f tpu_iac_log tpu_iac_sync_up tpu_iac_self_delete); sleep @@SD_DELAY@@; tpu_iac_self_delete" >>/var/log/tpu-iac-selfdelete.log 2>&1 &
setsid nohup bash -c "$(declare -f tpu_iac_sync_up); while true; do sleep @@SYNC@@; tpu_iac_sync_up; done" >>/var/log/tpu-iac-xla-sync.log 2>&1 &
tpu_iac_log "sanity: libtpu / jax.devices()"
if ! python3 -c 'import sys, jax; d = jax.devices(); print(d); sys.exit(0 if d and all(x.platform == "tpu" for x in d) else 1)'; then
  tpu_iac_log "sanity failed"
  tpu_iac_self_delete
  exit 1
fi
@@PAYLOAD@@
tpu_iac_self_delete
'''


def normalize_bucket(bucket: str) -> str:
    """Strip one optional leading gs:// and trailing slashes so callers can pass either form."""
    b = (bucket or "").strip()
    if b.startswith("gs://"):
        b = b[len("gs://"):]
    return b.rstrip("/")


def build_startup_script(spec: Spec, ttl_min: int, project: str, bucket: str) -> str:
    exp = spec.exp or spec.name
    bucket = normalize_bucket(bucket)
    setup = "bash -c %s || { tpu_iac_log 'setup failed'; tpu_iac_self_delete; exit 1; }" % shlex.quote(spec.setup_cmd) if spec.setup_cmd else ":"
    if spec.jax_version == "auto":
        jaxver = "TPU_IAC_JAX_VER=\"$(python3 -c 'import sys, jax; sys.stdout.write(jax.__version__)' 2>/dev/null || echo unknown)\"; export TPU_IAC_JAX_VER"
    else:
        jaxver = "export TPU_IAC_JAX_VER=%s" % shlex.quote(spec.jax_version)
    payload = "bash -lc %s || tpu_iac_log \"payload exited $?\"" % shlex.quote(spec.payload) if spec.payload else "tpu_iac_log 'no payload: idling until self-delete'; sleep infinity"
    values = {
        "TTL": str(int(ttl_min)), "PROJECT": shlex.quote(project), "ZONE": shlex.quote(spec.zone), "QR": shlex.quote(spec.qr),
        "NODE": shlex.quote(spec.node), "BUCKET": shlex.quote(bucket), "EXP": shlex.quote(exp), "TYPE": shlex.quote(spec.tpu_type),
        "SETUP": setup, "JAXVER": jaxver, "SD_DELAY": str(max(int(ttl_min) * 60 - 90, 30)), "SYNC": str(SYNC_INTERVAL_S), "PAYLOAD": payload,
    }
    script = STARTUP_TEMPLATE
    for key, value in values.items():
        script = script.replace("@@%s@@" % key, value)
    return script


def label_string(spec: Spec, ttl_min: int) -> str:
    return "ttl-min=%d,tpu-iac=1,exp=%s" % (ttl_min, spec.exp or spec.name)


def build_plan(spec: Spec, pricing: Dict[str, Any], now: dt.datetime, expiry: Optional[dt.datetime], quote: Dict[str, Any], dry_run: bool) -> Dict[str, Any]:
    project = spec.project or ("<GCP_PROJECT_ID>" if dry_run else "")
    bucket = normalize_bucket(spec.bucket or "") or ("<GCS_BUCKET>" if dry_run else "")
    if not project or not bucket:
        raise Refusal("GCP_PROJECT_ID and GCS_BUCKET (or --project/--bucket) are required for a real launch", "env_missing")
    if not NAME_RE.match(spec.name or ""):
        raise Refusal("--name must match %s" % NAME_RE.pattern, "bad_name")
    if spec.exp and not NAME_RE.match(spec.exp):
        raise Refusal("--exp must match %s" % NAME_RE.pattern, "bad_name")
    if not JAX_VER_RE.match(spec.jax_version):
        raise Refusal("bad --jax-version", "bad_jax_version")
    ttl = int(spec.ttl_min or 0)
    remaining = int(math.floor((expiry - now).total_seconds() / 60)) if expiry is not None else None
    requested = spec.queue_wait_min if spec.queue_wait_min is not None else DEFAULT_QUEUE_WAIT_MIN
    if spec.mode == "queued":
        wait = requested if remaining is None else min(requested, remaining - ttl)
        if wait < 1:
            raise Refusal("only %d min until credit expiry: cannot fit ttl %d + queue wait" % (remaining, ttl), "credit_expiry")
    else:
        wait = 0
    family = quote["family"]
    runtime = spec.runtime_version or pricing["families"][family]["runtime_version"]
    startup_path = state_dir() / "startup" / (spec.name + ".sh")
    labels = label_string(spec, ttl)
    common = ["--project=" + project, "--zone=" + spec.zone, "--accelerator-type=" + spec.tpu_type]
    tail = ["--spot", "--internal-ips", "--labels=" + labels, "--metadata-from-file=startup-script=" + str(startup_path), "--async"]
    if spec.mode == "queued":
        create = (["compute", "tpus", "queued-resources", "create", spec.qr] + common[:2] + ["--node-id=" + spec.node]
                  + common[2:] + ["--runtime-version=" + runtime, "--spot", "--internal-ips", "--valid-until-duration=%dm" % wait,
                                 "--labels=" + labels, "--metadata-from-file=startup-script=" + str(startup_path), "--async"])
    else:
        create = ["compute", "tpus", "tpu-vm", "create", spec.node] + common + ["--version=" + runtime] + tail
    deadline_s = (wait + ttl + WATCHDOG_GRACE_MIN) * 60
    return {
        "mode": spec.mode, "name": spec.name, "qr": spec.qr or None, "node": spec.node, "project": project, "bucket": bucket,
        "zone": spec.zone, "type": spec.tpu_type, "runtime_version": runtime, "ttl_min": ttl,
        "requested_wait_min": requested, "effective_wait_min": wait, "wait_clamped": wait < requested,
        "credit_remaining_min": remaining, "credit_expiry": iso(expiry) if expiry is not None else None, "labels": labels,
        "create_argv": create, "startup_path": str(startup_path),
        "startup_script": build_startup_script(spec, ttl, project, bucket),
        "xla_cache_dir": "gs://%s/xla-cache/%s/%s/%s" % (bucket, spec.exp or spec.name, spec.tpu_type, spec.jax_version),
        "deadline_s": deadline_s, "cost": public_quote(quote),
        "teardown_argv": ["teardown", "--project", project, "--zone", spec.zone, "--name", spec.qr or spec.node] + (["--queued"] if spec.qr else []),
    }


def watchdog_argv(plan: Dict[str, Any], run_id: str, deadline_epoch: float) -> List[str]:
    argv = [sys.executable, "-m", "tpu_iac", "watchdog", "--project", plan["project"], "--zone", plan["zone"],
            "--node", plan["node"], "--run-id", run_id, "--deadline-epoch", repr(deadline_epoch)]
    if plan["qr"]:
        argv += ["--qr", plan["qr"]]
    return argv


def spawn_watchdog(argv: Sequence[str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(log_path), "ab") as log:
        env = dict(os.environ)
        pkg_parent = str(Path(__file__).resolve().parent.parent)
        env["PYTHONPATH"] = pkg_parent + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        proc = subprocess.Popen(list(argv), stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True, env=env)
    return proc.pid


def watchdog(
    project: str,
    zone: str,
    qr: Optional[str],
    node: str,
    deadline_epoch: float,
    poll_s: float = 120,
    retry_s: float = 60,
    max_attempts: int = 30,
    gcloud: Optional[Callable[..., Proc]] = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.time,
    on_ready: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Layer 2: detached; deletes at the deadline; only confirmed NOT_FOUND counts as gone.

    ON_READY is called once with the first observed ACTIVE/READY state (including one last look right before the
    deadline delete), so a no-wait launch that really ran is recorded as ready before it is torn down and settled.
    """
    gcloud = gcloud or run_gcloud
    gone_streak = 0
    ready_state: Optional[str] = None

    def observe() -> List[str]:
        nonlocal ready_state
        seen = [describe("qr", project, zone, qr, gcloud)] if qr else []
        seen.append(describe("vm", project, zone, node, gcloud))
        if ready_state is None:
            for status, detail in seen:
                if status == "EXISTS" and detail in QR_OK:
                    ready_state = detail
                    if on_ready is not None:
                        on_ready(detail)
                    break
        return [status for status, _ in seen]

    while clock() < deadline_epoch:
        statuses = observe()
        gone_streak = gone_streak + 1 if all(s == "GONE" for s in statuses) else 0
        if gone_streak >= 2:
            return {"result": "gone_early", "attempts": 0, "ready_observed": ready_state}
        sleep(max(min(poll_s, deadline_epoch - clock()), 0))
    if ready_state is None:
        observe()
    for attempt in range(1, max_attempts + 1):
        outcome = delete_targets(project, zone, qr, node, gcloud)
        if outcome["confirmed_gone"]:
            return {"result": "deleted", "attempts": attempt, "detail": outcome, "ready_observed": ready_state}
        sleep(retry_s)
    return {"result": "unconfirmed", "attempts": max_attempts, "ready_observed": ready_state}


def run_watchdog(
    project: str,
    zone: str,
    qr: Optional[str],
    node: str,
    run_id: str,
    deadline_epoch: float,
    ledger: Optional[Any] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Watchdog plus its ledger effects: readiness is recorded against RUN_ID, settlement targets RUN_ID."""
    outcome = watchdog(project, zone, qr, node, deadline_epoch,
                       on_ready=lambda state: ledger_mark_ready(run_id or None, ledger, name=node, source="watchdog", observed_state=state),
                       **kwargs)
    if outcome["result"] in ("deleted", "gone_early"):
        ledger_settle(node, "watchdog_" + outcome["result"], ledger, run_id=run_id or None)
    else:
        ledger_append({"event": "teardown_unconfirmed", "run_id": run_id, "ts": iso(utcnow()), "name": node, "source": "watchdog"}, ledger)
    return outcome


QR_OK = ("ACTIVE", "READY")
QR_BAD = ("FAILED", "SUSPENDED", "SUSPENDING", "PREEMPTED", "TERMINATED", "DELETING")


def poll_state(
    project: str,
    zone: str,
    name: str,
    kind: str,
    timeout_min: float,
    interval_s: float = 30,
    gcloud: Optional[Callable[..., Proc]] = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.time,
) -> Dict[str, Any]:
    gcloud = gcloud or run_gcloud
    deadline = clock() + timeout_min * 60
    last = ""
    while True:
        status, detail = describe(kind, project, zone, name, gcloud)
        if status == "EXISTS":
            last = detail
            if detail in QR_OK:
                return {"outcome": "ready", "state": detail}
            if detail in QR_BAD:
                return {"outcome": "failed", "state": detail}
        elif status == "GONE":
            return {"outcome": "failed", "state": "GONE"}
        if clock() >= deadline:
            return {"outcome": "timeout", "state": last or status}
        sleep(interval_s)


def execute_launch(
    plan: Dict[str, Any],
    spec: Spec,
    quote: Dict[str, Any],
    gcloud: Optional[Callable[..., Proc]] = None,
    spawn: Optional[Callable[[Sequence[str], Path], int]] = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.time,
    wait: bool = True,
    interval_s: float = 30,
) -> Dict[str, Any]:
    """Reserve spend, create, arm the watchdog, poll. Any failure or interrupt tears down (EXIT-trap layer).

    ``wait=False`` is submission-only: a successful create returns ``state="SUBMITTED"``, ``ready=False`` and
    ``ok=False`` (``ok`` means hardware confirmed ACTIVE/READY). The reservation stays open; readiness is recorded
    later by ``poll`` or the watchdog and the watchdog settles it by run id.
    """
    gcloud = gcloud or run_gcloud
    spawn = spawn or spawn_watchdog
    run = {"run_id": uuid.uuid4().hex, "node": plan["node"], "qr": plan["qr"], "project": plan["project"]}
    ledger_reserve(quote, run)
    atomic_write(Path(plan["startup_path"]), plan["startup_script"], 0o700)
    result: Dict[str, Any] = {"run_id": run["run_id"], "name": plan["node"], "qr": plan["qr"], "state": None, "ok": False,
                              "ready": False, "submitted": False, "owner_label": "%s=%s" % (OWNER_LABEL, run["run_id"])}
    armed = False
    keep = False
    # "ambiguous" until the create call returns: an interrupt or exception mid-call may have been accepted.
    submission = "ambiguous"
    try:
        created = gcloud(with_owner_label(plan["create_argv"], run["run_id"]), 900)
        if created.rc != 0:
            submission = classify_create_failure(created.rc, created.err)
            result["create_failure"] = submission
            result["error"] = "create failed rc=%s: %s" % (created.rc, created.err.strip()[:300])
            return result
        submission = "accepted"
        result["submitted"] = True
        deadline = clock() + plan["deadline_s"]
        pid = spawn(watchdog_argv(plan, run["run_id"], deadline), state_dir() / "watchdog" / (plan["name"] + ".log"))
        result["watchdog_pid"] = pid
        armed = True
        if not wait:
            result["state"] = "SUBMITTED"
            result["status"] = "submission_only"
            result["note"] = "create accepted; hardware NOT confirmed. Run `tpu-iac poll` (records readiness) or let the watchdog observe it."
            keep = True
            return result
        kind = "qr" if plan["qr"] else "vm"
        polled = poll_state(plan["project"], plan["zone"], plan["qr"] or plan["node"], kind,
                            plan["effective_wait_min"] + 5 if plan["qr"] else 30, interval_s, gcloud, sleep, clock)
        result["state"] = polled["state"]
        result["outcome"] = polled["outcome"]
        if polled["outcome"] == "ready":
            ledger_mark_ready(run["run_id"], source="launch", observed_state=polled["state"])
            result["ok"] = True
            result["ready"] = True
            keep = True
        return result
    finally:
        if not keep and submission == "accepted":
            # The create was accepted, so the resource is ours by construction: delete by name and verify.
            cleanup = delete_targets(plan["project"], plan["zone"], plan["qr"], plan["node"], gcloud)
            result["teardown"] = cleanup
            if cleanup["confirmed_gone"]:
                # An accepted create may have run, so it is never confirmed zero.
                ledger_settle(plan["node"], "launch_failed", run_id=run["run_id"], confirmed_zero=False)
            else:
                # Never close a reservation on an unconfirmed deletion, armed or not: the resource may still be billing.
                ledger_append({"event": "teardown_unconfirmed", "run_id": run["run_id"], "ts": iso(utcnow()), "name": plan["node"],
                               "armed": armed, "reason": "launch_failed"})
        elif not keep:
            # Rejected, collision, auth or ambiguous: the name may belong to someone else. Delete only resources whose
            # live labels carry this run's ownership label; keep the reservation open whenever ownership is unresolved.
            outcome = resolve_unaccepted_create(plan, run["run_id"], submission, gcloud)
            result["teardown"] = outcome["teardown"]
            if outcome["settle"] is not None:
                ledger_settle(plan["node"], "launch_failed", run_id=run["run_id"], **outcome["settle"])
            else:
                ledger_append({"event": "teardown_unconfirmed", "run_id": run["run_id"], "ts": iso(utcnow()), "name": plan["node"],
                               "armed": armed, "reason": "launch_failed", "create_failure": submission,
                               "ownership": outcome["teardown"]["ownership"]})


# Terminal QR states that keep a reservation record behind after the hardware is gone. WAITING_FOR_RESOURCES, ACCEPTED,
# PROVISIONING and ACTIVE are normal lifecycle states and are never residue.
QR_RESIDUAL_STATES = ("SUSPENDED", "PREEMPTED")


def paired_vm_name(qr_name: str, first_spec: Dict[str, Any]) -> Optional[str]:
    """The VM a QR was created for: the spec's nodeId, else this tool's `<node>-qr` naming. None when it cannot be told."""
    node_id = first_spec.get("nodeId") if isinstance(first_spec, dict) else None
    if isinstance(node_id, str) and node_id:
        return node_id
    if qr_name.endswith("-qr") and len(qr_name) > 3:
        return qr_name[:-3]
    return None


def diagnose_residual_qr(qr: Dict[str, Any], paired: Optional[str], vm_inventory: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Read-only. ``vm_inventory`` is the zone's VM name->state map, or None when that VM list failed (never absence)."""
    entry = {"name": qr["name"], "zone": qr["zone"], "state": qr["state"], "paired_vm": paired, "paired_vm_state": None}
    if vm_inventory is None:
        entry["paired_vm_status"] = "unknown"
        entry["diagnosis"] = "VM inventory for this zone failed, so absence of the paired VM is NOT confirmed"
    elif paired is None:
        entry["paired_vm_status"] = "unknown"
        entry["diagnosis"] = "paired VM name cannot be derived (no nodeId, name does not end in -qr)"
    elif paired in vm_inventory:
        entry["paired_vm_status"] = "present"
        entry["paired_vm_state"] = vm_inventory[paired]
        entry["diagnosis"] = "paired VM still exists; the VM is the billing resource, review it before touching the QR"
    else:
        entry["paired_vm_status"] = "absent_confirmed"
        entry["diagnosis"] = "VM list succeeded and the paired VM is absent: residual QR record with no hardware"
    entry["action"] = "review only; audit-live never deletes (use `teardown` after a human decision)"
    return entry


def parse_inventory_list(text: Optional[str]) -> Tuple[Optional[List[Dict[str, Any]]], str]:
    """Strictly parse a ``gcloud ... list --format=json`` payload; fails closed.

    Returns ``(items, "")`` only for a JSON list whose entries are all objects with a non-empty string ``name`` (an empty
    ``[]`` is the one valid empty inventory). Anything else returns ``(None, reason)`` so the caller records an error and the
    zone stays ``unknown``: blank output, ``{}``, ``null``, ``[{}]``, non-object or nameless entries, malformed JSON.
    Absence may only be inferred from a successful, well-formed list.
    """
    if not isinstance(text, str) or not text.strip():
        return None, "empty list output"
    try:
        data = json.loads(text)
    except (ValueError, RecursionError):
        return None, "unparseable list output"
    if not isinstance(data, list):
        return None, "unexpected list output shape"
    for item in data:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str) or not item["name"].strip():
            return None, "unexpected list output shape"
    return data, ""


def audit_live(
    project: str,
    pricing: Dict[str, Any],
    zones: Sequence[str],
    gcloud: Optional[Callable[..., Proc]] = None,
) -> Dict[str, Any]:
    """Read-only scan: only `list` calls. Reports VMs/QRs, live vs optimal $/hr, and policy violations.

    ``residual_qrs`` is a diagnostic, not a violation: SUSPENDED/PREEMPTED QRs classified by their paired VM as
    ``absent_confirmed`` (VM list succeeded, node absent), ``present`` or ``unknown`` (a failed VM list is never absence).
    """
    gcloud = gcloud or run_gcloud
    nodes, qrs, violations, errors, unknown = [], [], [], {}, []
    vm_inventory: Dict[str, Dict[str, Any]] = {}  # zone -> {vm name: state}, only for zones whose VM list succeeded
    qr_pairs: List[Any] = []
    live_hr = Decimal(0)
    optimal_hr = Decimal(0)
    for zone in zones:
        region = zone_region(zone)
        for kind, base in (("vm", ["compute", "tpus", "tpu-vm", "list"]), ("qr", ["compute", "tpus", "queued-resources", "list"])):
            proc = gcloud(base + ["--project=" + project, "--zone=" + zone, "--format=json"], 120)
            if proc.rc != 0:
                errors["%s:%s" % (zone, kind)] = proc.err.strip()[:200]
                continue
            items, bad = parse_inventory_list(proc.out)
            if items is None:
                errors["%s:%s" % (zone, kind)] = bad
                continue
            if kind == "vm":
                vm_inventory[zone] = {str(i.get("name", "")).rsplit("/", 1)[-1]: i.get("state") for i in items if isinstance(i, dict)}
            for item in items:
                if kind == "qr":
                    specs = (item.get("tpu") or {}).get("nodeSpec")
                    first = specs[0] if isinstance(specs, list) and specs and isinstance(specs[0], dict) else {}
                    spec_node = first.get("node") if isinstance(first.get("node"), dict) else {}
                    sched = spec_node.get("schedulingConfig") or {}
                    net = spec_node.get("networkConfig") or {}
                    labels = spec_node.get("labels") or item.get("labels") or {}
                    entry = {"name": str(item.get("name", "")).rsplit("/", 1)[-1], "zone": zone,
                             "state": (item.get("state") or {}).get("state"), "accelerator_type": spec_node.get("acceleratorType"),
                             "spot": bool("spot" in item or "bestEffort" in item or sched.get("spot") or sched.get("preemptible")),
                             "labels": labels,
                             "ext_ip": bool(net.get("enableExternalIps"))}
                    entry["ttl_min_label"] = labels.get("ttl-min") if isinstance(labels, dict) else None
                    rec = None
                    try:
                        family, _, _ = parse_type(pricing, entry["accelerator_type"] or "")
                        rec = pricing["rates"][family].get(region)
                    except Refusal:
                        pass
                    entry["trap"] = bool(rec and rec.get("status") != "ok")
                    entry["live_usd_hr"] = 0.0  # queued/waiting resources are not billing; excluded from live totals
                    qrs.append(entry)
                    if entry["state"] in QR_RESIDUAL_STATES:
                        qr_pairs.append((entry, paired_vm_name(entry["name"], first)))
                    if not spec_node or rec is None:
                        unknown.append({"kind": "unreadable_qr", "name": entry["name"], "zone": zone,
                                        "reason": "no readable node spec" if not spec_node else "unknown accelerator type or region price"})
                    for code, bad in (("trap_region", entry["trap"]), ("ext_ip", entry["ext_ip"]),
                                      ("missing_ttl_label", bool(spec_node) and not entry["ttl_min_label"]),
                                      ("not_spot", bool(spec_node) and not entry["spot"])):
                        if bad:
                            violations.append({"kind": code, "name": entry["name"], "zone": zone, "resource": "queued_resource"})
                    continue
                endpoints = item.get("networkEndpoints") or []
                sched = item.get("schedulingConfig") or {}
                entry = {"name": str(item.get("name", "")).rsplit("/", 1)[-1], "zone": zone, "state": item.get("state"),
                         "accelerator_type": item.get("acceleratorType"), "spot": bool(sched.get("spot") or sched.get("preemptible")),
                         "labels": item.get("labels") or {},
                         "ext_ip": any(((ep.get("accessConfig") or {}).get("externalIp")) for ep in endpoints)}
                entry["ttl_min_label"] = entry["labels"].get("ttl-min")
                try:
                    family, _, chips = parse_type(pricing, entry["accelerator_type"] or "")
                    rec = pricing["rates"][family].get(region)
                except Refusal:
                    family, chips, rec = None, 0, None
                billing = entry["state"] in ("READY", "CREATING", "STARTING", "RESTARTING")
                market = "spot" if entry["spot"] else "ondemand"
                entry["trap"] = bool(rec and rec.get("status") != "ok")
                entry["live_usd_hr"] = money(Decimal(rec[market]) * chips) if (rec and billing) else 0.0
                best = best_rate(pricing, family, "spot") if family else None
                entry["optimal_usd_hr"] = money(best * chips) if (best and billing) else 0.0
                live_hr += Decimal(str(entry["live_usd_hr"]))
                optimal_hr += Decimal(str(entry["optimal_usd_hr"]))
                nodes.append(entry)
                for code, bad in (("trap_region", entry["trap"]), ("ext_ip", entry["ext_ip"]),
                                  ("missing_ttl_label", not entry["ttl_min_label"]), ("not_spot", not entry["spot"])):
                    if bad:
                        violations.append({"kind": code, "name": entry["name"], "zone": zone})
    residual_qrs = [diagnose_residual_qr(q, paired, vm_inventory.get(q["zone"])) for q, paired in qr_pairs]
    return {"nodes": nodes, "queued_resources": qrs, "violations": violations, "errors": errors, "unknown": unknown,
            "residual_qrs": residual_qrs,
            "totals": {"live_usd_hr": money(live_hr), "optimal_usd_hr": money(optimal_hr), "excess_usd_hr": money(live_hr - optimal_hr)}}


def split_csv(text: Optional[str]) -> List[str]:
    return [part.strip() for part in (text or "").split(",") if part.strip()]


def emit(args: argparse.Namespace, payload: Any, lines: Callable[[Any], str]) -> None:
    print(dumps(payload) if getattr(args, "json", False) else lines(payload))


def add_launch_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", help="JSON launch config; CLI flags override it")
    p.add_argument("--type", dest="tpu_type")
    p.add_argument("--zone")
    p.add_argument("--ttl-min", type=int)
    p.add_argument("--name")
    p.add_argument("--exp")
    p.add_argument("--project")
    p.add_argument("--bucket")
    p.add_argument("--runtime-version")
    p.add_argument("--queue-wait-min", type=int)
    p.add_argument("--direct", action="store_true", default=None)
    p.add_argument("--payload-cmd")
    p.add_argument("--setup-cmd")
    p.add_argument("--jax-version")
    p.add_argument("--transfer-gib", type=Decimal)
    p.add_argument("--ceiling-usd", type=Decimal)
    p.add_argument("--allow-expensive-zone", action="store_true", default=None)
    p.add_argument("--on-demand", action="store_true", default=None)
    p.add_argument("--smoke-cmd")
    p.add_argument("--smoke-timeout", type=int, default=300)
    p.add_argument("--now", help="ISO time override; honored only with --dry-run")
    p.add_argument("--credit-expiry", help="ISO time; also TPU_IAC_CREDIT_EXPIRY. Unset = no expiry clamp")
    p.add_argument("--pricing")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--json", action="store_true")


def spec_from_args(args: argparse.Namespace, pricing: Dict[str, Any]) -> Spec:
    cfg: Dict[str, Any] = {}
    if getattr(args, "config", None):
        try:
            cfg = json.loads(Path(args.config).read_text(encoding="utf-8"), parse_float=Decimal)
        except (OSError, ValueError) as exc:
            raise Refusal("cannot read --config: %s" % exc, "bad_config")

    def pick(attr: str, key: str, default: Any = None) -> Any:
        value = getattr(args, attr, None)
        return value if value is not None else cfg.get(key, default)

    tpu_type = pick("tpu_type", "type", "")
    zone = pick("zone", "zone", None)
    if not zone and tpu_type:
        found = build_ladder(pricing, tpu_type)
        if not found:
            raise Refusal("no safe zone for %s" % tpu_type, "no_zone")
        zone = found[0]["zone"]
    ceiling = pick("ceiling_usd", "ceiling_usd")
    spec = Spec(
        tpu_type=tpu_type, zone=zone or "", ttl_min=pick("ttl_min", "ttl_min"), name=pick("name", "name", "") or "",
        exp=pick("exp", "exp", "") or "", project=pick("project", "project") or os.environ.get("GCP_PROJECT_ID", ""),
        bucket=pick("bucket", "bucket") or os.environ.get("GCS_BUCKET", ""), runtime_version=pick("runtime_version", "runtime_version", "") or "",
        queue_wait_min=pick("queue_wait_min", "queue_wait_min"), mode="direct" if pick("direct", "direct", False) else "queued",
        payload=pick("payload_cmd", "payload_cmd", "") or "", setup_cmd=pick("setup_cmd", "setup_cmd", "") or "",
        jax_version=pick("jax_version", "jax_version", "auto") or "auto", transfer_gib=Decimal(str(pick("transfer_gib", "transfer_gib", 0) or 0)),
        ceiling_usd=None if ceiling is None else Decimal(str(ceiling)), allow_expensive=bool(pick("allow_expensive_zone", "allow_expensive_zone", False)),
        market="ondemand" if pick("on_demand", "on_demand", False) else "spot",
    )
    spec.labels = {"ttl-min": str(spec.ttl_min)} if spec.ttl_min is not None else {}
    return spec


def command_line_str(argv: Sequence[str]) -> str:
    return "gcloud " + " ".join(shlex.quote(a) for a in argv)


def cmd_price(args: argparse.Namespace) -> int:
    pricing = load_pricing(args.pricing)
    quote = price_quote(pricing, args.tpu_type, args.zone, args.ttl_min, args.transfer_gib, args.ceiling_usd, args.allow_expensive_zone,
                        "ondemand" if args.on_demand else "spot")
    out = public_quote(quote)
    emit(args, out, lambda q: "%s in %s (%d chips): $%.6f = %.6f/chip-hr x %d chips x %s min + $%.6f transfer%s%s" % (
        q["type"], q["zone"], q["chips"], q["cost_usd"], q["rate_usd_per_chip_hr"], q["chips"], q["ttl_min"], q["transfer_usd"],
        " (%.2fx optimal)" % q["vs_optimal"] if q["vs_optimal"] and q["vs_optimal"] > 1 else "", " OVER CEILING" if q["over_ceiling"] else ""))
    return EXIT_CEILING if quote["over_ceiling"] else EXIT_OK


def cmd_refresh(args: argparse.Namespace) -> int:
    outcome = refresh_pricing(args.pricing, args.out, allow_missing=args.allow_missing)
    print(dumps(outcome))
    return EXIT_OK


def cmd_ladder(args: argparse.Namespace) -> int:
    pricing = load_pricing(args.pricing)
    entries = build_ladder(pricing, args.tpu_type, split_csv(args.exclude_zones), args.allow_expensive_zone)
    if not entries:
        raise Refusal("no safe zones left for %s" % args.tpu_type, "no_zone")
    emit(args, entries, lambda es: "\n".join(e["zone"] for e in es))
    return EXIT_OK


def finish_preflight(report: Dict[str, Any], args: argparse.Namespace) -> int:
    public = {k: v for k, v in report.items() if not k.startswith("_")}
    emit(args, public, lambda r: "\n".join(
        ["preflight " + ("OK" if r["ok"] else "REFUSED")] + ["  refuse[%s]: %s" % (e["code"], e["message"]) for e in r["errors"]]
        + ["  warn: " + w for w in r["warnings"]] + (["  cost: $%.6f (reserved, uncapped)" % r["cost"]["cost_usd"]] if r["cost"] else [])))
    return EXIT_OK if report["ok"] else EXIT_REFUSED


def cmd_preflight(args: argparse.Namespace) -> int:
    pricing = load_pricing(args.pricing)
    warnings: List[str] = []
    now = check_now(args.now, args.dry_run, warnings)
    expiry = resolve_expiry(args.credit_expiry, pricing)
    raw = args.gcloud_cmd or (Path(args.gcloud_cmd_file).read_text(encoding="utf-8") if args.gcloud_cmd_file else None)
    if raw:
        spec = parse_gcloud_command(raw)
        spec.ceiling_usd = args.ceiling_usd
        spec.allow_expensive = bool(args.allow_expensive_zone)
        spec.transfer_gib = args.transfer_gib or Decimal(0)
        clamp = False
    else:
        spec = spec_from_args(args, pricing)
        clamp = True
    gate = None
    if args.workload_pattern is not None or args.min_factory_roi is not None or args.expected_savings_usd is not None:
        from tpu_iac import roi

        def gate(cost_usd: Optional[Decimal]) -> Tuple[List[Dict[str, str]], List[str], Dict[str, Any]]:
            return roi.preflight_gate(cost_usd, args.workload_pattern, args.has_cpu_comparator, args.allow_tpu_override,
                                      args.min_factory_roi, args.expected_savings_usd)

    report = preflight_checks(spec, pricing, now, expiry, clamp, args.smoke_cmd, args.smoke_timeout, gate)
    report["warnings"] = warnings + report["warnings"]
    return finish_preflight(report, args)


def cmd_plan_launch(args: argparse.Namespace, launch: bool) -> int:
    dry = args.dry_run or not launch
    args.dry_run = dry
    pricing = load_pricing(args.pricing)
    warnings: List[str] = []
    now = check_now(args.now, dry, warnings)
    expiry = resolve_expiry(args.credit_expiry, pricing)
    spec = spec_from_args(args, pricing)
    report = preflight_checks(spec, pricing, now, expiry, True, args.smoke_cmd, args.smoke_timeout)
    report["warnings"] = warnings + report["warnings"]
    if not report["ok"]:
        return finish_preflight(report, args)
    quote = report["_quote"]
    plan = build_plan(spec, pricing, now, expiry, quote, dry)
    if dry:
        out = dict(plan, dry_run=True, gcloud_calls=0, preflight=report["warnings"],
                   create_command=command_line_str(plan["create_argv"]), teardown_command="tpu-iac " + " ".join(plan["teardown_argv"]))
        emit(args, out, lambda p: "\n".join([
            "PLAN (dry-run, zero gcloud calls): %s %s in %s, ttl %d min, reserved $%.6f uncapped" % (p["mode"], p["type"], p["zone"], p["ttl_min"], p["cost"]["cost_usd"]),
            ("queue wait: %d min%s (credit expiry %s, %d min left)" % (p["effective_wait_min"], " (clamped)" if p["wait_clamped"] else "", p["credit_expiry"], p["credit_remaining_min"]) if p["credit_expiry"] else "queue wait: %d min (no credit expiry set)" % p["effective_wait_min"]),
            "xla cache: " + p["xla_cache_dir"], p["create_command"], "teardown: " + p["teardown_command"]]))
        return EXIT_OK
    result = execute_launch(plan, spec, quote, wait=not getattr(args, "no_wait", False), interval_s=args.poll_interval_s)
    result["cost"] = plan["cost"]
    emit(args, result, lambda r: "launch %s: %s" % (
        "ok" if r["ok"] else ("SUBMITTED (not ready)" if r.get("status") == "submission_only" else "FAILED"), r.get("state") or r.get("error")))
    if result["ok"] or result.get("status") == "submission_only":
        return EXIT_OK
    return EXIT_TIMEOUT if result.get("outcome") == "timeout" else EXIT_ERROR


def cmd_poll(args: argparse.Namespace) -> int:
    project = args.project or os.environ.get("GCP_PROJECT_ID", "")
    if not project:
        raise Refusal("--project or GCP_PROJECT_ID required", "env_missing")
    if args.run_id:
        bind_reservation(args.run_id, project=project, zone=args.zone, name=args.name)
    polled = poll_state(project, args.zone, args.name, "vm" if args.vm else "qr", args.timeout_min, args.interval_s)
    if polled["outcome"] == "ready":
        polled["ledger_recorded"] = ledger_mark_ready(args.run_id or None, name=args.name, source="poll", observed_state=polled["state"])
    print(dumps(polled) if args.json else "%s %s" % (polled["outcome"], polled["state"]))
    return {"ready": EXIT_OK, "timeout": EXIT_TIMEOUT}.get(polled["outcome"], EXIT_ERROR)


def cmd_teardown(args: argparse.Namespace) -> int:
    project = args.project or os.environ.get("GCP_PROJECT_ID", "") or ("<GCP_PROJECT_ID>" if args.dry_run else "")
    if not project:
        raise Refusal("--project or GCP_PROJECT_ID required", "env_missing")
    if bool(args.name) == bool(args.prefix):
        raise Refusal("give exactly one of --name or --prefix", "bad_args")
    run_id = getattr(args, "run_id", "") or None
    if run_id and args.prefix:
        raise Refusal("--run-id names one reservation and cannot be combined with --prefix", "bad_args")
    if args.prefix:
        if len(args.prefix) < 4:
            raise Refusal("--prefix must be at least 4 characters", "bad_prefix")
        if not args.yes:
            raise Refusal("--prefix wipes every matching resource: pass --yes", "needs_yes")
        if args.dry_run:
            print("dry-run: would list and delete QRs and VMs starting with %r in %s (0 gcloud calls)" % (args.prefix, args.zone))
            return EXIT_OK
        results = []
        for kind, base in (("qr", ["compute", "tpus", "queued-resources", "list"]), ("vm", ["compute", "tpus", "tpu-vm", "list"])):
            proc = run_gcloud(base + ["--project=" + project, "--zone=" + args.zone, "--format=json"], 120)
            if proc.rc != 0:
                raise Refusal("list failed: %s" % proc.err.strip()[:200], "list_failed", EXIT_ERROR)
            names = [str(i.get("name", "")).rsplit("/", 1)[-1] for i in json.loads(proc.out or "[]")]
            for item in [n for n in names if n.startswith(args.prefix)]:
                node = item[:-3] if (kind == "qr" and item.endswith("-qr")) else (None if kind == "qr" else item)
                results.append(delete_targets(project, args.zone, item if kind == "qr" else None, node if kind == "qr" or node else None))
        print(dumps(results) if args.json else "prefix teardown: %d resources processed" % len(results))
        return EXIT_OK if all(r["confirmed_gone"] for r in results) else EXIT_ERROR
    qr = args.name if args.queued else None
    node = (args.node_id or (args.name[:-3] if args.name.endswith("-qr") else args.name)) if args.queued else args.name
    if run_id:
        bind_reservation(run_id, project=None if project == "<GCP_PROJECT_ID>" else project, zone=args.zone, node=node, qr=qr)
    if args.dry_run:
        cmds = []
        if qr:
            cmds.append(["compute", "tpus", "queued-resources", "delete", qr, "--project=" + project, "--zone=" + args.zone, "--force", "--quiet"])
        cmds.append(["compute", "tpus", "tpu-vm", "delete", node, "--project=" + project, "--zone=" + args.zone, "--quiet"])
        payload = {"dry_run": True, "gcloud_calls": 0, "commands": [command_line_str(c) for c in cmds]}
        emit(args, payload, lambda p: "\n".join(p["commands"]))
        return EXIT_OK
    outcome = delete_targets(project, args.zone, qr, node)
    if outcome["confirmed_gone"]:
        ledger_settle(node, "teardown", run_id=run_id)
    else:
        ledger_append({"event": "teardown_unconfirmed", "run_id": run_id, "ts": iso(utcnow()), "name": node, "detail": outcome})
    emit(args, outcome, lambda o: "teardown: qr=%s vm=%s%s" % (o["qr"], o["vm"], "" if o["confirmed_gone"] else " (NOT confirmed gone)"))
    return EXIT_OK if outcome["confirmed_gone"] else EXIT_ERROR


def cmd_watchdog(args: argparse.Namespace) -> int:
    outcome = run_watchdog(args.project, args.zone, args.qr, args.node, args.run_id, args.deadline_epoch,
                           poll_s=args.poll_s, retry_s=args.retry_s, max_attempts=args.max_attempts)
    print(dumps(outcome, None))
    return EXIT_OK if outcome["result"] != "unconfirmed" else EXIT_ERROR


def cmd_audit(args: argparse.Namespace) -> int:
    project = args.project or os.environ.get("GCP_PROJECT_ID", "")
    if not project:
        raise Refusal("--project or GCP_PROJECT_ID required", "env_missing")
    pricing = load_pricing(args.pricing)
    zones = split_csv(args.zones) or list(pricing.get("audit_zones") or pricing["zones"].keys())
    report = audit_live(project, pricing, zones)
    emit(args, report, lambda r: "\n".join(
        ["%d VMs, %d QRs, live $%.4f/hr vs optimal $%.4f/hr" % (len(r["nodes"]), len(r["queued_resources"]), r["totals"]["live_usd_hr"], r["totals"]["optimal_usd_hr"])]
        + ["  %s %s %s %s $%.4f/hr" % (n["name"], n["zone"], n["state"], n["accelerator_type"], n["live_usd_hr"]) for n in r["nodes"]]
        + ["  VIOLATION %s: %s (%s)" % (v["kind"], v["name"], v["zone"]) for v in r["violations"]]
        + ["  RESIDUE %s: %s (%s) state=%s paired_vm=%s" % (q["paired_vm_status"], q["name"], q["zone"], q["state"], q["paired_vm"]) for q in r["residual_qrs"]]))
    return EXIT_CEILING if (args.fail_on_violation and report["violations"]) else EXIT_OK


def cmd_ledger(args: argparse.Namespace) -> int:
    rows = ledger_read()
    reserved = sum(Decimal(str(r["reserved_usd"])) for r in rows if r.get("event") == "reserved")
    actual = sum(Decimal(str(r["actual_est_usd"])) for r in rows if r.get("event") == "settled")
    unobserved = sum(1 for r in rows if r.get("event") == "settled" and r.get("usage") == "unobserved")
    summary = {"path": str(ledger_path()), "records": len(rows), "reserved_usd": money(reserved), "actual_est_usd": money(actual),
               "open_reservations": len(open_reservations(rows)), "unobserved_usage": unobserved}
    from tpu_iac import roi

    summary.update(roi.ledger_summary(rows))
    emit(args, summary, lambda s: "%(records)d records, reserved $%(reserved_usd).6f, actual est $%(actual_est_usd).6f, %(open_reservations)d open, %(unobserved_usage)d unobserved-usage (%(path)s)" % s
         + "".join(", %s=%s" % (k, s[k]) for k in ("failed_create_usd", "validated_improvements_per_usd", "invalid_ledger_fields") if k in s))
    return EXIT_OK


def cmd_route(args: argparse.Namespace) -> int:
    from tpu_iac import roi

    try:
        spec = roi.load_spec(args.spec) if args.spec is not None else {}
        report = roi.route(
            args.pattern if args.pattern is not None else spec.get("pattern"),
            args.compile_share_est if args.compile_share_est is not None else spec.get("compile_share_est"),
            args.has_cpu_comparator or spec.get("has_cpu_comparator", False),
            args.allow_tpu_override or spec.get("allow_tpu_override", False),
            args.strict or spec.get("strict", False),
        )
    except roi.RoiError as exc:
        raise Refusal(str(exc), exc.reason)
    emit(args, report, lambda r: "\n".join(
        ["route %s: %s -> %s (%s)" % ("OK" if r["ok"] else "REFUSED", r["pattern"], r["placement"], r["reason"])]
        + ["  refuse[%s]: %s" % (e["code"], e["message"]) for e in r["errors"]] + ["  warn: " + w for w in r["warnings"]]))
    return EXIT_OK if report["ok"] else EXIT_REFUSED


def cmd_roi(args: argparse.Namespace) -> int:
    from tpu_iac import roi

    priced = (args.accelerator, args.zone, args.ttl_min)
    if sum((args.tpu_compute_usd is not None, any(v is not None for v in priced), args.ledger is not None)) != 1:
        raise Refusal("give exactly one TPU compute source: --tpu-compute-usd, --accelerator/--zone/--ttl-min or --ledger", "compute_source")
    compute: Any = args.tpu_compute_usd
    source = "direct"
    failed, improvements = args.failed_alloc_usd, args.validated_improvements
    warnings: List[str] = []
    try:
        if any(v is not None for v in priced):
            if not all(priced):
                raise Refusal("--accelerator, --zone and --ttl-min are required together", "compute_source")
            quote = price_quote(load_pricing(args.pricing), args.accelerator, args.zone, roi.number(args.ttl_min, "ttl-min"),
                                allow_expensive=args.allow_expensive_zone)
            compute, source = quote["_exact"], "pricing"
        elif args.ledger is not None:
            costs = roi.ledger_costs(roi.read_ledger_strict(args.ledger))
            if not costs["compute_rows"]:
                raise Refusal("--ledger has no reserved or settled rows: TPU compute cost is unknown", "bad_ledger")
            compute, source = costs["tpu_compute_usd"], "ledger"
            for label, key in (("open reservations", "open_reserved_usd"), ("unobserved runs", "unobserved_reserved_usd")):
                if costs[key]:
                    warnings.append("tpu compute includes $%.6f reserved for %s (upper bound)" % (costs[key], label))
            if costs["failed_create_usd"] is not None:
                if failed is None:
                    failed = costs["failed_create_usd"]
                else:
                    warnings.append("--failed-alloc-usd overrides the ledger's failed_create_usd $%.6f" % costs["failed_create_usd"])
            if improvements is None:
                improvements = costs["validated_improvements"]
        report = roi.evaluate(
            compute, args.compile_overhead_usd, failed, args.eval_usd, args.verification_usd,
            args.expected_savings_usd, args.decode_work_ratio, args.baseline_cost_per_1m_tokens, args.lifetime_tokens_millions,
            improvements, args.trials_per_min, args.min_factory_roi, args.min_validated_per_usd,
        )
    except roi.RoiError as exc:
        raise Refusal(str(exc), exc.reason)
    report["tpu_compute_source"] = source
    report["warnings"] = warnings + report["warnings"]

    def show(value: Any) -> str:
        return "n/a" if value is None else str(value)

    emit(args, report, lambda r: "\n".join(
        ["roi " + ("OK" if r["ok"] else "REFUSED"),
         "  all-in offline cost: $%.6f (tpu %.6f [%s] + compile %.6f + failed alloc %.6f + eval %.6f + verification %.6f)" % (
             r["all_in_offline_cost_usd"], r["tpu_compute_usd"], r["tpu_compute_source"], r["compile_overhead_usd"],
             r["failed_alloc_usd"], r["eval_usd"], r["verification_usd"]),
         "  factory ROI: %s (expected lifetime savings USD: %s)" % (show(r["factory_roi"]), show(r["expected_lifetime_inference_savings_usd"])),
         "  search productivity (validated improvements per USD): " + show(r["search_productivity_per_usd"]),
         "  secondary, non-gating: trials_per_min=" + show(r["secondary_non_gating"]["trials_per_min"])]
        + ["  refuse[%s]: %s" % (e["code"], e["message"]) for e in r["violations"]] + ["  warn: " + w for w in r["warnings"]]))
    return EXIT_OK if report["ok"] else EXIT_REFUSED



def cmd_feedback_receipt(args: argparse.Namespace) -> int:
    metrics: Dict[str, Any] = {}
    if args.metrics_json:
        mp = Path(args.metrics_json)
        raw = mp.read_text(encoding="utf-8") if mp.is_file() else args.metrics_json
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise Refusal("invalid_metrics", "--metrics-json must decode to a JSON object")
        metrics = parsed
    try:
        receipt = feedback.build_observation_receipt(
            run_id=args.run_id,
            theory_id=args.theory_id,
            round_index=int(args.round),
            zone=args.zone,
            accelerator=args.accelerator,
            spot=not bool(args.non_spot),
            wall_sec=float(args.wall_sec),
            uncapped_cost_usd=float(args.cost_usd),
            budget_cap_usd=float(args.budget_cap_usd),
            teardown_verified_zero=bool(args.teardown_verified_zero),
            not_found_readings=int(args.not_found_readings),
            gamma_violations=int(args.gamma_violations),
            heldout_lift=float(args.heldout_lift),
            metrics=metrics,
            artifact_uri=args.artifact_uri or "",
        )
    except ValueError as exc:
        raise Refusal("invalid_feedback_args", str(exc)) from exc

    if args.ledger_out:
        feedback.append_observation_receipt(Path(args.ledger_out), receipt)

    if args.json:
        print(json.dumps(receipt, indent=2, sort_keys=True))
    else:
        status = "ELIGIBLE" if receipt["promotion_eligible"] else "HOLD"
        print(
            "AODL_OBSERVATION[%s] run=%s theory=%s round=%d lift=%+.4f cost=$%.4f/$%.2f teardown_zero=%s hint=%s"
            % (
                status,
                receipt["run_id"],
                receipt["theory_id"],
                receipt["round_index"],
                receipt["heldout_lift"],
                receipt["uncapped_cost_usd"],
                receipt["budget_cap_usd"],
                receipt["teardown_verified_zero"],
                receipt["next_round_hint"],
            )
        )
    if args.strict and not receipt["promotion_eligible"]:
        return 2
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tpu-iac", description="Fail-closed Cloud TPU Spot and Queued Resource IaC engine")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("price", help="exact uncapped worst-case cost")
    p.add_argument("--type", dest="tpu_type", required=True)
    p.add_argument("--zone", required=True)
    p.add_argument("--ttl-min", type=Decimal, required=True)
    p.add_argument("--transfer-gib", type=Decimal, default=Decimal(0))
    p.add_argument("--ceiling-usd", type=Decimal)
    p.add_argument("--allow-expensive-zone", action="store_true")
    p.add_argument("--on-demand", action="store_true")
    p.add_argument("--pricing")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_price)

    p = sub.add_parser("refresh-pricing", help="update rates from the live Billing Catalog")
    p.add_argument("--pricing")
    p.add_argument("--out")
    p.add_argument("--allow-missing", action="store_true")
    p.set_defaults(fn=cmd_refresh)

    p = sub.add_parser("ladder", help="price-sorted safe zones")
    p.add_argument("--type", dest="tpu_type", required=True)
    p.add_argument("--exclude-zones")
    p.add_argument("--allow-expensive-zone", action="store_true")
    p.add_argument("--pricing")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_ladder)

    p = sub.add_parser("preflight", help="validate a launch config or raw gcloud command")
    add_launch_args(p)
    p.add_argument("--gcloud-cmd")
    p.add_argument("--gcloud-cmd-file")
    p.add_argument("--workload-pattern", help="refuse CPU/MLX workload patterns on TPU (see `route`)")
    p.add_argument("--has-cpu-comparator", action="store_true")
    p.add_argument("--allow-tpu-override", action="store_true")
    p.add_argument("--min-factory-roi", help="refuse when expected savings / this launch's cost is lower")
    p.add_argument("--expected-savings-usd")
    p.set_defaults(fn=cmd_preflight)

    for name, is_launch in (("plan", False), ("launch", True)):
        p = sub.add_parser(name, help=("create the QR" if is_launch else "dry-run plan, zero gcloud calls"))
        add_launch_args(p)
        p.add_argument("--no-wait", action="store_true")
        p.add_argument("--poll-interval-s", type=float, default=30)
        p.set_defaults(fn=(lambda a: cmd_plan_launch(a, True)) if is_launch else (lambda a: cmd_plan_launch(a, False)))

    p = sub.add_parser("poll", help="wait for a QR (or VM) to become ACTIVE/READY")
    p.add_argument("--project")
    p.add_argument("--zone", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--vm", action="store_true")
    p.add_argument("--timeout-min", type=float, default=35)
    p.add_argument("--interval-s", type=float, default=30)
    p.add_argument("--run-id", default="", help="reservation to record readiness against (default: newest open one for --name)")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_poll)

    p = sub.add_parser("teardown", help="exact targeted deletion")
    p.add_argument("--project")
    p.add_argument("--zone", required=True)
    p.add_argument("--name")
    p.add_argument("--queued", action="store_true")
    p.add_argument("--node-id")
    p.add_argument("--run-id", default="", help="settle exactly this reservation (default: newest open one for the node name)")
    p.add_argument("--prefix")
    p.add_argument("--yes", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_teardown)

    p = sub.add_parser("watchdog", help="detached deadline deleter (spawned by launch)")
    p.add_argument("--project", required=True)
    p.add_argument("--zone", required=True)
    p.add_argument("--qr")
    p.add_argument("--node", required=True)
    p.add_argument("--run-id", default="")
    p.add_argument("--deadline-epoch", type=float, required=True)
    p.add_argument("--poll-s", type=float, default=120)
    p.add_argument("--retry-s", type=float, default=60)
    p.add_argument("--max-attempts", type=int, default=30)
    p.set_defaults(fn=cmd_watchdog)

    p = sub.add_parser("audit-live", help="read-only scan for live TPUs and violations")
    p.add_argument("--project")
    p.add_argument("--zones")
    p.add_argument("--pricing")
    p.add_argument("--fail-on-violation", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_audit)

    p = sub.add_parser("ledger", help="spend ledger totals")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_ledger)

    p = sub.add_parser("route", help="TPU / CPU / Apple Silicon MLX placement advice")
    p.add_argument("--pattern", help="workload pattern, e.g. dense_matmul or lp_kkt_polish")
    p.add_argument("--spec", help="JSON file or inline JSON object; CLI flags override it")
    p.add_argument("--compile-share-est", help="estimated compile time / run time, 0..1 (warns above 0.35)")
    p.add_argument("--has-cpu-comparator", action="store_true")
    p.add_argument("--allow-tpu-override", action="store_true")
    p.add_argument("--strict", action="store_true", help="exit 2 for a CPU/MLX pattern unless override AND comparator")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_route)

    p = sub.add_parser("roi", help="Factory ROI and search productivity calculator and gate")
    p.add_argument("--tpu-compute-usd")
    p.add_argument("--accelerator", help="TPU type priced from pricing.json, e.g. v6e-8")
    p.add_argument("--zone")
    p.add_argument("--ttl-min")
    p.add_argument("--allow-expensive-zone", action="store_true")
    p.add_argument("--pricing")
    p.add_argument("--ledger", help="JSONL spend ledger; every row in the file is counted")
    for flag in ("--compile-overhead-usd", "--failed-alloc-usd", "--eval-usd", "--verification-usd", "--expected-savings-usd"):
        p.add_argument(flag)
    p.add_argument("--decode-work-ratio", help="optimized / baseline decode work (0.6 saves 40%%)")
    p.add_argument("--baseline-cost-per-1m-tokens")
    p.add_argument("--lifetime-tokens-millions")
    p.add_argument("--validated-improvements")
    p.add_argument("--trials-per-min", help="reported only; never gates")
    p.add_argument("--min-factory-roi")
    p.add_argument("--min-validated-per-usd")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_roi)

    p = sub.add_parser("feedback-receipt", help="emit fail-closed aodl.tpu_observation.v1 receipt for AODL loops")
    p.add_argument("--run-id", required=True)
    p.add_argument("--theory-id", required=True)
    p.add_argument("--round", type=int, default=0)
    p.add_argument("--zone", required=True)
    p.add_argument("--accelerator", required=True)
    p.add_argument("--non-spot", action="store_true")
    p.add_argument("--wall-sec", type=float, default=0.0)
    p.add_argument("--cost-usd", type=float, default=0.0)
    p.add_argument("--budget-cap-usd", type=float, default=10.0)
    p.add_argument("--teardown-verified-zero", action="store_true")
    p.add_argument("--not-found-readings", type=int, default=0)
    p.add_argument("--gamma-violations", type=int, default=0)
    p.add_argument("--heldout-lift", type=float, default=0.0)
    p.add_argument("--metrics-json", help="path to metrics JSON file or inline JSON object")
    p.add_argument("--artifact-uri", default="")
    p.add_argument("--ledger-out", help="optional JSONL file to flock-append the receipt")
    p.add_argument("--strict", action="store_true", help="exit 2 when promotion_eligible is false")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_feedback_receipt)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.fn(args))
    except Refusal as exc:
        print("REFUSED[%s]: %s" % (exc.reason, exc), file=sys.stderr)
        return exc.code


if __name__ == "__main__":
    sys.exit(main())
