"""Workload placement (TPU / CPU / Apple Silicon MLX) and the Factory ROI economic gate.

Pure stdlib, Python 3.9+, zero cloud calls. cli.py owns argparse, pricing and exit codes; this module must not
import it. Missing or malformed inputs fail closed: an unprovable gate is a violated gate.
"""
from __future__ import annotations

import json
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

TPU = "tpu"
CPU = "cpu"
MLX = "apple_silicon_mlx"

_DENSE = "dense fixed-shape work that stays busy on a TPU and amortizes XLA compilation"
_HOST = "irregular, branch-heavy or exact-arithmetic work that leaves a TPU idle"
_APPLE = "packed-weight behaviour has to be measured on the Apple Silicon MLX target"
PATTERNS: Dict[str, Tuple[str, str]] = {
    "batched_calibration": (TPU, _DENSE),
    "dense_matmul": (TPU, _DENSE),
    "batched_discrete_enum": (TPU, _DENSE),
    "full_model_ste": (TPU, _DENSE),
    "homogeneous_eval": (TPU, _DENSE),
    "irregular_constrained": (CPU, _HOST),
    "lp_kkt_polish": (CPU, _HOST),
    "exact_certification": (CPU, _HOST),
    "branch_heavy_search": (CPU, _HOST),
    "orchestration": (CPU, _HOST),
    "mlx_packed_inference": (MLX, _APPLE),
    "mlx_goodput_eval": (MLX, _APPLE),
    "mlx_parity_check": (MLX, _APPLE),
}

COMPILE_SHARE_WARN = Decimal("0.35")
MAX_MAGNITUDE = Decimal("1e18")
SPEC_BOOL_KEYS = ("has_cpu_comparator", "allow_tpu_override", "strict")
SPEC_KEYS = ("pattern", "compile_share_est", "model", "notes") + SPEC_BOOL_KEYS
COST_KEYS = ("tpu_compute_usd", "compile_overhead_usd", "failed_alloc_usd", "eval_usd", "verification_usd")


class RoiError(ValueError):
    """Bad or insufficient input; the CLI turns it into a refusal (exit 2)."""

    def __init__(self, message: str, reason: str) -> None:
        super().__init__(message)
        self.reason = reason


def number(value: Any, name: str, minimum: Optional[Decimal] = Decimal(0)) -> Decimal:
    """Parse a finite Decimal no smaller than MINIMUM (None: any sign). Booleans, NaN and infinity are refused."""
    try:
        if isinstance(value, bool):
            raise InvalidOperation
        parsed = Decimal(str(value))
    except InvalidOperation:
        raise RoiError("%s must be a number, got %r" % (name, value), "bad_number")
    if not parsed.is_finite() or abs(parsed) > MAX_MAGNITUDE:
        raise RoiError("%s must be a finite number, got %r" % (name, value), "bad_number")
    if minimum is not None and parsed < minimum:
        raise RoiError("%s must be >= %s, got %s" % (name, minimum, parsed), "bad_number")
    return parsed


def _optional(value: Any, name: str, minimum: Optional[Decimal] = Decimal(0)) -> Optional[Decimal]:
    return None if value is None else number(value, name, minimum)


def _usd(value: Decimal) -> float:
    return float(value.quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP))


def _ratio(value: Optional[Decimal]) -> Optional[float]:
    return None if value is None else round(float(value), 6)


def load_spec(text: str) -> Dict[str, Any]:
    """Read a routing spec: inline JSON (starts with '{') or a path to a JSON file. Unknown keys are refused."""
    try:
        raw = text if text.lstrip().startswith("{") else Path(text).read_text(encoding="utf-8")
        spec = json.loads(raw, parse_float=Decimal)
    except (OSError, ValueError) as exc:
        raise RoiError("cannot read --spec: %s" % exc, "bad_spec")
    if not isinstance(spec, dict):
        raise RoiError("--spec must be a JSON object", "bad_spec")
    unknown = sorted(set(spec) - set(SPEC_KEYS))
    if unknown:
        raise RoiError("unknown --spec keys: %s (known: %s)" % (", ".join(unknown), ", ".join(SPEC_KEYS)), "bad_spec")
    for key in SPEC_BOOL_KEYS:
        if key in spec and not isinstance(spec[key], bool):
            raise RoiError("--spec %s must be true or false" % key, "bad_spec")
    return spec


def route(
    pattern: Any,
    compile_share_est: Any = None,
    has_cpu_comparator: bool = False,
    allow_tpu_override: bool = False,
    strict: bool = False,
) -> Dict[str, Any]:
    """Deterministic placement advice. A CPU/MLX pattern moves to TPU only with the override AND a CPU comparator.

    STRICT treats the call as a gate in front of TPU spend: a CPU/MLX pattern without both is refused.
    """
    if not isinstance(pattern, str) or pattern not in PATTERNS:
        raise RoiError("unknown workload pattern %r (known: %s)" % (pattern, ", ".join(PATTERNS)), "unknown_pattern")
    recommended, reason = PATTERNS[pattern]
    share = _optional(compile_share_est, "compile-share-est")
    if share is not None and share > 1:
        raise RoiError("compile-share-est is a fraction in 0..1, got %s" % share, "bad_number")
    off_tpu = recommended != TPU
    override = off_tpu and allow_tpu_override and has_cpu_comparator
    refused = strict and off_tpu and not override
    errors: List[Dict[str, str]] = []
    warnings: List[str] = []
    if refused:
        errors.append({"code": "wrong_placement", "message": "%s belongs on %s, not tpu: --strict needs both "
                       "--allow-tpu-override and --has-cpu-comparator" % (pattern, recommended)})
    if override:
        warnings.append("tpu override: %s is recommended for %s; compare the result against the CPU comparator" % (pattern, recommended))
    elif off_tpu and allow_tpu_override:
        warnings.append("--allow-tpu-override ignored without --has-cpu-comparator")
    if share is not None and share > COMPILE_SHARE_WARN:
        warnings.append("estimated compile share %s exceeds %s: compilation would dominate a short TPU run "
                        "(reuse the XLA cache or batch more work per compile)" % (share, COMPILE_SHARE_WARN))
    return {
        "ok": not refused, "pattern": pattern, "recommended_placement": recommended,
        "placement": TPU if override else recommended, "reason": reason, "strict": bool(strict),
        "override_applied": bool(override), "has_cpu_comparator": bool(has_cpu_comparator),
        "compile_share_est": _ratio(share), "errors": errors, "warnings": warnings,
    }


def read_ledger_strict(path: Any) -> List[Dict[str, Any]]:
    """Unlike the lenient ledger reader, refuse a missing file or any unreadable row: a skipped row hides spend."""
    target = Path(path)
    try:
        text = target.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise RoiError("cannot read --ledger: %s" % exc, "bad_ledger")
    rows = []
    for index, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line, parse_float=Decimal)
        except ValueError:
            row = None
        if not isinstance(row, dict):
            raise RoiError("--ledger line %d is not a JSON object" % index, "bad_ledger")
        rows.append(row)
    return rows


def ledger_costs(rows: List[Dict[str, Any]], strict: bool = True) -> Dict[str, Any]:
    """Conservative spend from ledger rows.

    TPU compute is ``actual_est_usd`` of settled runs, except that an open reservation, or a run settled as
    ``unobserved`` (execution unknown, not proven zero), counts its full ``reserved_usd``. ``failed_create_usd``
    and ``validated_improvements`` are optional per-row increments on any row; they are None when no row has them.
    With STRICT false, unreadable values are skipped and counted in ``invalid_fields``.
    """
    invalid = 0

    def read(row: Dict[str, Any], key: str) -> Optional[Decimal]:
        nonlocal invalid
        try:
            return number(row.get(key), "ledger " + key)
        except RoiError:
            if strict:
                raise
            invalid += 1
            return None

    settled = {str(r.get("run_id")) for r in rows if r.get("event") == "settled"}
    compute, open_reserved, unobserved = Decimal(0), Decimal(0), Decimal(0)
    compute_rows = 0
    extras: Dict[str, Optional[Decimal]] = {"failed_create_usd": None, "validated_improvements": None}
    for row in rows:
        event = row.get("event")
        if event == "settled":
            value = read(row, "actual_est_usd") or Decimal(0)
            if row.get("usage") == "unobserved":
                bound = max(value, read(row, "reserved_usd") or Decimal(0))
                unobserved += bound - value
                value = bound
            compute += value
            compute_rows += 1
        elif event == "reserved" and str(row.get("run_id")) not in settled:
            value = read(row, "reserved_usd") or Decimal(0)
            open_reserved += value
            compute += value
            compute_rows += 1
        for key in extras:
            if row.get(key) is not None:
                value = read(row, key)
                if value is not None:
                    extras[key] = (extras[key] or Decimal(0)) + value
    return dict(extras, tpu_compute_usd=compute, compute_rows=compute_rows, open_reserved_usd=open_reserved,
                unobserved_reserved_usd=unobserved, invalid_fields=invalid)


def ledger_summary(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Extra `ledger` keys, present only when rows carry the matching fields.

    ``validated_improvements_per_usd`` divides the rows' improvements by TPU compute plus failed creates (compile,
    eval and verification spend are not in the ledger; use `roi` for the all-in figure). Without improvement
    counts, the latest row that states the ratio itself is surfaced.
    """
    costs = ledger_costs(rows, strict=False)
    out: Dict[str, Any] = {}
    invalid = costs["invalid_fields"]
    failed = costs["failed_create_usd"]
    if failed is not None:
        out["failed_create_usd"] = _usd(failed)
    improvements = costs["validated_improvements"]
    if improvements is not None:
        spent = costs["tpu_compute_usd"] + (failed or Decimal(0))
        if spent > 0:
            out["validated_improvements_per_usd"] = _ratio(improvements / spent)
    else:
        for row in rows:
            if row.get("validated_improvements_per_usd") is not None:
                try:
                    out["validated_improvements_per_usd"] = _ratio(number(row["validated_improvements_per_usd"], "ratio"))
                except RoiError:
                    invalid += 1
    if invalid:
        out["invalid_ledger_fields"] = invalid
    return out


def expected_savings(
    expected_savings_usd: Any = None,
    decode_work_ratio: Any = None,
    baseline_cost_per_1m_tokens: Any = None,
    lifetime_tokens_millions: Any = None,
) -> Tuple[Optional[Decimal], Optional[str]]:
    """Lifetime inference savings: given directly, or ``baseline $/1M x lifetime M tokens x (1 - ratio)``.

    ``decode_work_ratio`` is optimized decode work / baseline decode work: 0.6 saves 40%; above 1 loses money.
    """
    derived = (decode_work_ratio, baseline_cost_per_1m_tokens, lifetime_tokens_millions)
    given = sum(v is not None for v in derived)
    if expected_savings_usd is not None:
        if given:
            raise RoiError("give --expected-savings-usd or the token-derivation flags, not both", "bad_savings")
        return number(expected_savings_usd, "expected-savings-usd", None), "direct"
    if not given:
        return None, None
    if given != len(derived):
        raise RoiError("derived savings need --decode-work-ratio, --baseline-cost-per-1m-tokens and "
                       "--lifetime-tokens-millions together", "bad_savings")
    ratio = number(decode_work_ratio, "decode-work-ratio")
    if ratio <= 0:
        raise RoiError("decode-work-ratio must be positive", "bad_number")
    baseline = number(baseline_cost_per_1m_tokens, "baseline-cost-per-1m-tokens")
    tokens = number(lifetime_tokens_millions, "lifetime-tokens-millions")
    return baseline * tokens * (Decimal(1) - ratio), "derived"


def _roi_violation(savings: Optional[Decimal], cost: Optional[Decimal], minimum: Decimal) -> Optional[Dict[str, str]]:
    if savings is None or cost is None or cost <= 0:
        return {"code": "factory_roi_unavailable", "message": "--min-factory-roi needs expected savings and a positive cost"}
    if savings < minimum * cost:
        return {"code": "factory_roi_below_min", "message": "factory ROI %.6f is below the minimum %s" % (savings / cost, minimum)}
    return None


def evaluate(
    tpu_compute_usd: Any,
    compile_overhead_usd: Any = None,
    failed_alloc_usd: Any = None,
    eval_usd: Any = None,
    verification_usd: Any = None,
    expected_savings_usd: Any = None,
    decode_work_ratio: Any = None,
    baseline_cost_per_1m_tokens: Any = None,
    lifetime_tokens_millions: Any = None,
    validated_improvements: Any = None,
    trials_per_min: Any = None,
    min_factory_roi: Any = None,
    min_validated_per_usd: Any = None,
) -> Dict[str, Any]:
    """All-in offline cost, Factory ROI, search productivity and the two optional fail-closed gates."""
    raw = dict(zip(COST_KEYS, (tpu_compute_usd, compile_overhead_usd, failed_alloc_usd, eval_usd, verification_usd)))
    costs = {key: number(0 if value is None else value, key) for key, value in raw.items()}
    total = sum(costs.values(), Decimal(0))
    savings, source = expected_savings(expected_savings_usd, decode_work_ratio, baseline_cost_per_1m_tokens, lifetime_tokens_millions)
    improvements = _optional(validated_improvements, "validated-improvements")
    trials = _optional(trials_per_min, "trials-per-min")
    min_roi = _optional(min_factory_roi, "min-factory-roi")
    min_validated = _optional(min_validated_per_usd, "min-validated-per-usd")
    roi = savings / total if savings is not None and total > 0 else None
    productivity = improvements / total if improvements is not None and total > 0 else None
    violations: List[Dict[str, str]] = []
    warnings: List[str] = []
    if min_roi is not None:
        bad = _roi_violation(savings, total, min_roi)
        if bad:
            violations.append(bad)
    if min_validated is not None:
        if productivity is None:
            violations.append({"code": "search_productivity_unavailable",
                               "message": "--min-validated-per-usd needs --validated-improvements and a positive cost"})
        elif improvements < min_validated * total:
            violations.append({"code": "search_productivity_below_min", "message": "%.6f validated improvements per USD "
                               "is below the minimum %s" % (productivity, min_validated)})
    assumed_zero = [key for key, value in raw.items() if value is None]
    if assumed_zero:
        warnings.append("not given, counted as $0 (ratios may be optimistic): %s" % ", ".join(assumed_zero))
    if total <= 0:
        warnings.append("all-in offline cost is $0: ratios are undefined")
    if savings is not None and savings < 0:
        warnings.append("expected savings are negative: the optimized model costs more to serve than the baseline")
    out: Dict[str, Any] = {"ok": not violations}
    out.update((key, _usd(value)) for key, value in costs.items())
    out.update({
        "all_in_offline_cost_usd": _usd(total),
        "expected_lifetime_inference_savings_usd": None if savings is None else _usd(savings),
        "savings_source": source,
        "factory_roi": _ratio(roi),
        "validated_improvements": None if improvements is None else float(improvements),
        "search_productivity_per_usd": _ratio(productivity),
        "secondary_non_gating": {"trials_per_min": None if trials is None else float(trials), "gating": False},
        "min_factory_roi": None if min_roi is None else float(min_roi),
        "min_validated_per_usd": None if min_validated is None else float(min_validated),
        "violations": violations,
        "warnings": warnings,
    })
    return out


def preflight_gate(
    cost_usd: Optional[Decimal],
    pattern: Optional[str] = None,
    has_cpu_comparator: bool = False,
    allow_tpu_override: bool = False,
    min_factory_roi: Any = None,
    expected_savings_usd: Any = None,
) -> Tuple[List[Dict[str, str]], List[str], Dict[str, Any]]:
    """Routing and ROI checks for `preflight`, which always fronts a TPU launch, so routing is strict.

    COST_USD is this launch's uncapped worst-case cost only, so the ROI here is an upper bound on the all-in ROI.
    Returns (errors, warnings, extra report keys).
    """
    errors: List[Dict[str, str]] = []
    warnings: List[str] = []
    extra: Dict[str, Any] = {}
    try:
        if pattern is not None:
            routed = route(pattern, has_cpu_comparator=has_cpu_comparator, allow_tpu_override=allow_tpu_override, strict=True)
            errors.extend(routed.pop("errors"))
            warnings.extend(routed.pop("warnings"))
            extra["workload_route"] = routed
        minimum = _optional(min_factory_roi, "min-factory-roi")
        savings = _optional(expected_savings_usd, "expected-savings-usd", None)
        if minimum is not None:
            bad = _roi_violation(savings, cost_usd, minimum)
            if bad:
                errors.append(bad)
        if savings is not None and cost_usd is not None and cost_usd > 0:
            extra["factory_roi"] = _ratio(savings / cost_usd)
        if minimum is not None or savings is not None:
            warnings.append("preflight factory ROI counts only this launch's reserved cost: run `tpu-iac roi` for the all-in figure")
    except RoiError as exc:
        errors.append({"code": exc.reason, "message": str(exc)})
    return errors, warnings, extra
