# tpu-iac

Fail-closed Cloud TPU **Spot** and **Queued Resource** IaC. One pure-stdlib Python CLI (3.9+) that prices, launches, audits and tears down TPU experiments with live Billing Catalog pricing, a four-layer teardown, incremental GCS XLA caching, and ready-to-use Terraform / SkyPilot / GKE blueprints.

```bash
pip install -e .            # or: PYTHONPATH=src python3 -m tpu_iac ...
export GCP_PROJECT_ID=my-project GCS_BUCKET=my-bucket     # nothing is hardcoded in the repo

tpu-iac ladder --type v6e-8                                # cheapest safe zones first
tpu-iac price  --type v6e-8 --zone us-south1-a --ttl-min 60 --transfer-gib 50 --ceiling-usd 5
tpu-iac plan   --name exp1 --type v6e-8 --ttl-min 60 --payload-cmd 'python3 train.py'   # zero gcloud calls
tpu-iac launch --name exp1 --type v6e-8 --ttl-min 60 --payload-cmd 'python3 train.py'
tpu-iac audit-live --fail-on-violation
```

Prices live in `src/tpu_iac/pricing.json`, never in code. Run `tpu-iac refresh-pricing` to update them from the Cloud Billing Catalog (service `6F81-5844-456A`).

## Guardrails (enforced, fail closed)

- Spot only, `--internal-ips` only, `ttl-min` label in 1..240.
- Unknown family, unknown region and known capacity/price trap regions are refused (exit 2). `--allow-expensive-zone` overrides a trap.
- The CLI always excludes `asia-northeast1`, `europe-west4` and `us-east5` from quotes and placement for every TPU family. Neither `--allow-expensive-zone` nor custom pricing can override these exclusions. Custom pricing can exclude additional regions with `"status": "forbidden"`.
- Cost is `rate x chips x ttl_min / 60 + transfer`, **uncapped**. A ceiling flags it (exit 3); the number is never clipped.
- Default launch is a Queued Resource with `--valid-until-duration`. `--valid-until-time` is never emitted, and supplying both is refused (the gcloud `SetValidInterval` mutex).
- `--smoke-cmd` runs locally before any cloud call; a non-zero exit is fatal and costs $0.
- Optional credit expiry (below).

Exit codes: 0 ok, 1 runtime error, 2 refused, 3 over ceiling, 4 timeout.

### Optional credit expiry

`credit_expiry` is `null` by default: no clamp. To enforce `queue_wait + ttl <= credit_expiry` (and clamp `--valid-until-duration`), set it any of three ways, highest precedence first:

```bash
tpu-iac plan ... --credit-expiry 2026-12-20T23:59:00Z
export TPU_IAC_CREDIT_EXPIRY=2026-12-20T23:59:00Z
# or set "credit_expiry" in your own pricing file: TPU_IAC_PRICING=/path/pricing.json (or --pricing)
```

Queue wait is clamped, never extended; a TTL that cannot fit is refused.

## Commands

```text
price | ladder | refresh-pricing | preflight | plan | launch | poll | teardown | audit-live | ledger | route | roi
```

`plan` and `launch --dry-run` print the exact create command, startup script path, queue wait and teardown command with zero gcloud calls. `--now` overrides the clock for dry runs only. Omit `--zone` to take the cheapest safe zone from the ladder. Shell wrappers (Bash 3.2): `source bin/tpu_exp_lib.sh` then `tpu_price`, `tpu_best_zone`, `tpu_launch`, `tpu_qr_poll`, `tpu_teardown`, `tpu_audit_live`, `tpu_iac_route`, `tpu_iac_roi`.

## Workload routing and the Factory ROI gate

Decide where a job runs, and whether it pays for itself, before spending on a TPU. Both commands make zero cloud calls.

| Placement | `--pattern` |
|---|---|
| `tpu` | `batched_calibration`, `dense_matmul`, `batched_discrete_enum`, `full_model_ste`, `homogeneous_eval` |
| `cpu` | `irregular_constrained`, `lp_kkt_polish`, `exact_certification`, `branch_heavy_search`, `orchestration` |
| `apple_silicon_mlx` | `mlx_packed_inference`, `mlx_goodput_eval`, `mlx_parity_check` |

```bash
tpu-iac route --spec '{"pattern": "homogeneous_eval", "model": "Qwen/Qwen2.5-7B-Instruct"}' --compile-share-est 0.2
tpu-iac route --pattern lp_kkt_polish --strict        # exit 2: CPU work

# Offline cost of quantizing Qwen/Qwen2.5-7B-Instruct against what it saves in serving.
tpu-iac roi --accelerator v6e-8 --zone us-south1-a --ttl-min 120 \
  --compile-overhead-usd 1 --failed-alloc-usd 0.5 --eval-usd 2 --verification-usd 1 \
  --decode-work-ratio 0.6 --baseline-cost-per-1m-tokens 0.20 --lifetime-tokens-millions 5000 \
  --validated-improvements 3 --min-factory-roi 3 --min-validated-per-usd 0.1

tpu-iac preflight --type v6e-8 --zone us-south1-a --ttl-min 60 --workload-pattern full_model_ste \
  --expected-savings-usd 400 --min-factory-roi 3
```

- `--strict` gates TPU spend: a `cpu` or `apple_silicon_mlx` pattern exits 2 unless **both** `--allow-tpu-override` and `--has-cpu-comparator` are given. `preflight --workload-pattern` always applies this rule.
- `all_in_offline_cost_usd` = TPU compute + compile overhead + failed allocations + eval + verification. Take TPU compute from exactly one of `--tpu-compute-usd`, `--accelerator/--zone/--ttl-min`, or `--ledger FILE`. Other components left out count as $0 and are listed in a warning.
- `factory_roi` = expected lifetime inference savings / all-in cost. Savings come from `--expected-savings-usd`, or `baseline $/1M tokens x lifetime million tokens x (1 - decode work ratio)`, where the ratio is optimized / baseline decode work.
- `search_productivity_per_usd` = validated improvements / all-in cost. `--trials-per-min` is reported as secondary and never gates.
- `--min-factory-roi` and `--min-validated-per-usd` exit 2 when violated, or when the inputs needed to prove them are missing.
- `preflight` only knows this launch's reserved cost, so its ROI is an upper bound; use `roi` for the all-in figure.
- `roi --ledger` counts every row in the file, so use one ledger (`TPU_IAC_LEDGER`) per campaign. Open and `unobserved` runs count at their reserved cost. Rows may carry `failed_create_usd` and `validated_improvements` increments; `tpu-iac ledger` then also reports `failed_create_usd` and `validated_improvements_per_usd`.

## Four-layer teardown

1. **EXIT guard.** `launch` deletes the QR and VM if poll fails, times out, or is interrupted after the create was accepted, then verifies with `describe`. If the create itself failed or its outcome is unknown, it deletes only resources whose live labels carry this run's ownership label (below).
2. **Detached watchdog.** A `start_new_session` process outlives the launcher, deletes at `queue wait + ttl + 5 min` (QR `--force`, then VM) and retries until NOT_FOUND. It needs **two consecutive NOT_FOUND** readings and never treats auth, network, quota or timeout errors as GONE.
3. **Guest self-delete.** The startup script deletes its own QR (`--force`) then VM before the TTL, after a final XLA cache sync.
4. **Guest halt.** `shutdown -h +TTL` is armed first in the startup script. A halted TPU VM still bills, which is why layers 1-3 delete.

## Spend ledger

Append-only JSONL at `~/.local/state/tpu-iac/spend_ledger.jsonl` (override: `TPU_IAC_LEDGER`), written under `flock`. Events: `reserved`, `ready`, `settled`, `teardown_unconfirmed`. A VM that ran is billed at least 60 s and never logged as $0.

- `launch --no-wait` is **submission-only**: it returns `state: SUBMITTED`, `ready: false`, `ok: false` (exit 0 means the create call was accepted, not that hardware exists). Capacity may still be rejected or never granted.
- Readiness (`ACTIVE`/`READY`) is recorded once per run, under the ledger lock, by whichever sees it first: `poll` (`--run-id`, or the newest open reservation for `--name`) or the detached watchdog (which also looks once more just before its deadline delete). A later settle therefore bills a no-wait TPU that ran instead of logging $0.
- Settlement targets the exact `run_id` wherever it is known (`launch`, the watchdog, `teardown --run-id`), so a reused node name cannot charge the wrong run. Without a run id the newest open reservation for the name is used.
- **Run-id binding.** `poll --run-id` and `teardown --run-id` first check the id against the open reservation's recorded `project` (when recorded), `zone`, node and QR, before any cloud call. A mismatch, an unknown or already-settled id, a duplicated id, or `--run-id` combined with `--prefix` is refused (`run_mismatch`, `unknown_run_id`, `run_settled`, `ambiguous_run_id`, `bad_args`) with zero cloud calls. Without `--run-id` the name-based behaviour is unchanged. New reservations record `project`; older rows without it are matched on names and zone only.
- A reservation is only settled once teardown is confirmed (two-`NOT_FOUND` / describe-verified); otherwise a `teardown_unconfirmed` row is appended and the reservation stays open.
- **Ownership label.** Every created QR/VM carries `tpu-iac-run-id=<run_id>` (a valid GCP label value). After a failed or ambiguous create, `launch` reads live labels and deletes a resource only if that label matches the run. A name collision (`ALREADY_EXISTS`) or a timeout that finds someone else's resource deletes nothing. A definite rejection with the targets verified foreign or absent settles `confirmed_zero`; a timeout, auth failure, unreadable `describe` or foreign resource leaves a `teardown_unconfirmed` row and the reservation open.
- `settled.usage` separates `observed` (ready/active/runtime seen), `confirmed_zero` (the create call itself was rejected and deletion confirmed) and `unobserved` (never seen ready, so execution is unknown, not proven zero). `tpu-iac ledger` reports `open_reservations` and `unobserved_usage`.

## XLA compilation cache

The startup script exports `JAX_COMPILATION_CACHE_DIR=gs://<bucket>/xla-cache/<exp>/<type>/<jax_ver>` and runs a `gcloud storage rsync` every 300 s plus once at self-delete, so a preempted Spot VM keeps its compiled graphs. A guest `libtpu` preflight (`jax.devices()`) self-deletes the node if no TPU is visible.

## Pricing traps (live Billing Catalog)

Cheapest safe v6e Spot is `us-south1`; EU is about 3.88x for v6e and `us-south1` is about 2.20x for v5e. The bundled ladders only walk safe zones; `audit-live` flags trap regions, external IPs, missing `ttl-min` labels and non-spot VMs.

## Blueprints

| Path | What |
|---|---|
| `blueprints/terraform` | `provisioning_mode = "queued"` (default): a `terraform_data` plan that enforces preconditions and emits the exact Spot `gcloud ... queued-resources create` command (the `google_tpu_v2_queued_resource` schema lacks spot, labels, metadata and queueing policy). `"vm"`: Spot `google_tpu_v2_vm`, internal IPs, trap-region and v5e-in-us-east1-d preconditions. |
| `blueprints/skypilot` | vLLM-TPU v6e Spot across us-south1-a, us-east1-d, us-central1-a with a persistent `VLLM_XLA_CACHE_PATH`. |
| `blueprints/gke-lws` | GKE `LeaderWorkerSet` (`leaderworkerset.x-k8s.io/v1`) plus a Cluster Toolkit blueprint (`ct6e-standard-4t`, `enable_queued_provisioning: true`). |

All blueprints serve `Qwen/Qwen2.5-7B-Instruct` by default; override with `model_name` / `MODEL_NAME`.

## Tests

```bash
pip install pytest && pytest -q
```

Everything runs offline with a stub `gcloud` and a fake clock: no cloud calls, $0 spend.

## License

MIT
