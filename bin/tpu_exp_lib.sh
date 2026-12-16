#!/usr/bin/env bash
# tpu_exp_lib.sh: thin shell wrappers over the tpu-iac CLI (source this file).
#
# Bash 3.2 compatible. All pricing, guardrails, QR create/poll and 4-layer teardown logic lives in the
# Python package; this library only forwards arguments and returns its exit status.
#
#   source bin/tpu_exp_lib.sh
#   tpu_price v6e-8 us-south1-a 60 [extra args]
#   tpu_ladder v6e-8 [extra args]
#   tpu_best_zone v6e-8
#   tpu_preflight --type v6e-8 --zone us-south1-a --ttl-min 60 [extra args]
#   tpu_launch --name NAME --type v6e-8 --ttl-min 60 [--dry-run] [extra args]
#   tpu_qr_create --name NAME --type v6e-8 --ttl-min 60 [extra args]   (SUBMIT ONLY: state SUBMITTED, ready=false)
#   tpu_qr_poll ZONE QR_NAME [timeout-min] [run-id]   (confirms ACTIVE/READY and records it in the ledger)
#   tpu_teardown ZONE NAME [--queued]
#   tpu_audit_live
#   tpu_iac_route --pattern dense_matmul [--strict] [extra args]     (placement advice, zero cloud calls)
#   tpu_iac_roi --tpu-compute-usd X --expected-savings-usd S [extra args]   (ROI gate, zero cloud calls)
#
# Environment: GCP_PROJECT_ID, GCS_BUCKET, TPU_IAC_LEDGER, TPU_IAC_PY (interpreter),
# TPU_IAC_SRC (source tree used when the tpu-iac console script is not installed).
# Exit codes mirror the Python CLI: 0 ok, 1 error, 2 refused, 3 over ceiling, 4 timeout.
#
# tpu_qr_create is submission-only: exit 0 means the create call was ACCEPTED, not that hardware exists. The JSON
# result says state=SUBMITTED, ready=false, ok=false. Capacity can still be rejected or never granted afterwards.
# Use tpu_qr_poll (exit 0 only on ACTIVE/READY) to confirm readiness; the detached watchdog also records readiness
# and always deletes at the deadline, settling the reservation by run id.

TPU_IAC_LIB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
TPU_IAC_PY="${TPU_IAC_PY:-python3}"
TPU_IAC_SRC="${TPU_IAC_SRC:-$TPU_IAC_LIB_DIR/../src}"

tpu_iac() {
  if command -v tpu-iac >/dev/null 2>&1; then
    tpu-iac "$@"
  elif [ -d "$TPU_IAC_SRC/tpu_iac" ]; then
    PYTHONPATH="$TPU_IAC_SRC${PYTHONPATH:+:$PYTHONPATH}" "$TPU_IAC_PY" -m tpu_iac "$@"
  else
    echo "tpu-iac: install the package (pip install -e .) or set TPU_IAC_SRC" >&2
    return 1
  fi
}

tpu_price() {
  local type="$1" zone="$2" ttl="$3"
  shift 3
  tpu_iac price --type "$type" --zone "$zone" --ttl-min "$ttl" "$@"
}

tpu_ladder() {
  local type="$1"
  shift
  tpu_iac ladder --type "$type" "$@"
}

tpu_best_zone() {
  tpu_ladder "$@" | head -n 1
}

tpu_preflight() {
  tpu_iac preflight "$@"
}

tpu_qr_create() {
  tpu_iac launch --no-wait "$@"
}

tpu_qr_poll() {
  local zone="$1" name="$2" timeout="${3:-35}" run_id="${4:-}"
  if [ -n "$run_id" ]; then
    tpu_iac poll --project "${GCP_PROJECT_ID:?GCP_PROJECT_ID is required}" --zone "$zone" --name "$name" --timeout-min "$timeout" --run-id "$run_id"
  else
    tpu_iac poll --project "${GCP_PROJECT_ID:?GCP_PROJECT_ID is required}" --zone "$zone" --name "$name" --timeout-min "$timeout"
  fi
}

tpu_teardown() {
  local zone="$1" name="$2"
  shift 2
  tpu_iac teardown --project "${GCP_PROJECT_ID:?GCP_PROJECT_ID is required}" --zone "$zone" --name "$name" "$@"
}

tpu_audit_live() {
  tpu_iac audit-live --project "${GCP_PROJECT_ID:?GCP_PROJECT_ID is required}" "$@"
}

tpu_ledger() {
  tpu_iac ledger "$@"
}

tpu_launch() {
  tpu_iac launch "$@"
}

tpu_iac_route() {
  tpu_iac route "$@"
}

tpu_iac_roi() {
  tpu_iac roi "$@"
}
