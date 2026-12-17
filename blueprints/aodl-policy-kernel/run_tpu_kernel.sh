#!/usr/bin/env bash
# Generic parameterized Cloud TPU launcher for an AODL policy optimization kernel.
# Bash 3.2-compatible; zero hardcoded projects, buckets, or private paths.
set -euo pipefail

GCS_BUCKET="${GCS_BUCKET:?set GCS_BUCKET (e.g. gs://my-bucket)}"
THEORY_ID="${THEORY_ID:?set THEORY_ID}"
ROUND_ID="${ROUND_ID:-0}"
DATASET_URI="${DATASET_URI:-${GCS_BUCKET}/aodl-kernel/episodes_tensor.npz}"
OUT_URI="${OUT_URI:-${GCS_BUCKET}/aodl-kernel/runs/${THEORY_ID}/round_${ROUND_ID}}"
KERNEL_CMD="${KERNEL_CMD:-python3 -m evolution_lab.aodl_tpu_kernel search}"

# P0 v6e-8/v5e-32 requirement: raise NOFILE before libtpu/JAX initializes
ulimit -n 65536 2>/dev/null || sudo prlimit --nofile=65536:65536 --pid "$$" 2>/dev/null || true
CUR_NOFILE="$(ulimit -n)"
echo "PREFLIGHT NOFILE=${CUR_NOFILE} theory=${THEORY_ID} round=${ROUND_ID}"
if [ "${CUR_NOFILE}" != "unlimited" ] && [ "${CUR_NOFILE}" -lt 65536 ]; then
  echo "ERROR: NOFILE=${CUR_NOFILE} < 65536 (would OOM/EMFILE libtpu on multi-chip TPU)" >&2
  exit 3
fi

WORK_DIR="/tmp/aodl_kernel_${THEORY_ID}_r${ROUND_ID}"
mkdir -p "${WORK_DIR}/out"
gcloud storage cp "${DATASET_URI}" "${WORK_DIR}/episodes_tensor.npz"

eval "${KERNEL_CMD} --data \"${WORK_DIR}/episodes_tensor.npz\" --out \"${WORK_DIR}/out\""
gcloud storage cp --recursive "${WORK_DIR}/out/*" "${OUT_URI}/"
echo "KERNEL_DONE out_uri=${OUT_URI}"
