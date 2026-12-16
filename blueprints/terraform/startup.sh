#!/usr/bin/env bash
set -euo pipefail
exec > >(tee -a /var/log/tpu_iac_boot.log) 2>&1

_md() { curl -fsS -H "Metadata-Flavor: Google" "http://metadata.google.internal/computeMetadata/v1/$1" 2>/dev/null || true; }
# 0. Runaway fuse FIRST (guest halt after ttl-min, default 90). A halted TPU VM still bills, so step 2 also self-deletes.
TTL_MIN="$(_md instance/attributes/ttl-min)"; TTL_MIN="${TTL_MIN:-90}"
shutdown -h "+${TTL_MIN}" "tpu-iac runaway fuse" || true
TPU_IAC_PROJECT="$(_md project/project-id)"
TPU_IAC_ZONE="$(_md instance/zone)"; TPU_IAC_ZONE="${TPU_IAC_ZONE##*/}"
TPU_IAC_NODE="$(_md instance/attributes/tpu-node-id)"; TPU_IAC_NODE="${TPU_IAC_NODE:-$(hostname)}"
TPU_IAC_QR="$(_md instance/attributes/tpu-qr-name)"
TPU_IAC_GCS_MIRROR="$(_md instance/attributes/model-gcs-mirror)"
XLA_CACHE_URI="$(_md instance/attributes/xla-cache-uri)"
MODEL_NAME="$(_md instance/attributes/model-name)"; MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2.5-7B-Instruct}"

export PATH=/opt/tpu-iac-venv/bin:/usr/local/bin:$PATH
export HF_HUB_ENABLE_HF_TRANSFER=1
export CLOUDSDK_CORE_DISABLE_PROMPTS=1
export CLOUDSDK_STORAGE_THREAD_COUNT=16
export PJRT_DEVICE=TPU
mkdir -p /var/log/tpu-iac "/var/cache/tpu-xla" "/var/cache/tpu-xla/jax" /opt/models/served
MODEL_DIR=/opt/models/served

# 1. Persistent XLA compile cache (cold v6e compile is minutes; a warm cache makes respawns cheap).
if [ -n "$XLA_CACHE_URI" ]; then
  export JAX_COMPILATION_CACHE_DIR="${XLA_CACHE_URI%/}/jax"
  gcloud storage rsync -r -q "${XLA_CACHE_URI%/}/vllm" "/var/cache/tpu-xla" || echo "[tpu-iac-boot] no warm XLA cache yet"
else
  export JAX_COMPILATION_CACHE_DIR="/var/cache/tpu-xla/jax"
fi
export VLLM_XLA_CACHE_PATH="/var/cache/tpu-xla"

# 2. Self-deleting dead-man reaper (armed BEFORE the long install/download): idle >= 20 min once serving, or ceiling 90 min => delete the TPU via API.
cat > /usr/local/bin/tpu-xla-sync.sh <<'SYNCEOF'
#!/usr/bin/env bash
_md() { curl -fsS -H "Metadata-Flavor: Google" "http://metadata.google.internal/computeMetadata/v1/$1" 2>/dev/null || true; }
TPU_IAC_PROJECT="$(_md project/project-id)"
TPU_IAC_ZONE="$(_md instance/zone)"; TPU_IAC_ZONE="${TPU_IAC_ZONE##*/}"
TPU_IAC_NODE="$(_md instance/attributes/tpu-node-id)"; TPU_IAC_NODE="${TPU_IAC_NODE:-$(hostname)}"
TPU_IAC_QR="$(_md instance/attributes/tpu-qr-name)"
TPU_IAC_GCS_MIRROR="$(_md instance/attributes/model-gcs-mirror)"
XLA_CACHE_URI="$(_md instance/attributes/xla-cache-uri)"
[ -n "$XLA_CACHE_URI" ] && gcloud storage rsync -r -q "/var/cache/tpu-xla" "${XLA_CACHE_URI%/}/vllm" || true
SYNCEOF
cat > /usr/local/bin/tpu-self-delete.sh <<'DELEOF'
#!/usr/bin/env bash
set +e
bash /usr/local/bin/tpu-xla-sync.sh
_md() { curl -fsS -H "Metadata-Flavor: Google" "http://metadata.google.internal/computeMetadata/v1/$1" 2>/dev/null || true; }
TPU_IAC_PROJECT="$(_md project/project-id)"
TPU_IAC_ZONE="$(_md instance/zone)"; TPU_IAC_ZONE="${TPU_IAC_ZONE##*/}"
TPU_IAC_NODE="$(_md instance/attributes/tpu-node-id)"; TPU_IAC_NODE="${TPU_IAC_NODE:-$(hostname)}"
TPU_IAC_QR="$(_md instance/attributes/tpu-qr-name)"
TPU_IAC_GCS_MIRROR="$(_md instance/attributes/model-gcs-mirror)"
XLA_CACHE_URI="$(_md instance/attributes/xla-cache-uri)"
[ -n "$TPU_IAC_QR" ] && gcloud compute tpus queued-resources delete "$TPU_IAC_QR" --project="$TPU_IAC_PROJECT" --zone="$TPU_IAC_ZONE" --force --quiet
gcloud compute tpus tpu-vm delete "$TPU_IAC_NODE" --project="$TPU_IAC_PROJECT" --zone="$TPU_IAC_ZONE" --quiet
shutdown -h now
DELEOF
chmod +x /usr/local/bin/tpu-xla-sync.sh /usr/local/bin/tpu-self-delete.sh
cat > /usr/local/bin/tpu-iac-reaper.py <<'PYEOF'
import os, subprocess, time, urllib.request
IDLE_S = max(300, int(os.environ.get("TPU_IAC_IDLE_S", "1200")))
MAX_S = int(os.environ.get("TPU_IAC_MAX_S", "5400"))  # set from ttl-min at launch
PORT = int(os.environ.get("TPU_IAC_PORT", "8000"))
ACTIVE = ("vllm:num_requests_running", "vllm:num_requests_waiting", "sglang:num_running_reqs", "sglang:num_queue_reqs")
COUNTERS = ("vllm:request_success_total", "sglang:num_requests_total")
t0 = last_active = time.monotonic()
last_reqs = -1
ticks = 0
served = False  # idle clock starts when the engine first answers; boot (install, weights, XLA compile) is bounded by MAX_S
while True:
    time.sleep(30)
    ticks += 1
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/metrics", timeout=3) as r:
            body = r.read().decode("utf-8", errors="ignore")
        served = True
        cur = 0
        for ln in body.splitlines():
            val = ln.rsplit(" ", 1)[-1]
            try:
                if ln.startswith(ACTIVE) and float(val) > 0:
                    last_active = time.monotonic()
                if ln.startswith(COUNTERS):
                    cur += int(float(val))
            except ValueError:
                pass
        if last_reqs >= 0 and cur != last_reqs:
            last_active = time.monotonic()
        last_reqs = cur
    except Exception:
        pass
    if ticks % 20 == 0:
        subprocess.run(["bash", "/usr/local/bin/tpu-xla-sync.sh"], check=False)
    now = time.monotonic()
    why = "idle limit" if served and now - last_active >= IDLE_S else "max-run ceiling" if now - t0 >= MAX_S else None
    if why:
        print(f"[tpu-iac-reaper] {why} reached; self-deleting TPU (halted TPU VMs still bill)", flush=True)
        subprocess.run(["bash", "/usr/local/bin/tpu-self-delete.sh"], check=False)
        break
PYEOF
TPU_IAC_MAX_S=$((TTL_MIN * 60)) nohup python3 /usr/local/bin/tpu-iac-reaper.py >/var/log/tpu-iac/reaper.log 2>&1 &

# 3. Python env + engine (vllm_tpu) on the TPU runtime image.
VENV=/opt/tpu-iac-venv
if [ ! -x "$VENV/bin/python" ]; then
  echo "[tpu-iac-boot] bootstrapping $VENV with uv"
  command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | UV_INSTALL_DIR=/usr/local/bin UV_NO_MODIFY_PATH=1 sh
  uv venv "$VENV" --python 3.11
  source "$VENV/bin/activate"
  uv pip install huggingface_hub hf_transfer
  uv pip install --prerelease=allow vllm-tpu
fi
source "$VENV/bin/activate"

# 4. Weights: optional regional GCS mirror (fast) -> HuggingFace Hub fallback (model: $MODEL_NAME).
if ! ls "$MODEL_DIR"/*.safetensors >/dev/null 2>&1; then
  echo "[tpu-iac-boot] fetching $MODEL_NAME"
  if [ -z "${TPU_IAC_GCS_MIRROR}" ] || ! gcloud storage rsync -r -q "${TPU_IAC_GCS_MIRROR}" "$MODEL_DIR"; then
    echo "[tpu-iac-boot] GCS mirror unavailable; falling back to HuggingFace Hub"
    python -c "import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1], local_dir=sys.argv[2])" "$MODEL_NAME" "$MODEL_DIR"
  fi
fi

# 5. Launch vllm_tpu bound ONLY to loopback 127.0.0.1:8000 (reach it over the private SSH tunnel).
echo "[tpu-iac-boot] starting vllm_tpu on 127.0.0.1:8000 (chips=8)"
nohup vllm serve "$MODEL_DIR" \
  --served-model-name "$MODEL_NAME" \
  --dtype bfloat16 \
  --enable-prefix-caching \
  --tensor-parallel-size 8 \
  --max-model-len 16384 \
  --max-num-seqs 256 \
  --host 127.0.0.1 \
  --port 8000 \
  >/var/log/tpu-iac/engine.log 2>&1 &
