# Part of tpu-iac blueprints. Generic and parameterized: no project, bucket or personal IDs live here.

variable "project_id" {
  description = "GCP project that owns the TPU quota (no default: set it in terraform.tfvars)."
  type        = string
}

variable "provisioning_mode" {
  description = "'queued' (default): fail-closed terraform_data plan emitting a Spot `gcloud compute tpus queued-resources create` command (google_tpu_v2_queued_resource lacks spot/labels/metadata/queueing_policy). 'vm': direct Spot `google_tpu_v2_vm`."
  type        = string
  default     = "queued"

  validation {
    condition     = contains(["queued", "vm"], var.provisioning_mode)
    error_message = "provisioning_mode must be either queued or vm."
  }
}

variable "zone" {
  description = "TPU zone. Safe default ladder: us-south1-a, us-east1-d, us-central1-a (never europe-west4 / us-east5 / asia-northeast1)."
  type        = string
  default     = "us-south1-a"

  validation {
    condition     = !contains(["europe-west4", "us-east5", "asia-northeast1"], join("-", slice(split("-", var.zone), 0, 2)))
    error_message = "Zone is in a TPU trap region; refusing."
  }
}

variable "accel_label" {
  description = "Value recorded in the accel label."
  type        = string
  default     = "v6e-8"
}

variable "accelerator_type" {
  description = "TPU accelerator type (v6e-8 = topology 2x4; check live Spot pricing with `tpu-iac price`)."
  type        = string
  default     = "v6e-8"
}

variable "runtime_version" {
  description = "TPU runtime (software) version."
  type        = string
  default     = "v2-alpha-tpuv6e"
}

variable "node_id" {
  description = "TPU node id; must start with tpu-iac- so `tpu-iac teardown --prefix tpu-iac- --yes` and `audit-live` can find it."
  type        = string
  default     = "tpu-iac-v6e-8"

  validation {
    condition     = startswith(var.node_id, "tpu-iac-")
    error_message = "node_id must start with tpu-iac-."
  }
}

variable "max_minutes" {
  description = "Hard ceiling: queue validity window, guest shutdown fuse and reaper ceiling in minutes (5..240); also the ttl-min label."
  type        = number
  default     = 90

  validation {
    condition     = var.max_minutes >= 5 && var.max_minutes <= 240
    error_message = "max_minutes must be within 5..240."
  }
}

variable "network" {
  description = "VPC network for the TPU VM."
  type        = string
  default     = "default"
}

variable "subnetwork" {
  description = "Subnetwork for the TPU VM (empty = the network's default subnet in the zone's region)."
  type        = string
  default     = ""
}

variable "service_account_email" {
  description = "Optional node service account (needs TPU delete + storage access for the self-delete reaper and GCS caches)."
  type        = string
  default     = ""
}

variable "model_name" {
  description = "Hugging Face model id served by vLLM (override freely)."
  type        = string
  default     = "Qwen/Qwen2.5-7B-Instruct"
}

variable "xla_cache_uri" {
  description = "Optional gs://bucket/prefix that persists the XLA compile cache across respawns (VLLM_XLA_CACHE_PATH is synced to <uri>/vllm)."
  type        = string
  default     = ""
}

variable "model_gcs_mirror_uri" {
  description = "Optional gs:// mirror of the model weights (falls back to the HuggingFace Hub when empty)."
  type        = string
  default     = ""
}
