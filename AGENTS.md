# tpu-iac

Fail-closed Cloud TPU Spot / Queued Resource IaC. Read `README.md` for usage.

## Rules

- This is a PUBLIC repo. Never commit project ids, bucket names, emails, personal paths, private model names or credentials. `tests/test_hygiene.py` fails on known markers; keep it passing. Configure through `GCP_PROJECT_ID`, `GCS_BUCKET` and flags.
- `credit_expiry` stays `null` in the bundled `src/tpu_iac/pricing.json`. Users opt in via `--credit-expiry`, `TPU_IAC_CREDIT_EXPIRY` or their own pricing file.
- Never weaken a guardrail: Spot-only, `--internal-ips`, `ttl-min` 1..240, no `--valid-until-time` next to `--valid-until-duration`, uncapped cost, 4-layer teardown (watchdog needs two NOT_FOUND readings; auth/network errors are never GONE), `--smoke-cmd` fatal gate, `flock` ledger.
- Prices live in `pricing.json` only. Update with `tpu-iac refresh-pricing`, never by hand-editing code.
- Stdlib only, Python 3.9+, Bash 3.2-compatible wrapper.
- Tests are 100% offline (stub gcloud, fake clock). Never add a test that calls real GCP, and never delete or alter a live TPU while developing.

## Layout

- `src/tpu_iac/cli.py` engine and CLI; `pricing.json` rates and trap regions.
- `src/tpu_iac/roi.py` workload routing and Factory ROI gate (pure functions, never imports `cli`).
- `bin/tpu_exp_lib.sh` shell wrappers.
- `blueprints/{terraform,skypilot,gke-lws}` generic, parameterized IaC (`Qwen/Qwen2.5-7B-Instruct` default).
- `tests/` offline pytest suite plus blueprint-contract and hygiene tests.

## Checks before a PR

```bash
pytest -q && python3 -m py_compile src/tpu_iac/*.py && bash -n bin/tpu_exp_lib.sh blueprints/terraform/startup.sh
```
