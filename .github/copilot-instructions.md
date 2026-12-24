# Repo Rules: Contract Auditor LLM Fine-Tuning

- Never loosen `schemas.py` (`ContractAudit`) to allow markdown fences, extra prose, or optional required fields.
- Keep `prepare_dataset.py` deterministic (seeded splits) and always run `validate_audit_json()` before writing any SFT or DPO row.
- Do not fabricate evaluation metrics, latency numbers, or benchmark tables in `README.md` or tests.
- Keep `train_sft.py` and `train_dpo.py` runnable on a single 16GB–24GB GPU (4-bit NF4 double quant, `peft`, `trl`). Verify installed `trl` parameter names before changing `SFTConfig` or `DPOConfig`.
- Use `pytest` for CPU-only unit tests (schemas, dataset splits, F1/schema scoring). Never require a GPU or paid API key in CI.
- Keep changes minimal and scoped to the requested task; do not rewrite unrelated scripts.