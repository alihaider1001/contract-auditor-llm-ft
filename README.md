# Contract Auditor LLM Fine-Tuning Pipeline (SFT + QLoRA + DPO)

End-to-end post-training and evaluation pipeline that fine-tunes an open-weights 7B/8B LLM (default: `Qwen/Qwen2.5-7B-Instruct`) for strict JSON commercial contract clause auditing across UK and US jurisdictions.

## Project Scope

### What is this?

Contract Auditor LLM is a portfolio project that uses artificial intelligence to help review commercial contracts. It analyzes contract text and looks for common clauses that may affect liability, cancellation, renewal, intellectual property, payment, confidentiality, and other business risks.

The project turns a contract excerpt into structured information instead of only producing free-form chat text. It identifies the clause category, risk level, exact supporting quote, short explanation, and suggested review action.

### What does it do?

A person can paste a contract excerpt or upload a plain-text `.txt` file. The system can:

- Identify important contract clauses.
- Assign a low, medium, high, or critical risk level.
- Show the exact sentence or phrase supporting each finding.
- Suggest a practical action for contract review.
- Highlight findings inside the visible contract text.
- Detect or infer a governing jurisdiction when available.
- Return strict JSON that can be reviewed or processed by other software.

The web interface also has pre-computed example results. These instant results work even when the live Hugging Face model is asleep.

### Who is it for?

This project is intended for:

- Small-business owners who want an initial, non-legal review of a contract.
- Contract managers and legal operations teams who need a fast first-pass screening tool.
- Developers and ML engineers learning dataset preparation, fine-tuning, evaluation, and model deployment.
- Recruiters and evaluators reviewing an end-to-end machine-learning portfolio project.

This tool is **not** a lawyer and does not replace professional legal advice or final legal review.

### How does it work?

The project has four main stages:

1. **Prepare the contract data**

   Contract examples are cleaned and split into manageable chunks. Lawyer-labeled CUAD clauses are mapped into a strict `ContractAudit` format. The system keeps only exact source quotes that appear in the visible contract text.

2. **Fine-tune the language model**

   A Qwen 2.5 model is trained with:
   - **Supervised Fine-Tuning (SFT)** to learn the correct audit structure.
   - **QLoRA** to train efficiently on one GPU.
   - **Direct Preference Optimization (DPO)** to prefer good audit answers over malformed or misleading answers.

3. **Deploy the model**

   The trained model is merged and exposed through a Hugging Face ZeroGPU Space. The live model receives contract text and returns a validated audit.

4. **Use the web interface**

   The Next.js dashboard sends contract text through a server API route to the Hugging Face Space. It validates the response and displays findings, risk badges, highlighted quotes, jurisdiction, and raw JSON.

### Important limitation

The model may miss clauses, misunderstand context, or assign an incorrect risk level. Users should verify important findings with a qualified legal professional and should not rely on this demo as the sole basis for signing or rejecting a contract.

## Pipeline Stages

1. **Schema-Validated Dataset Builder (`schemas.py`, `prepare_dataset.py`)**
   Enforces a strict Pydantic v2 `ContractAudit` schema before any example enters training. Rejects malformed JSON, markdown code fences, and blank excerpts. Generates DPO `(prompt, chosen, rejected)` pairs that penalize conversational preambles, markdown wrapping, missing required fields, and miscalibrated risk levels.
2. **Stage 1 — QLoRA SFT (`train_sft.py`)**
   Trains 4-bit NF4 LoRA adapters (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) with cosine LR scheduling and periodic validation checkpoints.
3. **Stage 2 — DPO Preference Alignment (`train_dpo.py`)**
   Loads the SFT adapter and optimizes preference margins (`beta=0.1`, `lr=5e-6`) with `ref_model=None` to stay within single-GPU VRAM limits (T4 / L4 / A100).
4. **Merge & Export (`merge_and_export.py`)**
   Merges LoRA weights into a standalone FP16 checkpoint ready for Hugging Face Hub, vLLM serving, or GGUF conversion via `llama.cpp`.
5. **Automated Evaluation (`evaluate.py`)**
   Benchmarks any OpenAI-compatible endpoint (vLLM, Ollama, OpenAI, OpenRouter) on `data/eval_test.jsonl`.

## Quickstart

```bash
pip install -r requirements.txt

# 1. Smoke-test dataset pipeline locally (CPU-only)
python prepare_dataset.py --mode seed --output-dir data

# Optionally mix general instruction chats into SFT training (target final share):
# python prepare_dataset.py --mode ingest --input raw_contracts.jsonl --general-input general.jsonl --general-mix-ratio 0.15

# Or ingest your full curated CUAD / synthetic dataset JSONL:
# python prepare_dataset.py --mode ingest --input raw_contracts.jsonl --output-dir data

# Generate schema-valid audits from a local/remote JSONL source or CUAD JSON:
# python build_from_cuad.py --input data/cuad.json --base-url http://localhost:8000/v1 --model teacher-model
# Add --resume after an API interruption to continue from saved progress.

# Convert CUAD lawyer-labeled spans directly with deterministic risk rules:
# python convert_cuad_direct.py --input data/CUAD_v1.json
# Or download CUAD-QA's official train/test archive:
# python convert_cuad_direct.py --hugging-face --split train

`build_from_cuad.py` accepts JSONL/JSON records containing `contract_text` (or `text`), native CUAD JSON, or an HTTP(S) URL to either format. Long contracts are split into bounded excerpts; each batch is sent to the teacher once, and only audits passing `schemas.validate_audit_json()` are written to `raw_contracts.jsonl`. A `.progress.jsonl` sidecar tracks completed valid and invalid responses for `--resume`.

`convert_cuad_direct.py` maps supported CUAD QA labels to audit categories, normalizes whitespace, and splits long contracts into 3,500-character chunks with 300-character overlap by default. Each chunk includes only clauses whose verbatim normalized quote occurs in that chunk; governing-law clauses also provide a deterministic jurisdiction where recognizable. Validated rows go to `data/raw_contracts.jsonl` by default. Its Hugging Face mode follows CUAD-QA's published archive source and supports the `train` and `test` splits.
CUAD is distributed under CC BY 4.0; retain the dataset attribution and comply with its license when using converted data.

The optional `--general-input` JSONL accepts chat `messages` records or `prompt`/`completion` pairs. With `--general-mix-ratio 0.15`, general examples target 15% of `sft_train.jsonl`; they are not added to validation, evaluation, or DPO splits and do not pass through `ContractAudit` validation. The default ratio is `0` (no general mix).

# 2. Stage 1: QLoRA SFT (single GPU)
python train_sft.py --base-model Qwen/Qwen2.5-7B-Instruct --epochs 3

# 3. Stage 2: DPO alignment
python train_dpo.py --base-model Qwen/Qwen2.5-7B-Instruct --sft-adapter outputs/sft-adapter

# 4. Merge LoRA adapter
python merge_and_export.py --adapter-dir outputs/dpo-adapter --output-dir outputs/merged-model

# 5. Evaluate any OpenAI-compatible endpoint
python evaluate.py \
  --label "Qwen2.5-7B SFT+DPO" \
  --base-url http://localhost:8000/v1 \
  --model outputs/merged-model \
  --eval-file data/eval_test.jsonl \
  --output-json outputs/eval_dpo.json

# 6. Run the inference demo with a local merged model:
python serve_demo.py --model-path outputs/merged-model

# Or proxy an OpenAI-compatible server:
python serve_demo.py --base-url http://localhost:8000/v1 --model served-model
# POST {"contract_text":"..."} to http://127.0.0.1:8000/audit; check /health for status.
```

## Web Demo

The dark-mode Next.js interface connects to the Hugging Face ZeroGPU Space through a server-side API route. Start it locally with:

```bash
npm install
npm run dev
```

Set `HF_SPACE_ID` in `.env.local` only if you want to use a Space other than `ali1001/contract-auditor-api`. Plain-text uploads are normalized and split into 3,500-character chunks with 300-character overlap.

## Training Dataset and Held-Out Evaluation

The CUAD training corpus was rebalanced from **7,127 raw chunks** to **1,187 rows**: **1,007 positive** clause-bearing chunks plus **180 seeded empty hard negatives**. The resulting deterministic split is **951 train / 118 validation / 118 evaluation**.

Held-out benchmark results use **n=118** and strict schema evaluation with **no fence stripping**. The SFT checkpoint is recommended. DPO is an ablation: it has faster p95 latency, but slightly lower Clause F1 and risk accuracy; easy synthetic format negatives saturated `rewards/accuracies` at `1.0`.

| Model | n | JSON Pass | Clause F1 | Risk Accuracy | p95 Latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base Qwen2.5-7B-Instruct | 118 | 0.0% | 0.0 | 0.0% | 37,862.1 ms |
| Qwen2.5-7B SFT (QLoRA) — recommended checkpoint | 118 | 99.15% | 0.8194 | 68.64% | 31,923.0 ms |
| Qwen2.5-7B SFT + DPO — ablation | 118 | 99.15% | 0.7407 | 61.02% | 30,389.9 ms |

## Engineering Safeguards

- **Strict schema gate:** Invalid training pairs are dropped before tokenization so bad formatting cannot poison SFT loss.
- **Anti-sycophancy DPO negatives:** Rejected completions explicitly target real production failure modes (chatty preambles, ```json fences, dropped required fields, wrong risk calibration).
- **Single-GPU friendly:** 4-bit NF4 double quantization + PEFT implicit reference model keeps VRAM footprint manageable on Colab/RunPod GPUs.
