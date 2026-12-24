"""Merge a trained LoRA adapter into the base model and save a standalone checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge LoRA adapter back into base model weights.")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--adapter-dir", type=Path, default=Path("outputs/dpo-adapter"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/merged-model"))
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(str(args.adapter_dir), trust_remote_code=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.float16,
        device_map="cpu",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base_model, str(args.adapter_dir))
    merged = model.merge_and_unload()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(args.output_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(args.output_dir))
    print(f"Merged standalone model saved to {args.output_dir}")
    print("Next step: serve with vLLM or convert to GGUF with llama.cpp/convert_hf_to_gguf.py.")


if __name__ == "__main__":
    main()
