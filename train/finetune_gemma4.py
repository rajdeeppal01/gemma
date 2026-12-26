"""QLoRA fine-tuning script for Google Gemma models (run on Colab T4 16GB+ or cloud GPU)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Gemma with QLoRA on verified tool-use traces.")
    parser.add_argument("--model", default="google/gemma-4-E4B-it")
    parser.add_argument("--train-file", type=Path, default=Path("data/train_sft.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/gemma4-kim-lora"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    args = parser.parse_args()

    has_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    compute_dtype = torch.bfloat16 if has_bf16 else torch.float16

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb_config,
        dtype=compute_dtype,
        device_map="auto",
    )

    dataset = load_dataset("json", data_files=str(args.train_file), split="train")

    def format_row(row: dict) -> dict:
        messages = []
        for msg in row["messages"]:
            msg_copy = dict(msg)
            if msg_copy.get("tool_calls"):
                fixed_calls = []
                for tc in msg_copy["tool_calls"]:
                    tc_copy = dict(tc)
                    fn = dict(tc_copy["function"])
                    if isinstance(fn.get("arguments"), str):
                        fn["arguments"] = json.loads(fn["arguments"])
                    tc_copy["function"] = fn
                    fixed_calls.append(tc_copy)
                msg_copy["tool_calls"] = fixed_calls
            messages.append(msg_copy)
        text = tokenizer.apply_chat_template(
            messages,
            tools=row.get("tools"),
            tokenize=False,
            add_generation_prompt=False,
        )
        return {"text": text}

    dataset = dataset.map(format_row, remove_columns=dataset.column_names)

    proj_names = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    target_modules = sorted(
        {
            name
            for name, mod in model.named_modules()
            if isinstance(mod, torch.nn.Linear)
            and name.rsplit(".", 1)[-1] in proj_names
            and "vision" not in name
            and "audio" not in name
        }
    )
    print(f"Applying LoRA to {len(target_modules)} language-model Linear layers (skipping Gemma4ClippableLinear vision/audio towers).")

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )

    sft_config = SFTConfig(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        logging_steps=10,
        save_strategy="epoch",
        bf16=has_bf16,
        fp16=not has_bf16,
        dataset_text_field="text",
        max_length=2048,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=dataset,
        peft_config=lora_config,
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    print(f"Saved fine-tuned LoRA adapter to {args.output_dir}")


if __name__ == "__main__":
    main()
