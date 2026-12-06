"""Zero-shot baseline evaluation of Qwen2.5-3B-Instruct (untrained) on L4 GPU."""

import modal

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
MODEL_REVISION = "main"
RUN_NAME = "baseline_zero_shot_pretrained"
VOLUME_NAME = "tinylora-experiment-artifacts"
ARTIFACT_DIR = f"/artifacts/{RUN_NAME}"

app = modal.App("tinylora-baseline-zero-shot")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install("torch", "transformers", "peft", "trl[vllm]", "datasets", "accelerate")
    .env({"HF_HOME": "/artifacts/hf-cache", "TOKENIZERS_PARALLELISM": "false"})
)


def _write_json(path, value):
    import json
    from pathlib import Path

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, default=str)


def _prompt(question):
    return "Solve the following math problem. Show your reasoning. End with the answer as #### number.\n\n" + question


def _gold_answer(answer):
    return answer.rsplit("####", 1)[-1].strip().replace(",", "")


def _format_dataset(dataset):
    return dataset.map(
        lambda row: {
            "prompt": [{"role": "user", "content": _prompt(row["question"])}],
            "answer": _gold_answer(row["answer"]),
        },
        remove_columns=dataset.column_names,
    )


def _last_number(text):
    import re

    matches = re.findall(r"[-+]?(?:\d+(?:,\d{3})*|\d+)(?:\.\d+)?", text)
    return matches[-1].replace(",", "") if matches else None


def _evaluate(model, tokenizer, dataset, output_path, batch_size=16):
    import json
    import re
    import time
    import torch

    strict_re = re.compile(r"####\s*[-+]?(?:\d+(?:,\d{3})*|\d+)(?:\.\d+)?\s*$")
    counters = {
        "total": 0,
        "lenient_correct": 0,
        "strict_correct": 0,
        "format_compliant": 0,
        "truncated": 0,
        "completion_tokens": 0,
    }
    model.eval()
    eval_start = time.time()
    with open(output_path, "w") as handle, torch.inference_mode():
        for start in range(0, len(dataset), batch_size):
            end = min(start + batch_size, len(dataset))
            batch = dataset.select(range(start, end))
            prompts = [
                tokenizer.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True)
                for row in batch
            ]
            encoded = tokenizer(
                prompts, return_tensors="pt", padding=True, truncation=True, max_length=384
            ).to(model.device)
            outputs = model.generate(
                **encoded,
                do_sample=False,
                max_new_tokens=512,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
            )
            for row, output, prompt_len in zip(
                batch, outputs, encoded["attention_mask"].sum(dim=1).tolist()
            ):
                completion_ids = output[-(output.shape[0] - encoded["input_ids"].shape[1]):]
                completion = tokenizer.decode(completion_ids, skip_special_tokens=True)
                numeric = _last_number(completion)
                compliant = bool(strict_re.search(completion))
                lenient_correct = numeric == row["answer"]
                strict_correct = compliant and lenient_correct
                truncated = len(completion_ids) >= 512
                counters["total"] += 1
                counters["lenient_correct"] += int(lenient_correct)
                counters["strict_correct"] += int(strict_correct)
                counters["format_compliant"] += int(compliant)
                counters["truncated"] += int(truncated)
                counters["completion_tokens"] += len(completion_ids)
                handle.write(
                    json.dumps(
                        {
                            "answer": row["answer"],
                            "completion": completion,
                            "numerical_prediction": numeric,
                            "lenient_correct": lenient_correct,
                            "strict_correct": strict_correct,
                            "format_compliant": compliant,
                            "truncated": truncated,
                        }
                    )
                    + "\n"
                )
    total = counters["total"]
    elapsed = round(time.time() - eval_start, 2)
    return {
        **counters,
        "elapsed_seconds": elapsed,
        "samples_per_second": round(total / elapsed, 2) if elapsed > 0 else 0,
        "lenient_accuracy": counters["lenient_correct"] / total,
        "strict_accuracy": counters["strict_correct"] / total,
        "format_compliance": counters["format_compliant"] / total,
        "accuracy_given_compliant_format": (
            counters["strict_correct"] / counters["format_compliant"]
            if counters["format_compliant"]
            else None
        ),
        "truncation_rate": counters["truncated"] / total,
        "mean_completion_length": counters["completion_tokens"] / total,
    }


@app.function(
    image=image,
    gpu="A10G",
    timeout=3600,
    volumes={"/artifacts": volume},
)
def run_zero_shot_baseline():
    import json
    import platform
    import random
    import time
    from importlib.metadata import version
    from pathlib import Path

    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    started = time.time()
    Path(ARTIFACT_DIR).mkdir(parents=True, exist_ok=True)
    _write_json(f"{ARTIFACT_DIR}/status.json", {"state": "evaluating_baseline", "started_at": started})

    random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    raw_train = load_dataset("openai/gsm8k", "main", split="train")
    raw_test = load_dataset("openai/gsm8k", "main", split="test")
    split_order = list(range(len(raw_train)))
    random.Random(42).shuffle(split_order)
    validation_indices = split_order[320:832]

    validation_data = _format_dataset(raw_train.select(validation_indices))
    test_data = _format_dataset(raw_test)

    print(f"Loading {MODEL_ID} on {torch.cuda.get_device_name(0)}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        dtype=torch.bfloat16,
        device_map="cuda",
    )
    model.config.use_cache = True

    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)
    print(f"Running zero-shot baseline on {gpu_name} ({gpu_mem} GiB VRAM)...")

    val_path = f"{ARTIFACT_DIR}/validation_predictions.jsonl"
    print(f"Evaluating validation set ({len(validation_data)} examples)...")
    validation_metrics = _evaluate(model, tokenizer, validation_data, val_path, batch_size=16)
    print(f"Validation metrics: {validation_metrics}")

    test_path = f"{ARTIFACT_DIR}/test_predictions.jsonl"
    print(f"Evaluating test set ({len(test_data)} examples)...")
    test_metrics = _evaluate(model, tokenizer, test_data, test_path, batch_size=16)
    print(f"Test metrics: {test_metrics}")

    peak_mem = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    result = {
        "state": "completed",
        "run_name": RUN_NAME,
        "model": MODEL_ID,
        "model_revision_requested": MODEL_REVISION,
        "model_commit": getattr(model.config, "_commit_hash", None),
        "gpu": gpu_name,
        "gpu_memory_gib": gpu_mem,
        "peak_gpu_memory_gib": peak_mem,
        "versions": {
            package: version(package)
            for package in ("torch", "transformers", "peft", "trl", "vllm", "datasets")
        },
        "validation": validation_metrics,
        "test": test_metrics,
        "elapsed_seconds": round(time.time() - started, 2),
        "runtime": {"python": platform.python_version(), "torch_cuda": torch.version.cuda},
    }
    _write_json(f"{ARTIFACT_DIR}/result.json", result)
    _write_json(f"{ARTIFACT_DIR}/status.json", result)
    volume.commit()
    print("Baseline zero-shot evaluation saved successfully!")
    return result


@app.local_entrypoint()
def main():
    res = run_zero_shot_baseline.remote()
    print("Zero-shot baseline result summary:")
    print(f"Validation Strict Acc: {res['validation']['strict_accuracy']:.4f}")
    print(f"Validation Lenient Acc: {res['validation']['lenient_accuracy']:.4f}")
    print(f"Test Strict Acc: {res['test']['strict_accuracy']:.4f}")
    print(f"Test Lenient Acc: {res['test']['lenient_accuracy']:.4f}")
    print(f"Peak GPU Memory: {res['peak_gpu_memory_gib']} GiB")
    print(f"Elapsed Time: {res['elapsed_seconds']}s")
