"""Evaluation routine for validation and test splits with left-padding."""

import json
import re
import time
import torch
from common.dataset import extract_last_number


def evaluate_model(model, tokenizer, dataset, output_path, batch_size=16):
    """Evaluates the model on GSM8K using greedy decoding with left padding."""
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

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
    start_time = time.time()
    with open(output_path, "w") as handle, torch.inference_mode():
        for start in range(0, len(dataset), batch_size):
            end = min(start + batch_size, len(dataset))
            batch = dataset.select(range(start, end))
            prompts = [
                tokenizer.apply_chat_template(
                    row["prompt"], tokenize=False, add_generation_prompt=True
                )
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

            prompt_len = encoded["input_ids"].shape[1]
            for row, output in zip(batch, outputs):
                completion_ids = output[prompt_len:]
                completion = tokenizer.decode(completion_ids, skip_special_tokens=True)
                numeric = extract_last_number(completion)
                compliant = bool(strict_re.search(completion))
                lenient_correct = numeric == str(row["answer"])
                strict_correct = compliant and lenient_correct
                truncated = len(completion_ids) >= 512

                counters["total"] += 1
                counters["lenient_correct"] += int(lenient_correct)
                counters["strict_correct"] += int(strict_correct)
                counters["format_compliant"] += int(compliant)
                counters["truncated"] += int(truncated)
                counters["completion_tokens"] += len(completion_ids)

                record = {
                    "answer": row["answer"],
                    "completion": completion,
                    "numerical_prediction": numeric,
                    "lenient_correct": lenient_correct,
                    "strict_correct": strict_correct,
                    "format_compliant": compliant,
                    "truncated": truncated,
                }
                handle.write(json.dumps(record) + "\n")

    total = counters["total"]
    elapsed = round(time.time() - start_time, 2)
    return {
        **counters,
        "elapsed_seconds": elapsed,
        "samples_per_second": round(total / elapsed, 2) if elapsed > 0 else 0,
        "lenient_accuracy": counters["lenient_correct"] / total if total else 0,
        "strict_accuracy": counters["strict_correct"] / total if total else 0,
        "format_compliance": counters["format_compliant"] / total if total else 0,
        "accuracy_given_compliant_format": (
            counters["strict_correct"] / counters["format_compliant"]
            if counters["format_compliant"]
            else None
        ),
        "truncation_rate": counters["truncated"] / total if total else 0,
        "mean_completion_length": counters["completion_tokens"] / total if total else 0,
    }
