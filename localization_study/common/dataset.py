"""Dataset splitting, prompt formatting, and answer parsing."""

import random
import re
from datasets import load_dataset


def get_dataset_splits(seed=42):
    """Deterministically partitions GSM8K into pilot (320), validation (512), and main (2560)."""
    raw_train = load_dataset("openai/gsm8k", "main", split="train")
    raw_test = load_dataset("openai/gsm8k", "main", split="test")

    split_order = list(range(len(raw_train)))
    random.Random(seed).shuffle(split_order)

    pilot_indices = split_order[:320]
    validation_indices = split_order[320:832]
    main_indices = split_order[832:3392]

    splits = {
        "seed": seed,
        "pilot_indices": pilot_indices,
        "validation_indices": validation_indices,
        "main_indices": main_indices,
        "pilot": format_dataset(raw_train.select(pilot_indices)),
        "validation": format_dataset(raw_train.select(validation_indices)),
        "main": format_dataset(raw_train.select(main_indices)),
        "test": format_dataset(raw_test),
    }
    return splits


def prompt_template(question):
    return (
        "Solve the following math problem. Show your reasoning. End with the answer as #### number.\n\n"
        + question
    )


def extract_gold_answer(answer_str):
    return answer_str.rsplit("####", 1)[-1].strip().replace(",", "")


def extract_last_number(text):
    matches = re.findall(r"[-+]?(?:\d+(?:,\d{3})*|\d+)(?:\.\d+)?", text)
    return matches[-1].replace(",", "") if matches else None


def format_dataset(dataset):
    return dataset.map(
        lambda row: {
            "prompt": [{"role": "user", "content": prompt_template(row["question"])}],
            "answer": extract_gold_answer(row["answer"]),
        },
        remove_columns=dataset.column_names,
    )


def extract_completion_text(completion):
    if isinstance(completion, list):
        return completion[-1]["content"] if completion else ""
    return str(completion)


def compute_reward(completions, answer, **kwargs):
    """GRPO exact-match accuracy reward function."""
    rewards = []
    for completion, gold in zip(completions, answer):
        text = extract_completion_text(completion)
        pred = extract_last_number(text)
        rewards.append(1.0 if pred == str(gold) else 0.0)
    return rewards
