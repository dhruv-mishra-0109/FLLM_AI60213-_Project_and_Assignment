"""Experiment A: Qwen2.5-3B-Instruct + fully shared 13-parameter TinyLoRA GRPO."""

import modal


MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
MODEL_REVISION = "main"
RUN_NAME = "experiment_a_full_baseline_seed42"
VOLUME_NAME = "tinylora-experiment-artifacts"
ARTIFACT_DIR = f"/artifacts/{RUN_NAME}"
TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

app = modal.App("tinylora-experiment-a")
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


@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=1200,
    volumes={"/artifacts": volume},
)
def preflight():
    """Prove configuration A and one GRPO/vLLM update work before main training."""
    import json
    import os
    import re
    import time
    from importlib.metadata import version

    import torch
    from datasets import load_dataset
    from peft import TaskType, TinyLoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    started = time.time()
    _write_json(f"{ARTIFACT_DIR}/status.json", {"state": "preflight_running", "started_at": started})
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, dtype=torch.bfloat16, device_map="cuda"
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    peft_config = TinyLoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=2,
        u=13,
        weight_tying=1.0,
        projection_seed=42,
        save_projection=True,
        init_weights=True,
        tinylora_dropout=0.0,
        bias="none",
        modules_to_save=None,
        target_modules=TARGET_MODULES,
    )
    model = get_peft_model(model, peft_config)
    trainable = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    unique_trainable = {id(parameter): (name, parameter) for name, parameter in trainable}
    target_names = [
        name for name, _ in model.named_modules() if any(name.endswith(f".{target}") for target in TARGET_MODULES)
    ]
    verification = {
        "unique_trainable_parameter_objects": len(unique_trainable),
        "trainable_scalar_count": sum(parameter.numel() for _, parameter in unique_trainable.values()),
        "trainable_dtypes": sorted({str(parameter.dtype) for _, parameter in unique_trainable.values()}),
        "initial_vector_is_zero": all(torch.count_nonzero(parameter).item() == 0 for _, parameter in unique_trainable.values()),
        "injected_target_module_count": len(target_names),
        "lm_head_adapted": any("lm_head" in name for name in target_names),
    }
    if verification != {
        "unique_trainable_parameter_objects": 1,
        "trainable_scalar_count": 13,
        "trainable_dtypes": ["torch.float32"],
        "initial_vector_is_zero": True,
        "injected_target_module_count": 252,
        "lm_head_adapted": False,
    }:
        raise RuntimeError(f"Experiment A verification failed: {verification}")

    dataset = load_dataset("openai/gsm8k", "main", split="train[:64]")
    dataset = dataset.map(
        lambda row: {
            "prompt": [{"role": "user", "content": _prompt(row["question"])}],
            "answer": _gold_answer(row["answer"]),
        },
        remove_columns=dataset.column_names,
    )
    args = _training_args(max_steps=1, output_dir=f"{ARTIFACT_DIR}/preflight", completion_length=64)
    trainer = GRPOTrainer(model=model, reward_funcs=_reward, args=args, train_dataset=dataset, processing_class=tokenizer)
    trainer.train()
    result = {
        "state": "preflight_passed",
        "elapsed_seconds": round(time.time() - started, 2),
        "gpu": torch.cuda.get_device_name(0),
        "gpu_memory_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2),
        "model_commit": getattr(model.config, "_commit_hash", None),
        "versions": {package: version(package) for package in ("torch", "transformers", "peft", "trl", "vllm", "datasets")},
        "verification": verification,
        "trainer_log": trainer.state.log_history,
    }
    _write_json(f"{ARTIFACT_DIR}/preflight_result.json", result)
    _write_json(f"{ARTIFACT_DIR}/status.json", result)
    volume.commit()
    return result


@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=8 * 60 * 60,
    volumes={"/artifacts": volume},
)
def train_and_evaluate():
    import json
    import os
    import platform
    import random
    import re
    import subprocess
    import time
    from importlib.metadata import version
    from pathlib import Path

    import torch
    from datasets import load_dataset
    from peft import TaskType, TinyLoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.trainer_callback import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    started = time.time()
    Path(ARTIFACT_DIR).mkdir(parents=True, exist_ok=True)
    attempt_dir = Path(ARTIFACT_DIR) / "attempts" / f"attempt_{int(started)}"
    attempt_dir.mkdir(parents=True, exist_ok=True)

    def _latest_checkpoint(output_dir):
        candidates = []
        for path in Path(output_dir).glob("checkpoint-*"):
            if path.is_dir() and (path / "trainer_state.json").exists():
                try:
                    step = int(path.name.rsplit("-", 1)[1])
                except ValueError:
                    continue
                candidates.append((step, path))
        return max(candidates, default=(0, None))[1]

    _write_json(f"{ARTIFACT_DIR}/status.json", {"state": "training", "started_at": started})
    random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    raw_train = load_dataset("openai/gsm8k", "main", split="train")
    raw_test = load_dataset("openai/gsm8k", "main", split="test")
    split_order = list(range(len(raw_train)))
    random.Random(42).shuffle(split_order)
    pilot_indices = split_order[:320]
    validation_indices = split_order[320:832]
    main_indices = split_order[832:3392]
    _write_json(
        f"{ARTIFACT_DIR}/split_indices.json",
        {"seed": 42, "pilot": pilot_indices, "validation": validation_indices, "main": main_indices},
    )
    main_data = _format_dataset(raw_train.select(main_indices))
    validation_data = _format_dataset(raw_train.select(validation_indices))
    test_data = _format_dataset(raw_test)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    max_prompt_tokens = max(
        len(tokenizer.apply_chat_template(row["prompt"], tokenize=True, add_generation_prompt=True)) for row in main_data
    )
    if max_prompt_tokens > 384:
        raise RuntimeError(f"A training prompt exceeds the 384-token limit: {max_prompt_tokens}")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, dtype=torch.bfloat16, device_map="cuda"
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    peft_config = TinyLoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=2,
        u=13,
        weight_tying=1.0,
        projection_seed=42,
        save_projection=True,
        init_weights=True,
        tinylora_dropout=0.0,
        bias="none",
        modules_to_save=None,
        target_modules=TARGET_MODULES,
    )
    model = get_peft_model(model, peft_config)
    trainable = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    unique_trainable = {id(parameter): (name, parameter) for name, parameter in trainable}
    target_names = [
        name for name, _ in model.named_modules() if any(name.endswith(f".{target}") for target in TARGET_MODULES)
    ]
    verification = {
        "unique_trainable_parameter_objects": len(unique_trainable),
        "trainable_scalar_count": sum(parameter.numel() for _, parameter in unique_trainable.values()),
        "trainable_dtypes": sorted({str(parameter.dtype) for _, parameter in unique_trainable.values()}),
        "initial_vector_is_zero": all(torch.count_nonzero(parameter).item() == 0 for _, parameter in unique_trainable.values()),
        "injected_target_module_count": len(target_names),
        "lm_head_adapted": any("lm_head" in name for name in target_names),
    }
    if verification != {
        "unique_trainable_parameter_objects": 1,
        "trainable_scalar_count": 13,
        "trainable_dtypes": ["torch.float32"],
        "initial_vector_is_zero": True,
        "injected_target_module_count": 252,
        "lm_head_adapted": False,
    }:
        raise RuntimeError(f"Experiment A verification failed: {verification}")
    initial_vector = next(iter(unique_trainable.values()))[1].detach().cpu().tolist()
    _write_json(f"{ARTIFACT_DIR}/initial_trainable_vector.json", initial_vector)

    class RewardLogCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs:
                return
            with open(attempt_dir / "per_update_metrics.jsonl", "a") as handle:
                handle.write(json.dumps({"step": state.global_step, **logs}, default=str) + "\n")

    args = _training_args(max_steps=40, output_dir=f"{ARTIFACT_DIR}/trainer", completion_length=512)
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=_reward,
        args=args,
        train_dataset=main_data,
        processing_class=tokenizer,
        callbacks=[RewardLogCallback()],
    )
    resume_checkpoint = _latest_checkpoint(args.output_dir)
    _write_json(f"{ARTIFACT_DIR}/status.json", {
        "state": "resuming" if resume_checkpoint else "training",
        "started_at": started,
        "attempt_dir": str(attempt_dir),
        "resume_from_checkpoint": str(resume_checkpoint) if resume_checkpoint else None,
    })
    volume.commit()
    trainer.train(resume_from_checkpoint=str(resume_checkpoint) if resume_checkpoint else None)
    final_vector = next(iter(unique_trainable.values()))[1].detach().cpu().tolist()
    _write_json(f"{ARTIFACT_DIR}/final_trainable_vector.json", final_vector)
    trainer.save_model(f"{ARTIFACT_DIR}/adapter")
    _write_json(f"{ARTIFACT_DIR}/status.json", {"state": "evaluating", "training_elapsed_seconds": round(time.time() - started, 2)})
    volume.commit()

    model.config.use_cache = True
    model.gradient_checkpointing_disable()
    validation_metrics = _evaluate(model, tokenizer, validation_data, f"{ARTIFACT_DIR}/validation_predictions.jsonl")
    test_metrics = _evaluate(model, tokenizer, test_data, f"{ARTIFACT_DIR}/test_predictions.jsonl")
    result = {
        "state": "completed",
        "run_name": RUN_NAME,
        "model": MODEL_ID,
        "model_revision_requested": MODEL_REVISION,
        "model_commit": getattr(model.config, "_commit_hash", None),
        "gpu": torch.cuda.get_device_name(0),
        "gpu_memory_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2),
        "versions": {package: version(package) for package in ("torch", "transformers", "peft", "trl", "vllm", "datasets")},
        "verification": verification,
        "max_training_prompt_tokens": max_prompt_tokens,
        "training_steps": trainer.state.global_step,
        "train_log_history": trainer.state.log_history,
        "validation": validation_metrics,
        "test": test_metrics,
        "elapsed_seconds": round(time.time() - started, 2),
        "peak_gpu_memory_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "runtime": {"python": platform.python_version(), "torch_cuda": torch.version.cuda},
    }
    _write_json(f"{ARTIFACT_DIR}/result.json", result)
    _write_json(f"{ARTIFACT_DIR}/status.json", result)
    volume.commit()
    return result


def _training_args(max_steps, output_dir, completion_length):
    from trl import GRPOConfig

    return GRPOConfig(
        output_dir=output_dir,
        max_steps=max_steps,
        per_device_train_batch_size=16,
        gradient_accumulation_steps=16,
        steps_per_generation=16,
        num_generations=4,
        max_completion_length=completion_length,
        learning_rate=1e-4,
        lr_scheduler_type="constant",
        optim="adamw_torch",
        weight_decay=0.0,
        beta=0.0,
        loss_type="grpo",
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        max_grad_norm=1.0,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        use_vllm=True,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=0.30,
        vllm_max_model_length=896,
        save_strategy="steps",
        save_steps=40,
        save_total_limit=1,
        logging_strategy="steps",
        logging_steps=1,
        report_to="none",
        seed=42,
        data_seed=42,
        shuffle_dataset=False,
        remove_unused_columns=False,
        disable_tqdm=True,
    )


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


def _completion_text(completion):
    return completion[-1]["content"] if isinstance(completion, list) else str(completion)


def _reward(completions, answer, **kwargs):
    return [float(_last_number(_completion_text(completion)) == str(gold)) for completion, gold in zip(completions, answer)]


def _evaluate(model, tokenizer, dataset, output_path):
    import json
    import re
    import torch

    strict_re = re.compile(r"####\s*[-+]?(?:\d+(?:,\d{3})*|\d+)(?:\.\d+)?\s*$")
    counters = {"total": 0, "lenient_correct": 0, "strict_correct": 0, "format_compliant": 0, "truncated": 0, "completion_tokens": 0}
    model.eval()
    with open(output_path, "w") as handle, torch.inference_mode():
        for start in range(0, len(dataset), 8):
            batch = dataset.select(range(start, min(start + 8, len(dataset))))
            prompts = [tokenizer.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True) for row in batch]
            encoded = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=384).to(model.device)
            outputs = model.generate(**encoded, do_sample=False, max_new_tokens=512, use_cache=True, pad_token_id=tokenizer.eos_token_id)
            for row, output, prompt_length in zip(batch, outputs, encoded["attention_mask"].sum(dim=1).tolist()):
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
                handle.write(json.dumps({"answer": row["answer"], "completion": completion, "numerical_prediction": numeric, "lenient_correct": lenient_correct, "strict_correct": strict_correct, "format_compliant": compliant, "truncated": truncated}) + "\n")
    total = counters["total"]
    return {
        **counters,
        "lenient_accuracy": counters["lenient_correct"] / total,
        "strict_accuracy": counters["strict_correct"] / total,
        "format_compliance": counters["format_compliant"] / total,
        "accuracy_given_compliant_format": (counters["strict_correct"] / counters["format_compliant"] if counters["format_compliant"] else None),
        "truncation_rate": counters["truncated"] / total,
        "mean_completion_length": counters["completion_tokens"] / total,
    }


@app.local_entrypoint()
def main():
    preflight.remote()
    train_and_evaluate.remote()
