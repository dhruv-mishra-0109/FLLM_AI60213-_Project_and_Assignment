"""Experiment D: Qwen2.5-3B-Instruct + TinyLoRA GRPO — All 7 projections, EARLY layers only (0–17).

Experimental matrix
-------------------
  Target modules : q, k, v, o, gate, up, down  (all 7)
  Layers         : 0–17  (first 18 of 36 transformer blocks)
  Adapted modules: 18 × 7 = 126
  u=13, weight_tying=1.0

Design note
-----------
TinyLoraConfig does not support depth-based layer filtering natively.
We build an EXPLICIT list of fully-qualified module names
  e.g. "model.layers.0.self_attn.q_proj", "model.layers.1.mlp.gate_proj", …
covering only blocks 0-17, and pass that list as target_modules.
After get_peft_model() we verify injected module names to confirm no other
layers were accidentally adapted (e.g. the lm_head or layers 18-35).

Seed: 42  (identical to Experiment A)
GPU : NVIDIA A100-80GB
"""

import modal

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
MODEL_REVISION = "main"
SEED = 42
RUN_NAME = f"experiment_d_early_layers_0to17_seed{SEED}"
VOLUME_NAME = "tinylora-experiment-artifacts"
ARTIFACT_DIR = f"/artifacts/{RUN_NAME}"

# Layer ranges
EARLY_LAYER_START = 0
EARLY_LAYER_END = 17   # inclusive → blocks 0, 1, …, 17  (18 blocks)
NUM_LAYERS = 36        # Qwen2.5-3B has 36 transformer blocks

ALL_PROJ_TYPES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

# Fully-qualified module names for layers 0-17 only.
# self_attn projections live at  model.layers.{i}.self_attn.{proj}
# MLP projections live at        model.layers.{i}.mlp.{proj}
ATTN_PROJS = ["q_proj", "k_proj", "v_proj", "o_proj"]
MLP_PROJS  = ["gate_proj", "up_proj", "down_proj"]

TARGET_MODULES = []
for layer_idx in range(EARLY_LAYER_START, EARLY_LAYER_END + 1):
    for proj in ATTN_PROJS:
        TARGET_MODULES.append(f"model.layers.{layer_idx}.self_attn.{proj}")
    for proj in MLP_PROJS:
        TARGET_MODULES.append(f"model.layers.{layer_idx}.mlp.{proj}")

EXPECTED_ADAPTED_COUNT = (EARLY_LAYER_END - EARLY_LAYER_START + 1) * len(ALL_PROJ_TYPES)  # 126

# ---------------------------------------------------------------------------
# Modal plumbing
# ---------------------------------------------------------------------------
app = modal.App("tinylora-experiment-d")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install("torch", "transformers", "peft", "trl[vllm]", "datasets", "accelerate")
    .env({"HF_HOME": "/artifacts/hf-cache", "TOKENIZERS_PARALLELISM": "false"})
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _write_json(path, value):
    import json
    from pathlib import Path

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(value, fh, indent=2, sort_keys=True, default=str)


def _prompt(question):
    return (
        "Solve the following math problem. Show your reasoning. "
        "End with the answer as #### number.\n\n" + question
    )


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
    return [
        float(_last_number(_completion_text(c)) == str(gold))
        for c, gold in zip(completions, answer)
    ]


def _build_peft_config(target_modules, seed=SEED):
    from peft import TaskType, TinyLoraConfig
    return TinyLoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=2,
        u=13,
        weight_tying=1.0,
        projection_seed=seed,
        save_projection=True,
        init_weights=True,
        tinylora_dropout=0.0,
        bias="none",
        modules_to_save=None,
        target_modules=target_modules,  # explicit fully-qualified names
    )


def _verify_layer_injection(model, expected_start, expected_end, all_proj_types):
    """
    Confirms that PEFT injected adapters into EXACTLY the expected layer range
    and no other layers (especially not lm_head or layers outside the range).
    Returns a detailed verification dict.
    """
    import re

    adapted_names = [
        name for name, _ in model.named_modules()
        if hasattr(model.get_submodule(name) if hasattr(model, 'get_submodule') else None, 'active_adapter')
        or "lora" in type(model.get_submodule(name)).__name__.lower()
        if name  # skip empty root
    ]

    # More reliable: scan for modules whose base_layer weight is a Linear
    # and that have a tinylora_A / lora_A attribute (peft wraps them)
    injected = []
    for name, module in model.named_modules():
        # TinyLoRA / LoRA wrapped modules have a 'base_layer' attribute
        if hasattr(module, "base_layer"):
            injected.append(name)

    # Parse layer indices from injected names
    layer_indices_found = set()
    proj_types_found = set()
    unexpected = []
    for name in injected:
        m = re.search(r"model\.layers\.(\d+)\.(self_attn|mlp)\.(\w+)", name)
        if m:
            idx = int(m.group(1))
            proj = m.group(3)
            layer_indices_found.add(idx)
            proj_types_found.add(proj)
            if idx < expected_start or idx > expected_end:
                unexpected.append(name)
        else:
            unexpected.append(name)   # e.g. lm_head — should NOT appear

    expected_indices = set(range(expected_start, expected_end + 1))
    expected_names = set(TARGET_MODULES)
    missing_indices = sorted(expected_indices - layer_indices_found)
    extra_indices = sorted(layer_indices_found - expected_indices)

    return {
        "total_injected_modules": len(injected),
        "expected_injected_modules": EXPECTED_ADAPTED_COUNT,
        "layer_range_requested": f"{expected_start}–{expected_end}",
        "layer_indices_found": sorted(layer_indices_found),
        "proj_types_found": sorted(proj_types_found),
        "missing_layer_indices": missing_indices,
        "extra_layer_indices": extra_indices,
        "unexpected_modules": unexpected,
        "exact_target_names": set(injected) == expected_names,
        "layer_range_correct": (
            len(injected) == EXPECTED_ADAPTED_COUNT
            and set(injected) == expected_names
            and layer_indices_found == expected_indices
            and len(unexpected) == 0
            and proj_types_found == set(all_proj_types)
        ),
    }


def _training_args(max_steps, output_dir, completion_length=512, seed=SEED):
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
        save_steps=5,
        save_total_limit=3,
        logging_strategy="steps",
        logging_steps=1,
        report_to="none",
        seed=seed,
        data_seed=seed,
        shuffle_dataset=False,
        remove_unused_columns=False,
        disable_tqdm=True,
    )


def _evaluate(model, tokenizer, dataset, output_path):
    import json, re, torch

    strict_re = re.compile(r"####\s*[-+]?(?:\d+(?:,\d{3})*|\d+)(?:\.\d+)?\s*$")
    counters = {
        "total": 0, "lenient_correct": 0, "strict_correct": 0,
        "format_compliant": 0, "truncated": 0, "completion_tokens": 0,
    }
    model.eval()
    tokenizer.padding_side = "left"
    with open(output_path, "w") as fh, torch.inference_mode():
        for start in range(0, len(dataset), 16):
            batch = dataset.select(range(start, min(start + 16, len(dataset))))
            prompts = [
                tokenizer.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True)
                for r in batch
            ]
            encoded = tokenizer(
                prompts, return_tensors="pt", padding=True,
                truncation=True, max_length=384
            ).to(model.device)
            outputs = model.generate(
                **encoded, do_sample=False, max_new_tokens=512,
                use_cache=True, pad_token_id=tokenizer.eos_token_id,
            )
            prompt_len = encoded["input_ids"].shape[1]
            for row, out in zip(batch, outputs):
                completion_ids = out[prompt_len:]
                completion = tokenizer.decode(completion_ids, skip_special_tokens=True)
                numeric = _last_number(completion)
                compliant = bool(strict_re.search(completion))
                lenient_ok = numeric == str(row["answer"])
                strict_ok = compliant and lenient_ok
                truncated = len(completion_ids) >= 512
                counters["total"] += 1
                counters["lenient_correct"] += int(lenient_ok)
                counters["strict_correct"] += int(strict_ok)
                counters["format_compliant"] += int(compliant)
                counters["truncated"] += int(truncated)
                counters["completion_tokens"] += len(completion_ids)
                fh.write(json.dumps({
                    "answer": row["answer"], "completion": completion,
                    "numerical_prediction": numeric, "lenient_correct": lenient_ok,
                    "strict_correct": strict_ok, "format_compliant": compliant,
                    "truncated": truncated,
                }) + "\n")
    total = counters["total"]
    return {
        **counters,
        "lenient_accuracy": counters["lenient_correct"] / total,
        "strict_accuracy": counters["strict_correct"] / total,
        "format_compliance": counters["format_compliant"] / total,
        "accuracy_given_compliant_format": (
            counters["strict_correct"] / counters["format_compliant"]
            if counters["format_compliant"] else None
        ),
        "truncation_rate": counters["truncated"] / total,
        "mean_completion_length": counters["completion_tokens"] / total,
    }


# ---------------------------------------------------------------------------
# Modal functions
# ---------------------------------------------------------------------------
@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=1200,
    volumes={"/artifacts": volume},
)
def preflight():
    """Smoke-test: verify TinyLoRA is injected into exactly layers 0-17 and run 1 GRPO step."""
    import time
    import torch
    from datasets import load_dataset
    from peft import get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOTrainer

    started = time.time()
    _write_json(f"{ARTIFACT_DIR}/status.json", {"state": "preflight_running", "started_at": started})

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, dtype=torch.bfloat16, device_map="cuda"
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, _build_peft_config(TARGET_MODULES))

    # --- Layer-range verification (critical for D/E) ---
    layer_check = _verify_layer_injection(model, EARLY_LAYER_START, EARLY_LAYER_END, ALL_PROJ_TYPES)
    if not layer_check["layer_range_correct"]:
        raise RuntimeError(
            f"[Exp D] Layer injection verification FAILED.\n"
            f"  Expected layers 0-17 with all 7 proj types.\n"
            f"  Missing layers : {layer_check['missing_layer_indices']}\n"
            f"  Extra layers   : {layer_check['extra_layer_indices']}\n"
            f"  Unexpected mods: {layer_check['unexpected_modules']}\n"
            f"  Proj types found: {layer_check['proj_types_found']}"
        )

    unique_trainable = {id(p): (n, p) for n, p in model.named_parameters() if p.requires_grad}
    verification = {
        "unique_trainable_parameter_objects": len(unique_trainable),
        "trainable_scalar_count": sum(p.numel() for _, p in unique_trainable.values()),
        "experiment": "D — early_layers_0_to_17",
        "layer_range": "0–17",
        "target_proj_types": ALL_PROJ_TYPES,
        "layer_injection_check": layer_check,
    }

    dataset = load_dataset("openai/gsm8k", "main", split="train[:64]")
    dataset = dataset.map(
        lambda row: {
            "prompt": [{"role": "user", "content": _prompt(row["question"])}],
            "answer": _gold_answer(row["answer"]),
        },
        remove_columns=dataset.column_names,
    )
    args = _training_args(max_steps=1, output_dir=f"{ARTIFACT_DIR}/preflight", completion_length=64)
    trainer = GRPOTrainer(
        model=model, reward_funcs=_reward, args=args,
        train_dataset=dataset, processing_class=tokenizer,
    )
    trainer.train()

    result = {
        "state": "preflight_passed",
        "elapsed_seconds": round(time.time() - started, 2),
        "gpu": torch.cuda.get_device_name(0),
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
    """Full GRPO training + validation + test evaluation for Experiment D (early layers 0-17)."""
    import json
    import platform
    import random
    import time
    from importlib.metadata import version
    from pathlib import Path

    import torch
    from datasets import load_dataset
    from peft import get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.trainer_callback import TrainerCallback
    from trl import GRPOTrainer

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

    # --- Reproducibility (same seed as Experiment A) ---
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    # --- Dataset (identical split to Experiment A) ---
    raw_train = load_dataset("openai/gsm8k", "main", split="train")
    raw_test = load_dataset("openai/gsm8k", "main", split="test")
    split_order = list(range(len(raw_train)))
    random.Random(SEED).shuffle(split_order)
    pilot_indices = split_order[:320]
    validation_indices = split_order[320:832]
    main_indices = split_order[832:3392]
    _write_json(
        f"{ARTIFACT_DIR}/split_indices.json",
        {"seed": SEED, "pilot": pilot_indices, "validation": validation_indices, "main": main_indices},
    )
    main_data = _format_dataset(raw_train.select(main_indices))
    validation_data = _format_dataset(raw_train.select(validation_indices))
    test_data = _format_dataset(raw_test)

    # --- Model ---
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    max_prompt_tokens = max(
        len(tokenizer.apply_chat_template(r["prompt"], tokenize=True, add_generation_prompt=True))
        for r in main_data
    )
    if max_prompt_tokens > 384:
        raise RuntimeError(f"Training prompt exceeds 384-token limit: {max_prompt_tokens}")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, dtype=torch.bfloat16, device_map="cuda"
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Inject TinyLoRA into all 7 projections of layers 0-17 ONLY.
    # target_modules is an explicit list of 126 fully-qualified names.
    # Layers 18-35 and lm_head remain fully frozen.
    model = get_peft_model(model, _build_peft_config(TARGET_MODULES))

    # --- Layer-range verification (must pass before training) ---
    layer_check = _verify_layer_injection(model, EARLY_LAYER_START, EARLY_LAYER_END, ALL_PROJ_TYPES)
    if not layer_check["layer_range_correct"]:
        raise RuntimeError(
            f"[Exp D] Layer injection FAILED before training.\n"
            f"  Missing layers : {layer_check['missing_layer_indices']}\n"
            f"  Extra layers   : {layer_check['extra_layer_indices']}\n"
            f"  Unexpected mods: {layer_check['unexpected_modules']}"
        )

    # --- Standard parameter verification ---
    unique_trainable = {id(p): (n, p) for n, p in model.named_parameters() if p.requires_grad}
    verification = {
        "unique_trainable_parameter_objects": len(unique_trainable),
        "trainable_scalar_count": sum(p.numel() for _, p in unique_trainable.values()),
        "trainable_dtypes": sorted({str(p.dtype) for _, p in unique_trainable.values()}),
        "initial_vector_is_zero": all(
            torch.count_nonzero(p).item() == 0 for _, p in unique_trainable.values()
        ),
        "experiment": "D — early_layers_0_to_17",
        "layer_range": "0–17",
        "target_proj_types": ALL_PROJ_TYPES,
        "layer_injection_check": layer_check,
    }
    initial_vector = next(iter(unique_trainable.values()))[1].detach().cpu().tolist()
    _write_json(f"{ARTIFACT_DIR}/initial_trainable_vector.json", initial_vector)
    _write_json(f"{ARTIFACT_DIR}/verification.json", verification)
    _write_json(f"{ARTIFACT_DIR}/target_modules_list.json", TARGET_MODULES)  # all 126 names
    volume.commit()

    # --- Callbacks ---
    class RewardLogCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs:
                return
            with open(attempt_dir / "per_update_metrics.jsonl", "a") as fh:
                fh.write(json.dumps({"step": state.global_step, **logs}, default=str) + "\n")
            step = state.global_step
            model_ref = kwargs.get("model")
            if model_ref is not None and step % 5 == 0:
                params = [p for p in model_ref.parameters() if p.requires_grad]
                if params:
                    vec = params[0].detach().cpu().tolist()
                    _write_json(
                        attempt_dir / f"trainable_vector_step_{step}.json",
                        {"step": step, "vector": vec},
                    )
                    volume.commit()

    args = _training_args(max_steps=40, output_dir=f"{ARTIFACT_DIR}/trainer")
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
    trainer.save_model(f"{ARTIFACT_DIR}/final_adapter")
    _write_json(f"{ARTIFACT_DIR}/status.json", {
        "state": "evaluating",
        "training_elapsed_seconds": round(time.time() - started, 2),
    })
    volume.commit()

    # --- Evaluation ---
    model.config.use_cache = True
    model.gradient_checkpointing_disable()
    val_metrics = _evaluate(model, tokenizer, validation_data, f"{ARTIFACT_DIR}/validation_predictions.jsonl")
    test_metrics = _evaluate(model, tokenizer, test_data, f"{ARTIFACT_DIR}/test_predictions.jsonl")

    result = {
        "state": "completed",
        "run_name": RUN_NAME,
        "experiment": "D — early_layers_0_to_17",
        "layer_range": "0–17",
        "target_proj_types": ALL_PROJ_TYPES,
        "total_adapted_modules": EXPECTED_ADAPTED_COUNT,
        "seed": SEED,
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "model_commit": getattr(model.config, "_commit_hash", None),
        "gpu": torch.cuda.get_device_name(0),
        "gpu_memory_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2),
        "peak_gpu_memory_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "versions": {pkg: version(pkg) for pkg in ("torch", "transformers", "peft", "trl", "vllm", "datasets")},
        "verification": verification,
        "max_training_prompt_tokens": max_prompt_tokens,
        "training_steps": trainer.state.global_step,
        "train_log_history": trainer.state.log_history,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "elapsed_seconds": round(time.time() - started, 2),
        "runtime": {"python": platform.python_version(), "torch_cuda": torch.version.cuda},
    }
    _write_json(f"{ARTIFACT_DIR}/result.json", result)
    _write_json(f"{ARTIFACT_DIR}/status.json", result)
    volume.commit()
    return result


@app.local_entrypoint()
def main():
    preflight.remote()
    train_and_evaluate.remote()
