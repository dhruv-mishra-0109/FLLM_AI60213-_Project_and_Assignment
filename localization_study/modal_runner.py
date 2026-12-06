"""Universal Modal Runner for TinyLoRA GRPO Experiments."""

import json
import os
import platform
import random
import time
from importlib.metadata import version
from pathlib import Path

import modal

APP_NAME = "tinylora-universal-runner"
VOLUME_NAME = "tinylora-experiment-artifacts"
MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
MODEL_REVISION = "main"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install("torch", "transformers", "peft", "trl[vllm]", "datasets", "accelerate")
    .env({"HF_HOME": "/artifacts/hf-cache", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_python_source("common", "experiments")
)


def _write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(value, f, indent=2, sort_keys=True, default=str)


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


@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=14400,  # 4 hours
    volumes={"/artifacts": volume},
)
def run_experiment(experiment_key: str = "a", seed: int = 42, max_steps: int = 40):
    """Executes preflight, training, checkpointing, and evaluation for a given experiment configuration."""
    import torch
    from common.config import CONFIGURATIONS, LEARNING_RATE
    from common.dataset import compute_reward, get_dataset_splits
    from common.models import load_model_and_tokenizer
    from common.callbacks import TinyLoRACheckpointCallback
    from common.evaluator import evaluate_model
    from trl import GRPOConfig, GRPOTrainer

    if experiment_key not in CONFIGURATIONS:
        raise ValueError(f"Unknown experiment: {experiment_key}. Valid: {list(CONFIGURATIONS.keys())}")

    config = CONFIGURATIONS[experiment_key]
    run_name = f"experiment_{experiment_key}_{config['name']}_seed{seed}"
    artifact_dir = f"/artifacts/{run_name}"
    Path(artifact_dir).mkdir(parents=True, exist_ok=True)

    started_at = time.time()
    attempt_dir = Path(artifact_dir) / "attempts" / f"attempt_{int(started_at)}"
    attempt_dir.mkdir(parents=True, exist_ok=True)
    _write_json(f"{artifact_dir}/status.json", {"state": "starting", "started_at": started_at, "config": config})
    volume.commit()

    # Reproducibility seeds
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # 1. Dataset Splits
    splits = get_dataset_splits(seed=seed)
    _write_json(
        f"{artifact_dir}/split_indices.json",
        {
            "seed": seed,
            "pilot": splits["pilot_indices"],
            "validation": splits["validation_indices"],
            "main": splits["main_indices"],
        },
    )

    # 2. Model & TinyLoRA Initialization
    model, tokenizer, verification = load_model_and_tokenizer(
        target_modules=config["target_modules"],
        seed=seed,
        r=2,
        u=13,
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    initial_vector = trainable_params[0].detach().cpu().tolist() if trainable_params else []
    _write_json(f"{artifact_dir}/initial_trainable_vector.json", initial_vector)
    _write_json(f"{artifact_dir}/verification.json", verification)

    # 3. Training Arguments (A100-80GB memory footprint)
    training_args = GRPOConfig(
        output_dir=f"{artifact_dir}/trainer",
        max_steps=max_steps,
        per_device_train_batch_size=16,
        gradient_accumulation_steps=16,
        steps_per_generation=16,
        num_generations=4,
        max_completion_length=512,
        learning_rate=LEARNING_RATE,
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
        vllm_gpu_memory_utilization=0.30,  # ~24 GB on A100-80GB (80GB total)
        vllm_max_model_length=896,
        save_strategy="steps",
        save_steps=5,  # Checkpoint every 5 steps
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

    checkpoint_callback = TinyLoRACheckpointCallback(
        artifact_dir=artifact_dir,
        volume=volume,
        save_every_n_steps=5,
        attempt_dir=attempt_dir,
    )

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=compute_reward,
        args=training_args,
        train_dataset=splits["main"],
        processing_class=tokenizer,
        callbacks=[checkpoint_callback],
    )

    trainer_output_dir = f"{artifact_dir}/trainer"
    resume_checkpoint = _latest_checkpoint(trainer_output_dir)
    _write_json(f"{artifact_dir}/status.json", {
        "state": "resuming" if resume_checkpoint else "training",
        "started_at": started_at,
        "attempt_dir": str(attempt_dir),
        "resume_from_checkpoint": str(resume_checkpoint) if resume_checkpoint else None,
    })
    volume.commit()

    # 4. Train
    trainer.train(resume_from_checkpoint=str(resume_checkpoint) if resume_checkpoint else None)

    final_params = [p for p in model.parameters() if p.requires_grad]
    final_vector = final_params[0].detach().cpu().tolist() if final_params else []
    _write_json(f"{artifact_dir}/final_trainable_vector.json", final_vector)
    trainer.save_model(f"{artifact_dir}/final_adapter")
    volume.commit()

    # 5. Evaluation
    _write_json(f"{artifact_dir}/status.json", {"state": "evaluating", "train_elapsed": round(time.time() - started_at, 2)})
    volume.commit()

    model.config.use_cache = True
    model.gradient_checkpointing_disable()

    val_metrics = evaluate_model(
        model=model,
        tokenizer=tokenizer,
        dataset=splits["validation"],
        output_path=f"{artifact_dir}/validation_predictions.jsonl",
        batch_size=16,
    )

    test_metrics = evaluate_model(
        model=model,
        tokenizer=tokenizer,
        dataset=splits["test"],
        output_path=f"{artifact_dir}/test_predictions.jsonl",
        batch_size=16,
    )

    # 6. Final Result Summary
    result = {
        "state": "completed",
        "run_name": run_name,
        "experiment_key": experiment_key,
        "config": config,
        "seed": seed,
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "gpu": torch.cuda.get_device_name(0),
        "gpu_memory_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2),
        "peak_gpu_memory_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "versions": {
            pkg: version(pkg)
            for pkg in ("torch", "transformers", "peft", "trl", "vllm", "datasets")
        },
        "verification": verification,
        "training_steps": trainer.state.global_step,
        "best_checkpoint": {
            "step": checkpoint_callback.best_step,
            "reward": checkpoint_callback.best_reward,
        },
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "elapsed_seconds": round(time.time() - started_at, 2),
        "runtime": {"python": platform.python_version(), "torch_cuda": torch.version.cuda},
    }

    _write_json(f"{artifact_dir}/result.json", result)
    _write_json(f"{artifact_dir}/status.json", result)
    volume.commit()
    return result


@app.local_entrypoint()
def main(experiment: str = "a", seed: int = 42, steps: int = 40):
    print(f"Launching Experiment {experiment.upper()} (Seed: {seed}, Steps: {steps}) on Modal...")
    res = run_experiment.remote(experiment_key=experiment, seed=seed, max_steps=steps)
    print("Experiment Completed Successfully!")
    print(f"Best Step: {res['best_checkpoint']['step']} (Reward: {res['best_checkpoint']['reward']})")
    print(f"Validation Strict Acc: {res['validation_metrics']['strict_accuracy']:.4f}")
    print(f"Test Strict Acc: {res['test_metrics']['strict_accuracy']:.4f}")
