"""Trainer callbacks for per-step metrics logging, best-model tracking, and volume commits."""

import json
from pathlib import Path
from transformers.trainer_callback import TrainerCallback


class TinyLoRACheckpointCallback(TrainerCallback):
    """Logs rewards per update, saves trainable TinyLoRA vectors every N steps,

    tracks the best reward checkpoint, and commits to the Modal volume.
    """

    def __init__(self, artifact_dir, volume=None, save_every_n_steps=5, attempt_dir=None):
        self.artifact_dir = Path(artifact_dir)
        self.attempt_dir = Path(attempt_dir) if attempt_dir else self.artifact_dir
        self.volume = volume
        self.save_every_n_steps = save_every_n_steps
        self.best_reward = -1.0
        self.best_step = 0
        self.metrics_file = self.attempt_dir / "per_update_metrics.jsonl"
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.attempt_dir.mkdir(parents=True, exist_ok=True)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return

        step = state.global_step
        log_record = {"step": step, **logs}

        with open(self.metrics_file, "a") as handle:
            handle.write(json.dumps(log_record, default=str) + "\n")

        # Track reward and save best checkpoint
        reward_keys = (
            "rewards/compute_reward/mean",
            "rewards/_reward/mean",
            "reward",
        )
        current_reward = next((logs[key] for key in reward_keys if key in logs), None)
        model = kwargs.get("model")

        if model is not None and current_reward is not None:
            trainable_params = [p for p in model.parameters() if p.requires_grad]
            if trainable_params:
                vector_data = trainable_params[0].detach().cpu().tolist()

                # Periodic checkpoint every N steps
                if step % self.save_every_n_steps == 0:
                    ckpt_file = self.attempt_dir / f"trainable_vector_step_{step}.json"
                    with open(ckpt_file, "w") as f:
                        json.dump({"step": step, "vector": vector_data, "reward": current_reward}, f, indent=2)

                # Best reward checkpoint
                if float(current_reward) > self.best_reward:
                    self.best_reward = float(current_reward)
                    self.best_step = step
                    best_file = self.attempt_dir / "best_trainable_vector.json"
                    with open(best_file, "w") as f:
                        json.dump(
                            {"best_step": self.best_step, "best_reward": self.best_reward, "vector": vector_data},
                            f,
                            indent=2,
                        )

        # Commit volume periodically to guarantee persistence
        if self.volume is not None and step % self.save_every_n_steps == 0:
            try:
                self.volume.commit()
            except Exception as e:
                print(f"[Warning] Volume commit failed at step {step}: {e}")
