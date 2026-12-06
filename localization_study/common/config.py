"""Shared configuration constants and experiment module definitions."""

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
MODEL_REVISION = "main"
VOLUME_NAME = "tinylora-experiment-artifacts"

# Target module mappings for the 5 TinyLoRA experimental configurations.
ALL_PROJECTIONS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def _layer_target_modules(start, end):
    """Return fully qualified projection names for an inclusive layer range."""
    return [
        f"model.layers.{layer}.{location}.{projection}"
        for layer in range(start, end + 1)
        for location, projections in (
            ("self_attn", ALL_PROJECTIONS[:4]),
            ("mlp", ALL_PROJECTIONS[4:]),
        )
        for projection in projections
    ]


CONFIGURATIONS = {
    "a": {
        "name": "full_all_projections",
        "description": "All 7 linear projection layers (Attention + MLP)",
        "target_modules": [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    },
    "b": {
        "name": "attention_only",
        "description": "Attention projection layers only (q, k, v, o)",
        "target_modules": [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
        ],
    },
    "c": {
        "name": "mlp_only",
        "description": "MLP / Feed-Forward projection layers only (gate, up, down)",
        "target_modules": [
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    },
    "d": {
        "name": "early_layers_0_to_17",
        "description": "All 7 projections across early transformer blocks 0-17 only (18 x 7 = 126 modules)",
        "layer_range": (0, 17),
        "target_modules": _layer_target_modules(0, 17),
    },
    "e": {
        "name": "late_layers_18_to_35",
        "description": "All 7 projections across late transformer blocks 18-35 only (18 x 7 = 126 modules)",
        "layer_range": (18, 35),
        "target_modules": _layer_target_modules(18, 35),
    },
}

# Training Hyperparameters
MAX_STEPS = 40
PER_DEVICE_BATCH_SIZE = 16
GRADIENT_ACCUMULATION_STEPS = 16  # 64 questions (256 generations) per update -> 64 x 40 = 2,560 questions
NUM_GENERATIONS = 4
MAX_PROMPT_LENGTH = 384
MAX_COMPLETION_LENGTH = 512
VLLM_MAX_MODEL_LENGTH = 896
LEARNING_RATE = 1e-4

# Checkpointing interval (in steps)
SAVE_STEPS = 5
SAVE_TOTAL_LIMIT = 3

# Replication Seeds
DEFAULT_SEEDS = [42, 43]

