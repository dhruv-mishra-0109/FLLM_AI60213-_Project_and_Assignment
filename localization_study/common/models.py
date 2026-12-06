"""Model initialization, TinyLoRA adapter injection, and parameter verification."""

import torch
from peft import TaskType, TinyLoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from common.config import MODEL_ID, MODEL_REVISION


def load_model_and_tokenizer(target_modules, seed=42, r=2, u=13):
    """Loads Qwen2.5-3B-Instruct and injects TinyLoRA into the specified target modules."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        dtype=torch.bfloat16,
        device_map="cuda",
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    peft_config = TinyLoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=r,
        u=u,
        weight_tying=1.0,
        projection_seed=seed,
        save_projection=True,
        init_weights=True,
        tinylora_dropout=0.0,
        bias="none",
        modules_to_save=None,
        target_modules=target_modules,
    )
    model = get_peft_model(model, peft_config)

    # Verification
    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    unique_trainable = {id(p): (name, p) for name, p in trainable}
    target_names = [
        name for name, _ in model.named_modules()
        if any(name.endswith(f".{target}") for target in target_modules)
    ]

    verification = {
        "unique_trainable_parameter_objects": len(unique_trainable),
        "trainable_scalar_count": sum(p.numel() for _, p in unique_trainable.values()),
        "trainable_dtypes": sorted({str(p.dtype) for _, p in unique_trainable.values()}),
        "initial_vector_is_zero": all(
            torch.count_nonzero(p).item() == 0 for _, p in unique_trainable.values()
        ),
        "injected_target_module_count": len(target_names),
        "lm_head_adapted": any("lm_head" in name for name in target_names),
    }

    return model, tokenizer, verification
