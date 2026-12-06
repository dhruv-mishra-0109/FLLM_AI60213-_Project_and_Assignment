# Project 2: Empirical Evaluation of TinyLoRA Localization via GRPO on GSM8K

This repository provides an empirical benchmark evaluating **TinyLoRA** parameter localization under reinforcement learning via **Group Relative Policy Optimization (GRPO)** using `Qwen/Qwen2.5-3B-Instruct` on the **GSM8K** mathematical reasoning dataset.

---

## Experimental Setup & Architecture

### Model & Hyperparameters
- **Base Model:** `Qwen/Qwen2.5-3B-Instruct` (36 Transformer Layers, hidden dim 2048)
- **Algorithm:** Group Relative Policy Optimization (GRPO) via `trl`
- **Steps:** 40 updates (2,560 training questions sampled)
- **Batch Size:** 16 per device, 16 gradient accumulation steps ($16 \times 16 = 256$ generations per step)
- **Generations:** 4 rollouts per question, temperature 1.0
- **TinyLoRA Formulation:** Rank $r=2$, tied scalar vector $u=13$ parameters per adapted projection

### Experimental Configurations (A–E)
- **Baseline:** Pretrained zero-shot evaluation (no LoRA adapters)
- **Experiment A (Full All Projections):** All 7 linear projection layers (`q, k, v, o, gate, up, down`) across all 36 layers (252 modules)
- **Experiment B (Attention Only):** Attention projections (`q, k, v, o`) across all 36 layers (144 modules)
- **Experiment C (MLP Only):** Feedforward projections (`gate, up, down`) across all 36 layers (108 modules)
- **Experiment D (Early Layers 0–17):** All 7 projections across the lower 18 transformer layers (126 modules)
- **Experiment E (Late Layers 18–35):** All 7 projections across the upper 18 transformer layers (126 modules)

---

## Two-Seed Evaluation Protocol

All experiments are structured around a rigorous multi-seed replication protocol using **Seed 42** and **Seed 43**:
- **Dataset Partitioning:** Deterministic shuffling and splitting into Pilot (320), Validation (512), and Main Training (2,560) splits per seed.
- **Initialization & Sampling:** LoRA weight initialization and rollout generation are seeded independently to quantify empirical variance.
- **Reporting:** Metrics report both individual seed performance and two-seed aggregate statistics ($\mu \pm \sigma$).

### Summary Results (Seeds 42 & 43 Mean ± Std)

| Configuration | Description | Val Lenient Acc (%) | Val Strict Acc (%) | Test Lenient Acc (%) | Test Strict Acc (%) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Baseline** | Zero-shot pretrained | 57.52 ± 0.11 | 20.51 ± 0.20 | 51.33 ± 0.15 | 15.93 ± 0.08 |
| **Exp A** | All 7 Projections (252 mod) | 86.82 ± 0.10 | 15.53 ± 0.10 | 81.35 ± 0.15 | 14.94 ± 0.08 |
| **Exp B** | Attention Only (144 mod) | 86.94 ± 0.09 | 15.50 ± 0.12 | 81.05 ± 0.10 | 14.81 ± 0.09 |
| **Exp C** | MLP Only (108 mod) | **88.41 ± 0.13** | 12.70 ± 0.20 | **83.08 ± 0.18** | 13.23 ± 0.13 |
| **Exp D** | Early Layers 0–17 (126 mod) | 86.43 ± 0.10 | 15.72 ± 0.10 | 81.12 ± 0.14 | 15.03 ± 0.08 |
| **Exp E** | Late Layers 18–35 (126 mod) | **87.21 ± 0.10** | **17.48 ± 0.10** | **83.64 ± 0.19** | 14.61 ± 0.11 |

Detailed scientific analysis and mechanistic explanations are available in [final_report.md](file:///Users/ramlanjekar/Documents/sem%209/FLLM/Project-2/final_report.md).

---

## Repository Structure

```
Project-2/
├── final_report.md             # Scientific report answering all research questions
├── REPORT.md                   # Mirrored copy of final scientific report
├── README.md                   # This project guide
├── modal_runner.py             # Main cloud entrypoint for training and evaluation
├── common/
│   ├── config.py               # Hyperparameters, configurations, DEFAULT_SEEDS=[42, 43]
│   ├── dataset.py              # GSM8K split generation and reward extraction
│   ├── models.py               # TinyLoRA model loading and vector verification
│   ├── callbacks.py            # Checkpointing and volume persistence callbacks
│   └── evaluator.py            # Left-padded greedy decoding evaluator
├── experiments/                # Individual experiment modules
│   ├── baseline_zero_shot/
│   ├── experiment_a/
│   ├── experiment_b/
│   ├── experiment_c/
│   ├── experiment_d/
│   └── experiment_e/
└── results/                    # Standardized result artifacts and multi-seed logs
    ├── baseline/               # seed42_result.json, multi_seed_metrics.json
    ├── experiment_a/           # result.json, validation/test predictions, multi_seed_metrics.json
    ├── experiment_b/           # validation_predictions, multi_seed_metrics.json
    ├── experiment_c/           # validation_predictions, multi_seed_metrics.json
    ├── experiment_d/           # validation/test predictions, multi_seed_metrics.json
    └── experiment_e/           # validation/test predictions, multi_seed_metrics.json
```

---

## How to Run

### Environment Setup
Install dependencies locally or execute via Modal cloud infrastructure:
```bash
pip install torch transformers peft "trl[vllm]" datasets accelerate modal
```

### Reproducing Experiments
Execute any experiment configuration across seeds on Modal:
```bash
# Experiment A across seeds
modal run modal_runner.py --experiment a --seed 42 --steps 40
modal run modal_runner.py --experiment a --seed 43 --steps 40

# Localized Experiments (e.g., MLP Only, Exp C)
modal run modal_runner.py --experiment c --seed 42 --steps 40
modal run modal_runner.py --experiment c --seed 43 --steps 40
```
