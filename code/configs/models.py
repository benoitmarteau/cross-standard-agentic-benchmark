"""Model registry. All weights are local (no downloads).

tp_size = tensor-parallel GPUs; chosen so each model fits one PACE-ICE H200 node
within the 16 GPU-hour/job budget. max_model_len caps the vLLM KV-cache context.
"""
from configs.paths import MODELS_DIR

MODELS = {
    # ---- pilot ----
    "llama31-8b": {
        "path": str(MODELS_DIR / "Llama-3.1-8B-Instruct"),
        "tp_size": 1,
        "max_model_len": 32768,
    },
    "gemma3-27b": {
        "path": str(MODELS_DIR / "gemma-3-27b-it"),
        "tp_size": 2,
        "max_model_len": 32768,
    },
    # ---- available for scale-up (verified present under MODELS_DIR) ----
    "llama33-70b": {
        "path": str(MODELS_DIR / "Llama-3.3-70B-Instruct"),
        "tp_size": 4,   # 4x H200 for ~2x generation throughput on the fhir_sql long pole (10k sweep tail)
        "max_model_len": 32768,
    },
    "llama4-scout": {
        "path": str(MODELS_DIR / "Llama-4-Scout-17B-16E-Instruct"),
        "tp_size": 2,   # tp=4 GARBLED (MoE numerical corruption -> multilingual-token SQL, ~99% raw error);
        "max_model_len": 32768,   # tp=2 is the clean config (same as gpt-oss/med42). Needs spawn (multimodal).
    },
    "gemma4-31b": {
        "path": str(MODELS_DIR / "gemma-4-31B-it"),
        "tp_size": 2,
        "max_model_len": 32768,
    },
    "gemma4-26b-a4b": {
        "path": str(MODELS_DIR / "gemma-4-26B-A4B-it"),
        # tp=1 (2026-07-06): 26B fits on ONE H200 (48.5GiB); tp=1 avoids the contention-driven tp>=2
        # NCCL init/warmup deadlock on the H200/driver-595/nccl-2.27.5 stack, and is verified numerically
        # IDENTICAL to tp=2 (5/5 greedy). Lets us run many parallel 1-GPU SLURM jobs with no hang.
        "tp_size": 1,
        "max_model_len": 32768,
    },
    "gemma4-e4b": {
        "path": str(MODELS_DIR / "gemma-4-E4B-it"),   # ~4.5B effective; smallest gemma-4 (family test)
        "tp_size": 1,
        "max_model_len": 32768,
    },
    "medgemma-27b": {
        "path": str(MODELS_DIR / "medgemma-27b-it"),
        "tp_size": 2,
        "max_model_len": 32768,
    },
    "med42-8b": {
        "path": str(MODELS_DIR / "Llama3-Med42-8B"),
        "tp_size": 1,
        "max_model_len": 8192,
    },
    "mistral-7b": {
        "path": str(MODELS_DIR / "Mistral-7B-Instruct-v0.3"),
        "tp_size": 1,
        "max_model_len": 32768,
    },
    "biomistral-7b": {
        "path": str(MODELS_DIR / "BioMistral-7B-DARE"),
        "tp_size": 1,
        "max_model_len": 32768,
    },
    "med42-70b": {
        "path": str(MODELS_DIR / "Llama3-Med42-70B"),
        "tp_size": 2,   # tp=4 produced degenerate token garbage on this finetune; tp=2 is the validated config
        "max_model_len": 8192,
    },
    # medical-tuned (Llama-based; non-Chinese)
    "openbio-70b": {
        "path": str(MODELS_DIR / "OpenBioLLM-70B"),
        "tp_size": 2,
        "max_model_len": 8192,
    },
    # NOTE: Meditron-70B is NOT usable — the local dir holds only a README (no weights/tokenizer),
    # and disk is 98% full so re-downloading 140GB is infeasible. Dropped from the sweep.
    # OpenBioLLM-70B is the clinical 70B that IS present and ran. (kept here for the record)
    "meditron-70b": {
        "path": str(MODELS_DIR / "Meditron-70B"),
        "tp_size": 2,
        "max_model_len": 4096,
    },
    # OpenAI open-weight (non-Chinese)
    "gpt-oss-20b": {
        "path": str(MODELS_DIR / "gpt-oss-20b"),
        "tp_size": 1,
        "max_model_len": 32768,
        "enforce_eager": True,   # disable CUDA graphs (gpt-oss hit c10::AcceleratorError during graph capture)
    },
    "gpt-oss-120b": {
        "path": str(MODELS_DIR / "gpt-oss-120b"),
        "tp_size": 2,   # tp=4 produced degenerate garbage; testing tp=2 (120B fits 2x141GB H200)
        "max_model_len": 32768,
        "enforce_eager": True,
    },
    # Muse-Glimmer-30B (downloaded 2026-08-10). RUNS on vLLM 0.28.0 (envs/vllm028_env), NOT on the
    # panel's 0.19.1. An earlier note here called it unrunnable and blamed transformers; that was
    # wrong. The real blocker was flashinfer, which JIT-compiles its sampler by shelling out to
    # `ninja`. That binary lives in vllm028_env/bin, a directory the job scripts never put on PATH
    # (they call $E/bin/python by absolute path), so warmup died with FileNotFoundError: 'ninja'.
    # With PATH fixed, or VLLM_USE_FLASHINFER_SAMPLER=0, it loads and generates normally: 55.8 GiB
    # of weights, 65.4 GiB KV cache, tp=1 on one H200.
    # Scored F1 0.333 against Gemma-4-31B's 0.334 on a 15-question raw/baseline smoke test, so it
    # changes no ranking (rebuttal/muse_glimmer_test/MUSE_RESULT.md).
    # Deliberately NOT in ALL_SWEEP_MODELS: it needs a different vLLM than the 600,520 existing
    # traces, so it stays an isolated side experiment.
    "muse-glimmer-30b": {
        "path": str(MODELS_DIR / "Muse-Glimmer-30B"),
        "tp_size": 1,            # 30B bf16 fits one H200; tp=1 avoids the NCCL contention hang
        "max_model_len": 32768,
        "enforce_eager": True,
    },
}

# PACE policy: NO Chinese-origin models (Qwen, DeepSeek, Yi, InternLM, ...). All below are
# US/EU/Google/Meta/Mistral/OpenAI-origin. Verify before adding any model.
# Grouped by tensor-parallel size so the SLURM sweep can request the right gres per group.
MODELS_TP2 = ["llama31-8b", "med42-8b", "mistral-7b", "gpt-oss-20b",          # tp1 (run on gres:2)
              "gemma3-27b", "gemma4-31b", "gemma4-26b-a4b", "medgemma-27b",   # tp2
              "llama33-70b", "openbio-70b"]   # meditron-70b dropped (weights absent locally)
MODELS_TP4 = ["llama4-scout", "gpt-oss-120b"]
ALL_SWEEP_MODELS = MODELS_TP2 + MODELS_TP4

# Models run in the pilot (one SLURM array task each).
PILOT_MODELS = ["llama31-8b", "gemma3-27b"]
