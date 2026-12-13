"""Offline vLLM chat wrapper (batched, deterministic).

Mirrors the proven offline pattern in llm_on_fhir/extract.py: load weights once with vllm.LLM(),
generate with a fixed SamplingParams. The system preamble is folded into the first user turn by
the caller, so conversations use only user/assistant roles — this avoids chat-template
system-role incompatibilities across model families (e.g. Gemma).
"""
from __future__ import annotations

from configs.experiment import TEMPERATURE, MAX_NEW_TOKENS, SEED


class VLLMChat:
    def __init__(self, model_path, tp_size=1, max_model_len=32768,
                 temperature=TEMPERATURE, max_new_tokens=MAX_NEW_TOKENS, seed=SEED,
                 enforce_eager=False):
        self.model_path = model_path
        self.tp_size = tp_size
        self.max_model_len = max_model_len
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.seed = seed
        self.enforce_eager = enforce_eager   # disable CUDA graphs (fixes gpt-oss c10::AcceleratorError)
        self._llm = None
        self._tok = None
        self._sp = None

    def _init(self):
        import os
        from vllm import LLM, SamplingParams
        from transformers import AutoTokenizer
        # Optional per-job tensor-parallel override (inert unless XSTD_TP is set). Lets a model that fits on
        # ONE GPU run tp=1 to sidestep the CUDA-13/NCCL tp>=2 init deadlock (#33041) that hangs fork AND spawn.
        tp = int(os.environ.get("XSTD_TP", self.tp_size))
        # Optional: force NCCL all-reduce instead of vLLM's custom CUDA-IPC all-reduce (inert unless set).
        # The custom P2P all-reduce deadlocks at warmup for large tp>=2 collectives on this driver stack
        # (e.g. llama4-scout 109B hangs at `allreduce_rms`); disabling it falls back to plain NCCL.
        extra = {}
        if os.environ.get("XSTD_DISABLE_CUSTOM_AR") == "1":
            extra["disable_custom_all_reduce"] = True
        # Optional pipeline parallelism (inert unless XSTD_PP set): splits layers across GPUs with
        # point-to-point send/recv instead of tp all-reduce/all-to-all collectives -- can run a big MoE
        # (llama4-scout) that deadlocks in the tp>=2 warmup collective. Numerically equivalent to tp.
        if os.environ.get("XSTD_PP"):
            extra["pipeline_parallel_size"] = int(os.environ["XSTD_PP"])
        self._tok = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True)
        self._llm = LLM(
            model=self.model_path,
            tensor_parallel_size=tp,
            max_model_len=self.max_model_len,
            gpu_memory_utilization=0.90,
            trust_remote_code=True,
            seed=self.seed,
            enforce_eager=self.enforce_eager,
            **extra,
        )
        self._sp = SamplingParams(
            temperature=self.temperature, max_tokens=self.max_new_tokens, seed=self.seed)

    def set_sampling(self, temperature=None, seed=None):
        """Adjust sampling between runs (used for self-consistency: re-run the loop with temp>0 and
        a fresh seed each sample). Safe to call before _init (stashes values) or after (rebuilds)."""
        if temperature is not None:
            self.temperature = temperature
        if seed is not None:
            self.seed = seed
        if self._llm is not None:
            from vllm import SamplingParams
            self._sp = SamplingParams(temperature=self.temperature, max_tokens=self.max_new_tokens,
                                      seed=self.seed)

    def generate_batch(self, conversations: list[list[dict]]) -> list[str]:
        """Back-compat: return just the texts (what the agent loops and tests historically expect)."""
        return [m["text"] for m in self.generate_batch_meta(conversations)]

    def generate_batch_meta(self, conversations: list[list[dict]]) -> list[dict]:
        """Like generate_batch but returns per-conversation cost metadata for the cost-accuracy
        analysis: {'text', 'prompt_tokens', 'completion_tokens', 'batch_seconds', 'batch_n'}.
        Token counts come straight from vLLM's RequestOutput (no re-tokenization). batch_seconds is
        the wall-clock for the WHOLE batched generate() call (identical on every row) and batch_n its
        size — callers attribute batch_seconds/batch_n per active task (a throughput-fair share; true
        per-request latency would need batch=1, see DESIGN).

        conversations: list of [{'role': 'user'|'assistant', 'content': str}, ...]. Long ReAct chains
        (esp. FHIR with verbose observations) can exceed the context window; vLLM hard-errors on that.
        We guard by tokenizing each prompt and, if it would overflow, keeping the head (system +
        question) and the most-recent tail and dropping the middle — graceful degrade, no batch crash."""
        import time
        if self._llm is None:
            self._init()
        budget = self.max_model_len - self.max_new_tokens - 16
        head_keep = 3072  # enough for the system prompt + schema + question
        prompts = []
        for c in conversations:
            s = self._tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True)
            ids = self._tok(s, add_special_tokens=False)["input_ids"]
            if len(ids) > budget:                       # only over-length prompts are trimmed
                ids = ids[:head_keep] + ids[-(budget - head_keep):]
                prompts.append({"prompt_token_ids": ids})
            else:                                        # normal prompts keep the exact string path
                prompts.append(s)
        t0 = time.time()
        outs = self._llm.generate(prompts, self._sp)
        dt = time.time() - t0
        n = len(outs)
        return [{"text": o.outputs[0].text,
                 "prompt_tokens": len(o.prompt_token_ids or []),
                 "completion_tokens": len(o.outputs[0].token_ids or []),
                 "batch_seconds": dt, "batch_n": n} for o in outs]
