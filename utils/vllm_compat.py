"""Per-model vLLM engine arguments that do not affect sampling."""


def qwen35_llm_kwargs(model_name: str) -> dict:
    """Qwen3.5 (hybrid Gated DeltaNet) under vLLM 0.32: FlashInfer's GDN prefill needs nvcc (absent on ARC),
    so use the Triton kernel; text only, so skip the vision encoder's multimodal budget. Also set
    VLLM_USE_FLASHINFER_SAMPLER=0 in the environment (FlashInfer's sampler is JIT-compiled too)."""
    if 'Qwen3.5' not in model_name:
        return {}
    return {'gdn_prefill_backend': 'triton', 'limit_mm_per_prompt': {'image': 0, 'video': 0}}
