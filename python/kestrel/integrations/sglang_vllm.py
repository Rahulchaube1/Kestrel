"""SGLang RadixAttention & vLLM Automatic Prefix Caching launch & registration helpers."""

from __future__ import annotations

from kestrel.client import KestrelClient
from kestrel.preflight.mismatch_compiler import MixedPrecisionPlan


def build_vllm_launch_args(
    plan: MixedPrecisionPlan,
    model: str,
    *,
    port: int = 8000,
    tensor_parallel_size: int = 1,
) -> list[str]:
    """Generate production `vllm serve` CLI flags from Kestrel's compiled MixedPrecisionPlan."""
    cfg = plan.vllm_config
    args = [
        "vllm",
        "serve",
        model,
        "--port",
        str(port),
        "--tensor-parallel-size",
        str(tensor_parallel_size),
        "--enable-prefix-caching",
        "--kv-cache-dtype",
        str(cfg.get("kv_cache_dtype", "auto")),
    ]
    quant = cfg.get("quantization")
    if quant and quant != "bf16":
        args.extend(["--quantization", str(quant)])
    return args


def build_sglang_launch_args(
    plan: MixedPrecisionPlan,
    model: str,
    *,
    port: int = 30000,
    tp_size: int = 1,
) -> list[str]:
    """Generate production SGLang server CLI flags with RadixAttention enabled."""
    cfg = plan.sglang_config
    args = [
        "python3",
        "-m",
        "sglang.launch_server",
        "--model-path",
        model,
        "--port",
        str(port),
        "--tp",
        str(tp_size),
        "--kv-cache-dtype",
        str(cfg.get("kv_cache_dtype", "bf16")),
    ]
    quant = cfg.get("quantization")
    if quant and quant != "bf16":
        args.extend(["--quantization", str(quant)])
    return args


def register_inference_fleet(
    client: KestrelClient,
    endpoints: list[str],
    *,
    engine: str = "sglang",
    max_concurrent: int = 64,
    spot_instance: bool = False,
) -> list[dict]:
    """Register one or more vLLM/SGLang workers into Kestrel's elastic Radix Router."""
    registered = []
    for idx, ep in enumerate(endpoints):
        registered.append(
            client.register_worker(
                worker_id=f"{engine}-worker-{idx}",
                endpoint=ep,
                engine=engine,
                max_concurrent=max_concurrent,
                spot_instance=spot_instance,
            )
        )
    return registered
