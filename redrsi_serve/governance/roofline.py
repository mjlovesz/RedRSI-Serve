"""Analytical Heterogeneous Accelerator Speed-of-Light (Roofline) Model."""

from __future__ import annotations

import json
import pathlib
import re
from typing import Any, Dict, Optional


# ---------------------------------------------------------------------------
# Heterogeneous Accelerator Speed-of-Light (Roofline) Model (NVIDIA / Ascend 950DT / ROCm)
# ---------------------------------------------------------------------------

HARDWARE_SPECS: Dict[str, Dict[str, float]] = {
    # NVIDIA Hopper / High-Memory GPU / Ada / Ampere
    "H20G": {"bf16_tflops": 2250.0, "hbm_gb_s": 8000.0, "interconnect_gb_s": 1800.0},
    "B200": {"bf16_tflops": 2250.0, "hbm_gb_s": 8000.0, "interconnect_gb_s": 1800.0},
    "GB200": {"bf16_tflops": 2250.0, "hbm_gb_s": 8000.0, "interconnect_gb_s": 1800.0},
    "H20-3e": {"bf16_tflops": 148.0, "hbm_gb_s": 4800.0, "interconnect_gb_s": 900.0},
    "GPU-HM": {"bf16_tflops": 989.0, "hbm_gb_s": 4800.0, "interconnect_gb_s": 900.0},
    "H20": {"bf16_tflops": 148.0, "hbm_gb_s": 4000.0, "interconnect_gb_s": 900.0},
    "H800": {"bf16_tflops": 989.0, "hbm_gb_s": 3350.0, "interconnect_gb_s": 400.0},
    "H100": {"bf16_tflops": 989.0, "hbm_gb_s": 3350.0, "interconnect_gb_s": 900.0},
    "L40S": {"bf16_tflops": 362.0, "hbm_gb_s": 864.0, "interconnect_gb_s": 64.0},
    "L20": {"bf16_tflops": 119.5, "hbm_gb_s": 864.0, "interconnect_gb_s": 64.0},
    "A100": {"bf16_tflops": 312.0, "hbm_gb_s": 2039.0, "interconnect_gb_s": 600.0},
    "A800": {"bf16_tflops": 312.0, "hbm_gb_s": 2039.0, "interconnect_gb_s": 400.0},
    # Huawei Ascend NPU (950DT / 910C / 910B)
    "950DT": {"bf16_tflops": 750.0, "hbm_gb_s": 4000.0, "interconnect_gb_s": 784.0},
    "910C": {"bf16_tflops": 750.0, "hbm_gb_s": 3200.0, "interconnect_gb_s": 784.0},
    "910B": {"bf16_tflops": 376.0, "hbm_gb_s": 1600.0, "interconnect_gb_s": 392.0},
    # AMD Instinct ROCm
    "MI325X": {"bf16_tflops": 1307.0, "hbm_gb_s": 6000.0, "interconnect_gb_s": 896.0},
    "MI300X": {"bf16_tflops": 1307.0, "hbm_gb_s": 5300.0, "interconnect_gb_s": 896.0},
    # Alibaba Pingtouge Zhenwu PPU (PPU-ZW810E), 96 GiB HBM/card.  Figures are
    # conservative placeholders so the SOL model has a sane floor on this backend;
    # override with the measured `probed_hw` argument once on-device profiling is
    # available (see skills/ppu-810e/SKILL.md).  Name substring is matched below.
    "PPU-ZW810E": {"bf16_tflops": 400.0, "hbm_gb_s": 3200.0, "interconnect_gb_s": 800.0},
    "ZW810E": {"bf16_tflops": 400.0, "hbm_gb_s": 3200.0, "interconnect_gb_s": 800.0},
    # Baidu Kunlunxin XPU (`P800` / `P800 OAM`), 96 GiB HBM/card.
    "KUNLUNXIN P800": {"bf16_tflops": 395.0, "hbm_gb_s": 3600.0, "interconnect_gb_s": 768.0},
    "P800": {"bf16_tflops": 395.0, "hbm_gb_s": 3600.0, "interconnect_gb_s": 768.0},
}


def _infer_bytes_per_weight(cfg: Dict[str, Any], tcfg: Dict[str, Any]) -> float:
    qcfg = cfg.get("quantization_config") or tcfg.get("quantization_config") or {}
    qstr = json.dumps(qcfg).lower() if qcfg else ""
    if any(k in qstr for k in ("fp4", "nvfp4", "mxfp4", "int4", "w4", "4bit", "awq", "gptq")):
        return 0.55
    if any(k in qstr for k in ("fp8", "int8", "w8", "8bit", "compressed-tensors")):
        bits = qcfg.get("bits") or (qcfg.get("weights") or {}).get("num_bits")
        if bits == 4:
            return 0.55
        return 1.0
    dtype = str(tcfg.get("torch_dtype") or cfg.get("torch_dtype") or "bfloat16").lower()
    if "32" in dtype:
        return 4.0
    if "8" in dtype:
        return 1.0
    return 2.0


def _clean_hypothesis_text(text: str, max_chars: int = 1200) -> str:
    """Truncate long agent hypotheses cleanly at a word boundary without leaving dangling backticks."""
    s = re.sub(r"\s+", " ", str(text or "").strip())
    if len(s) > max_chars:
        cut = s[:max_chars]
        sp = cut.rfind(" ")
        if sp >= int(max_chars * 0.7):
            cut = cut[:sp]
        s = cut.rstrip(" ,;:-") + "..."
    if s.count("`") % 2 == 1:
        s += "`"
    return s


def compute_roofline_bounds(
    model_dir: pathlib.Path,
    gpu_name: str,
    tp_size: int,
    prefill_tokens_total: int,
    decode_tokens_total: int,
    active_decode_bs: int,
    spec_accept_len: float = 1.0,
    probed_hw: Optional[Dict[str, float]] = None,
    accelerator_profile: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute physical Speed-of-Light (SOL) lower-bound latency & max lossless throughput for ANY model & accelerator."""
    hw: Dict[str, float] = {"bf16_tflops": 350.0, "hbm_gb_s": 2400.0, "interconnect_gb_s": 400.0}
    matched_hw = False
    matched_key = ""
    g_low = (gpu_name or "").lower()
    for key, spec in HARDWARE_SPECS.items():
        if key.lower() in g_low:
            hw = dict(spec)
            matched_hw = True
            matched_key = key
            break
    # Guard against cloud BIOS marketing aliases (e.g., 80GB sm_90a Hopper reported under an L20-series label,
    # which would otherwise substring-match 48GB sm_89 Ada "L20").
    prof = accelerator_profile or {}
    prof_arch = str(prof.get("arch") or prof.get("torch_cuda_arch") or "").lower()
    prof_mem_gb = float(prof.get("mem_gb") or 0.0)
    if (
        ("90" in prof_arch or "9.0" in prof_arch)
        and prof_mem_gb >= 70.0
        and "h20" not in g_low
        and (not matched_hw or matched_key in ("L20", "L40S"))
    ):
        hw = dict(HARDWARE_SPECS["H800"])
        matched_hw = True
    if not matched_hw and probed_hw:
        hw.update({k: float(v) for k, v in probed_hw.items() if v and float(v) > 0})

    cfg_file = model_dir / "config.json"
    cfg = json.loads(cfg_file.read_text(encoding="utf-8")) if cfg_file.is_file() else {}
    tcfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg

    n_layers = int(tcfg.get("num_hidden_layers") or 32)
    hidden = int(tcfg.get("hidden_size") or 4096)
    inter = int(tcfg.get("intermediate_size") or hidden * 4)
    moe_inter = int(tcfg.get("moe_intermediate_size") or inter // 2)
    routed_hidden = int(tcfg.get("routed_expert_hidden_size") or hidden)
    n_routed = int(tcfg.get("n_routed_experts") or tcfg.get("num_local_experts") or tcfg.get("num_experts") or 0)
    top_k = int(tcfg.get("num_experts_per_tok") or tcfg.get("num_experts_per_token") or tcfg.get("moe_topk") or (8 if n_routed else 0))
    n_shared = int(tcfg.get("n_shared_experts") or tcfg.get("num_shared_experts") or (1 if n_routed else 0))
    dense_layers = int(tcfg.get("first_k_dense_replace") or (0 if n_routed else n_layers))
    moe_layers = max(0, n_layers - dense_layers)
    bytes_per_w = _infer_bytes_per_weight(cfg, tcfg)

    q_lora = tcfg.get("q_lora_rank")
    kv_lora = tcfg.get("kv_lora_rank")
    n_heads = int(tcfg.get("num_attention_heads") or 32)
    n_kv_heads = int(tcfg.get("num_key_value_heads") or n_heads)
    head_dim = int(tcfg.get("head_dim") or (hidden // max(1, n_heads)))
    if q_lora and kv_lora:
        qk_dim = int(tcfg.get("qk_head_dim") or 192)
        v_dim = int(tcfg.get("v_head_dim") or 128)
        attn_params = (
            hidden * (int(q_lora) + int(kv_lora))
            + int(q_lora) * n_heads * qk_dim
            + int(kv_lora) * n_heads * (qk_dim + v_dim)
            + n_heads * v_dim * hidden
        )
    else:
        attn_params = float(hidden * (n_heads + 2 * n_kv_heads) * head_dim + n_heads * head_dim * hidden)

    dense_ffn_params = 3.0 * hidden * inter
    single_expert_params = 3.0 * routed_hidden * moe_inter
    shared_ffn_params = n_shared * 3.0 * hidden * moe_inter
    per_tok_moe_params = top_k * single_expert_params + shared_ffn_params

    active_params_per_tok = (
        n_layers * attn_params
        + dense_layers * dense_ffn_params
        + moe_layers * per_tok_moe_params
    )

    eff_tokens_in_step = max(1.0, active_decode_bs * max(1.0, float(spec_accept_len)))
    if n_routed > 0 and top_k > 0:
        unique_experts = n_routed * (1.0 - ((1.0 - min(1.0, top_k / n_routed)) ** eff_tokens_in_step))
    else:
        unique_experts = 0.0
    step_streamed_params = (
        n_layers * attn_params
        + dense_layers * dense_ffn_params
        + moe_layers * (unique_experts * single_expert_params + shared_ffn_params)
    )
    step_weight_bytes = step_streamed_params * bytes_per_w

    compute_scale = 2.0 / bytes_per_w if bytes_per_w < 1.5 else 1.0  # FP8/FP4 TensorCore throughput multiplier
    eff_tc = 0.82
    eff_bw = 0.85
    agg_flops_per_s = tp_size * hw["bf16_tflops"] * compute_scale * 1e12 * eff_tc
    agg_bw_bytes_s = tp_size * hw["hbm_gb_s"] * 1e9 * eff_bw

    prefill_flops = 2.0 * active_params_per_tok * prefill_tokens_total
    prefill_compute_s = prefill_flops / max(1.0, agg_flops_per_s)
    ic_gb_s = hw.get("interconnect_gb_s") or hw.get("nvlink_gb_s") or 400.0
    prefill_comm_s = (
        (n_layers * 2.0 * prefill_tokens_total * hidden * 2.0) / (ic_gb_s * 1e9 * 0.80)
        if tp_size > 1
        else 0.0
    )
    prefill_sol_ms = (prefill_compute_s + 0.25 * prefill_comm_s) * 1000.0

    eff_accept = max(1.0, float(spec_accept_len))
    decode_steps = max(1.0, (decode_tokens_total / max(1, active_decode_bs)) / eff_accept)
    per_step_bw_s = step_weight_bytes / max(1.0, agg_bw_bytes_s)
    per_step_compute_s = (2.0 * active_params_per_tok * eff_tokens_in_step) / max(1.0, agg_flops_per_s)
    per_step_comm_floor_s = n_layers * 14e-6 if tp_size > 1 else 0.0
    decode_sol_ms = decode_steps * (max(per_step_bw_s, per_step_compute_s) + per_step_comm_floor_s) * 1000.0

    total_sol_ms = max(1.0, prefill_sol_ms + decode_sol_ms)
    sol_max_output_tok_s = decode_tokens_total / (total_sol_ms / 1000.0)
    dev_label = gpu_name or "Accelerator"
    eff_tflops = hw["bf16_tflops"] * compute_scale
    prec_label = "FP4" if bytes_per_w < 0.8 else ("FP8" if bytes_per_w <= 1.05 else "BF16")
    return {
        "gpu_model": dev_label,
        "tp_size": tp_size,
        "bytes_per_weight": bytes_per_w,
        "active_params_b": round(active_params_per_tok / 1e9, 2),
        "spec_accept_len": round(eff_accept, 2),
        "prefill_sol_ms": round(prefill_sol_ms, 2),
        "decode_sol_ms": round(decode_sol_ms, 2),
        "total_sol_ms": round(total_sol_ms, 2),
        "sol_max_output_tok_s": round(sol_max_output_tok_s, 2),
        "dominant_bound": (
            f"Prefill Matrix Compute ({eff_tflops:.0f} {prec_label} TFLOPS/{dev_label})"
            if prefill_sol_ms >= decode_sol_ms
            else f"Decode Memory Bandwidth ({hw['hbm_gb_s']:.0f} GB/s/{dev_label}) & Step Latency"
        ),
    }

