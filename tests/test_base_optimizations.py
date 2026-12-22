"""Unit tests for AST-verified lossless Day-0 base-engine optimizations (`test_base_optimizations.py`)."""

from __future__ import annotations

import ast
import json
import pathlib
import tempfile
import unittest
from unittest import mock

from redrsi_serve.base_optimizations import apply_base_engine_optimizations
from redrsi_serve.engine import ResidentSGLangEngine


class BaseEngineOptimizationsTests(unittest.TestCase):
    def _populate_mock_kunlun_sglang_tree(self, root: pathlib.Path) -> None:
        files = {
            "python/sglang/srt/managers/scheduler.py": (
                "class Scheduler:\n"
                "    def _should_defer_prefill(self) -> bool:\n"
                "        if self._prefill_decode_interval_remaining == 0:\n"
                "            return False\n"
                "        self._prefill_decode_interval_remaining -= 1\n"
                "        return True\n\n"
                "    def step(self, running_batch):\n"
                "        if self.dllm_config is not None:\n"
                "            new_batch = None\n"
                "        elif self._should_defer_prefill():\n"
                "            new_batch = None\n"
                "        return new_batch\n"
            ),
            "python/sglang/srt/layers/sampler.py": (
                "import torch\n"
                "class Sampler:\n"
                "    def forward(\n"
                "        self,\n"
                "        logits: torch.Tensor,\n"
                "        sampling_info,\n"
                "        return_logprob: bool = False,\n"
                "    ):\n"
                "        logits = logits.contiguous()\n"
                "        return torch.argmax(logits.float(), dim=-1)\n"
            ),
            "python/sglang_kunlun/platform/srt.py": (
                "from sglang.srt.platforms.interface import PlatformCapabilities\n"
                "class KunlunSRTPlatform:\n"
                "    capabilities = PlatformCapabilities(graph_capture=False)\n"
                "    def get_piecewise_backend_cls(self) -> type:\n"
                "        return object\n"
            ),
            "python/sglang_kunlun/platform/device.py": (
                "class KunlunDeviceMixin:\n"
                "    def get_device_total_memory(self, device_id: int = 0) -> int:\n"
                "        return 96 * 1024 ** 3\n"
            ),
            "python/sglang_kunlun/hooks/server_args.py": (
                "from sglang.srt.plugins.hook_registry import HookType, plugin_hook\n"
            ),
            "python/sglang_kunlun/hooks/mem_cache/kunlun_pools.py": (
                "import torch\n"
                "class KunlunMHATokenToKVPool:\n"
                "    def set_kv_buffer(self, k_bhd, v_bhd, k4, v4, loc_info):\n"
                "        from kunlun_ops import reshape_and_cache\n"
                "        loc, _ = unwrap_write_loc(loc_info)\n"
                "        reshape_and_cache(k_bhd, v_bhd, k4, v4, loc.to(torch.int32), None, None, 0)\n"
            ),
            "python/sglang_kunlun/kernels/sgl_kernel_kunlun/layernorm.py": (
                "import torch\n"
                "def rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:\n"
                "    return x\n"
            ),
            "python/sglang_kunlun/hooks/layers/quantization/unquant.py": (
                "import torch\n"
                "def apply_moe(out, sorted_tokens_idx, topk_weights, dequant_scale, hidden_states):\n"
                "    kunlun_ops.moe_post(\n"
                "        x=out,\n"
                "        moe_index=sorted_tokens_idx,\n"
                "        normed_scale=topk_weights,\n"
                "        dequant_scale=dequant_scale,\n"
                "        y=hidden_states,\n"
                "    )\n\n"
                "    return StandardCombineInput(hidden_states=hidden_states)\n"
            ),
            "python/sglang/srt/layers/hyperconnection.py": (
                "import torch\n"
                "import torch.nn.functional as F\n"
                "_is_npu = False\n"
                "class HyperConnection:\n"
                "    def __init__(self):\n"
                "        def _mix_compute(\n"
                "            hyper_input_normed: torch.Tensor,\n"
                "            input_mix_weight_down: torch.Tensor,\n"
                "            input_mix_weight_up: torch.Tensor,\n"
                "            hc: int,\n"
                "            hs: int,\n"
                "        ) -> torch.Tensor:\n"
                "            input_mix_weight = F.silu(\n"
                "                F.linear(hyper_input_normed, input_mix_weight_down) / hc\n"
                "            )\n"
                "            input_mix_weight = F.linear(input_mix_weight, input_mix_weight_up)\n"
                "            input_mix_weight = torch.sigmoid(input_mix_weight)\n"
                "            input_mix_weight = input_mix_weight.unflatten(-1, (hc, hs))\n"
                "            output = (\n"
                "                input_mix_weight * hyper_input_normed.unflatten(-1, (hc, hs))\n"
                "            ).mean(dim=-2)\n"
                "            return output\n\n"
                "        def _combine_compute(\n"
                "            block_output: torch.Tensor,\n"
                "            residual: torch.Tensor,\n"
                "            normed_residual: torch.Tensor,\n"
                "            block_inject_weight: torch.Tensor,\n"
                "            hc: int,\n"
                "            hs: int,\n"
                "        ) -> torch.Tensor:\n"
                "            R = residual.unflatten(-1, (hc, hs))\n"
                "            block_inject_weight_out = 2 * torch.sigmoid(\n"
                "                F.linear(normed_residual, block_inject_weight) / hc\n"
                "            )\n"
                "            injection = block_output.unsqueeze(-2) * block_inject_weight_out.unsqueeze(\n"
                "                -1\n"
                "            )\n"
                "            return (R + injection).flatten(-2)\n"
                "        self._mix_compute = torch.compile(_mix_compute, disable=_is_npu)\n"
                "        self._combine_compute = torch.compile(_combine_compute, disable=_is_npu)\n"
                "        if True:\n"
                "            self._jit_combine_ok = (\n"
                "                True\n"
                "            )\n"
            ),
            "python/sglang/srt/layers/attention/linear/gdn_backend.py": (
                "from typing import Optional\n"
                "import torch\n"
                "if is_cuda():\n"
                "    from sglang.srt.layers.attention.mamba.causal_conv1d import (\n"
                "        causal_conv1d_fn as causal_conv1d_fn_cuda,\n"
                "    )\n\n"
                "    causal_conv1d_fn = causal_conv1d_fn_cuda\n"
            ),
            "python/sglang/srt/layers/attention/linear/kernels/gdn_triton.py": (
                "import torch\n"
                "class GDNTritonDecodeKernel:\n"
                "    def packed_decode(self, A_log, a, dt_bias, mixed_qkv, b, ssm_states, cache_indices, num_v_heads, head_v_dim, scale, **kwargs):\n"
                "        B = mixed_qkv.shape[0]\n"
                "        return mixed_qkv\n"
                "    def extend(self, q, k, v, g, beta, ssm_states, cache_indices, query_start_loc, use_qk_l2norm_in_kernel=True, inplace_update=True, out=None, output_indices=None, **kwargs):\n"
                "        recurrent_state = ssm_states\n"
                "        return recurrent_state\n"
            ),
            "python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py": (
                "import torch\n"
                "_is_npu = False\n"
                "class QwenSparseAttnBackend:\n"
                "    def _forward_paged_attention(self, q, k_buffer, v_buffer, topk_indices, metadata, forward_batch, layer, kv_scales=None):\n"
                "        topk_indices = self._expand_block_indices(topk_indices, metadata)\n"
                "        if _is_npu or not q.is_cuda:\n"
                "            return q\n"
                "        return q\n"
            ),
            "python/sglang/srt/layers/attention/qsa/mqa.py": (
                "import math\n"
                "import torch\n"
                "def torch_qsa_mqa_prefill(q, k, row_starts, row_ends, score_scale=None):\n"
                "    scores = torch.einsum(\"mhd,nd->mnh\", q.float(), k[:, 0].float())\n"
                "    logits = torch.relu(scores).sum(dim=-1) / (score_scale or math.sqrt(q.shape[-1]))\n"
                "    columns = torch.arange(k.shape[0], device=q.device).unsqueeze(0)\n"
                "    valid = (columns >= row_starts.to(q.device).reshape(-1, 1)) & (\n"
                "        columns < row_ends.to(q.device).reshape(-1, 1)\n"
                "    )\n"
                "    return logits.masked_fill(~valid, -float(\"inf\"))\n"
            ),
            "python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py": (
                "import torch\n"
                "def apply_overrides(server_args, overrides):\n"
                "    if True:\n"
                '        overrides["ple_offload_embedding"] = (\n'
                "            get_platform().is_cuda\n"
                "            and model_config_of(server_args).dtype == torch.bfloat16\n"
                "        )\n"
            ),
        }
        for rel, content in files.items():
            fp = root / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content, encoding="utf-8")

    def test_kunlun_and_sglang_base_optimizations_ast_valid_and_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            self._populate_mock_kunlun_sglang_tree(root)

            res1 = apply_base_engine_optimizations(root, engine_kind="sglang", vendor="kunlun")
            self.assertEqual(res1["count"], 14)
            for rel in res1["patched_files"]:
                src = (root / rel).read_text(encoding="utf-8")
                ast.parse(src)

            self.assertIn(
                "graph_capture=True",
                (root / "python/sglang_kunlun/platform/srt.py").read_text(encoding="utf-8"),
            )
            self.assertIn(
                "kunlun_ops.causal_conv1d_update",
                (root / "python/sglang/srt/layers/attention/linear/gdn_backend.py").read_text(encoding="utf-8"),
            )
            self.assertIn(
                "_kunlun_gdn_const_cache",
                (root / "python/sglang/srt/layers/attention/linear/kernels/gdn_triton.py").read_text(encoding="utf-8"),
            )
            self.assertIn(
                "torch.bmm",
                (root / "python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py").read_text(encoding="utf-8"),
            )

            # Second application must be a strict 0-edit no-op
            res2 = apply_base_engine_optimizations(root, engine_kind="sglang", vendor="kunlun")
            self.assertEqual(res2["count"], 0)

    def test_vllm_and_vllm_ascend_base_optimizations_ast_valid_and_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            files = {
                "vllm/v1/core/sched/output.py": (
                    "class NewRequestData:\n"
                    "    @classmethod\n"
                    '    def from_request(cls, request, block_ids) -> "NewRequestData":\n'
                    "        return cls(\n"
                    "            req_id=request.request_id,\n"
                    "            prompt_token_ids=request.prompt_token_ids,\n"
                    "            mm_kwargs=request.mm_features,\n"
                    "            mm_hashes=[],\n"
                    "            mm_positions=[],\n"
                    "            sampling_params=request.sampling_params,\n"
                    "            block_ids=block_ids,\n"
                    "            num_computed_tokens=request.num_computed_tokens,\n"
                    "            lora_request=request.lora_request,\n"
                    "        )\n"
                ),
                "vllm/v1/sample/ops/topk_topp_sampler.py": (
                    "import torch\n"
                    "def apply_top_k_top_p(logits: torch.Tensor, k, p) -> torch.Tensor:\n"
                    "    return logits\n"
                ),
                "vllm_ascend/ops/fused_moe/token_dispatcher.py": (
                    "import torch\n"
                    "class AscendMoETokenDispatcher:\n"
                    "    def dispatch(self, x):\n"
                    "        return x\n"
                ),
            }
            for rel, content in files.items():
                fp = root / rel
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_text(content, encoding="utf-8")

            res1 = apply_base_engine_optimizations(root, engine_kind="vllm", vendor="ascend")
            self.assertEqual(res1["count"], 3)
            for rel in res1["patched_files"]:
                ast.parse((root / rel).read_text(encoding="utf-8"))

            res2 = apply_base_engine_optimizations(root, engine_kind="vllm", vendor="ascend")
            self.assertEqual(res2["count"], 0)

    def test_kunlun_p800_smart_tp_dp_and_hybrid_radix_guard(self) -> None:
        p800_prof = {
            "vendor": "kunlun",
            "count": 8,
            "mem_gb": 96.0,
            "name": "Kunlunxin P800 OAM",
            "arch": "kl3_xpu",
            "visible_env": "XPU_VISIBLE_DEVICES",
        }
        schema = {
            k: {}
            for k in (
                "model_path",
                "trust_remote_code",
                "tp_size",
                "dp_size",
                "mem_fraction_static",
                "attention_backend",
                "sampling_backend",
                "disable_overlap_schedule",
                "disable_prefill_cuda_graph",
                "num_continuous_decode_steps",
                "cuda_graph_max_bs_decode",
                "cuda_graph_bs",
                "mamba_ssm_dtype",
                "mamba_radix_cache_strategy",
                "disable_radix_cache",
            )
        }
        with tempfile.TemporaryDirectory() as td:
            run_dir = pathlib.Path(td) / "run_q4"
            model_dir = pathlib.Path(td) / "Qwen4-35B-A3B"
            model_dir.mkdir(parents=True)
            (model_dir / "config.json").write_text(
                json.dumps({"num_attention_heads": 16, "linear_attn_config": {"conv_kernel": 4}}),
                encoding="utf-8",
            )
            fake_st = model_dir / "model-00001.safetensors"
            fake_st.write_bytes(b"0" * 16)

            # Mock 110 GiB total weights (35B MoE + 41GB PLE) on 8x 96GB P800 -> TP=2, DP=4!
            orig_stat = pathlib.Path.stat

            def fake_stat(self_p: pathlib.Path, *a, **kw):
                st = orig_stat(self_p, *a, **kw)
                if self_p.name.endswith(".safetensors"):
                    return mock.Mock(st_size=int(110 * (1024 ** 3)), st_mode=st.st_mode)
                return st

            with mock.patch.object(pathlib.Path, "stat", fake_stat):
                eng = ResidentSGLangEngine(
                    run_dir=run_dir,
                    model_path=model_dir,
                    source_engine_dir=pathlib.Path("auto"),
                    python_bin="",
                )
                eng.accelerator_profile = dict(p800_prof)
                eng.gpu_count = 8
                eng.engine_kind = "sglang"
                cfg = eng._build_default_launch_cfg(schema)

            self.assertEqual(cfg["tp_size"], 2)
            self.assertEqual(cfg["dp_size"], 4)
            self.assertEqual(cfg["attention_backend"], "kunlun")
            self.assertEqual(cfg["num_continuous_decode_steps"], 8)
            self.assertEqual(cfg["mem_fraction_static"], 0.82)
            self.assertEqual(cfg["cuda_graph_bs"], [1, 4, 8, 16, 32, 64])
            self.assertTrue(cfg.get("disable_radix_cache"))
            self.assertNotIn("mamba_radix_cache_strategy", cfg)


if __name__ == "__main__":
    unittest.main()
