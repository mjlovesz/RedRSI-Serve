# Third-Party Licenses & Distribution Compliance Guide (`THIRD_PARTY_NOTICES.md`)

This document summarizes third-party attributions and distribution obligations for:
1. **Source / Python Package Distribution of this Repository (`redrsi-serve`)**, and
2. **Downstream Commercial Container Image / Private On-Premise Delivery** (when users or enterprise teams package `redrsi-serve` together with external inference engines, GPU/NPU toolkits, or model weights).

---

## 1. What Is Distributed Inside This Repository (`redrsi-serve`)

| Component in Repo | Bundled Form | License | Distribution Obligations & Status |
| :--- | :--- | :--- | :--- |
| `redrsi_serve/*` (Control Plane, Multi-Agent Workflows, SJF Scheduler, TUI & Web UI) | Original Python source (`0` mandatory 3rd-party `pip` packages) | **Apache-2.0** | Self-authored; governed by root [`LICENSE`](./LICENSE) & [`NOTICE`](./NOTICE). |
| `engines/**/*.patch` (Patches for `SGLang`, `vLLM`, `vLLM-Ascend`) | Unified text diffs (`*.patch`) | **Apache-2.0** | Derivative diffs of Apache-2.0 upstream files. Complies with Apache-2.0 §4: (a) [`LICENSE`](./LICENSE) included; (b) modifications marked; (c) upstream Copyright/SPDX headers retained; (d) upstream attributions listed in [`NOTICE`](./NOTICE). |
| `prefix_stable_chat_template.jinja` | Jinja2 text template | **Apache-2.0** | Adapted from Qwen chat template; attributed in [`NOTICE`](./NOTICE). |
| `references/public_accuracy/gsm8k_test.jsonl` | GSM8K test split (1,319 questions), from `openai/grade-school-math` at `3101c7d5072418e28b9008a6636bde82a006892c` | **MIT** | License copied to `references/public_accuracy/GSM8K_LICENSE.txt`; see its `README.md` for source/checksum. |

> **What is NOT bundled or distributed in this repository**: No `SGLang`/`vLLM`/`PyTorch` binaries, no `ZeroMQ`/`libzmq` binaries, no NVIDIA `CUDA`/`NCCL` or Huawei `CANN` toolkits, no Linux container base layers, and no pretrained LLM/VLM weights.

---

## 2. Downstream Container Image / Private Deployment Checklist

If you package `RedRSI-Serve` into an **all-in-one Docker container image, offline wheel bundle, or customer on-premise private deployment** (rather than purely operating an internal/cloud API service or publishing this source repo), your shipment constitutes **distribution** of the bundled runtime stack and activates the following third-party obligations:

1. **Permissive Open-Source Serving Stack (`SGLang`, `vLLM`, `vLLM-Ascend`, `FlashInfer`, `Mooncake`, `Transformers` — `Apache-2.0`; `Triton`, `TileLang`, `FastAPI`, `PyYAML` — `MIT`; `PyTorch`, `CUTLASS` — `BSD-3-Clause`)**:
   - Include copies of `Apache-2.0`, `MIT`, and `BSD-3-Clause` licenses plus all upstream `NOTICE` and `COPYRIGHT` files inside the container image (e.g., `/THIRD_PARTY_LICENSES/`) and SDK documentation, and mark any patched engine files as modified.
2. **Weak-Copyleft / File-Level Copyleft Libraries in Engine Environments (`libzmq` / `PyZMQ`, Linux Base OS Libraries)**:
   - `SGLang` and `vLLM` use `PyZMQ` / `libzmq` (`BSD-3-Clause` / `MPL-2.0`, or `LGPL-3.0` on legacy builds). Keep `libzmq` dynamically linked (`.so`), never modify `libzmq` without open-sourcing those `libzmq` file edits under `MPL-2.0`, and retain dynamic relinking + license notices.
   - If shipping a Linux container base image (`Ubuntu` / `Debian` / `openEuler`), generate a container SBOM and archive corresponding upstream source packages (`apt-get source` / `dnf download --source`) to satisfy `GPL` / `LGPL` source-offer obligations for OS utilities (`glibc`, `libstdc++`, `bash`, `coreutils`).
3. **Hardware Vendor SDKs (`NVIDIA CUDA / NCCL` & `Huawei Ascend CANN`)**:
   - **NVIDIA CUDA EULA**: Only redistribute runtime `.so` libraries explicitly listed in *Attachment A* of the NVIDIA CUDA Toolkit EULA (or build atop official `nvcr.io/nvidia/cuda` base images in accordance with the NVIDIA Container License).
   - **Huawei Ascend CANN**: While `vllm-ascend` and `torch_npu` are open-source (`Apache-2.0` / `BSD-3-Clause`), the underlying Huawei `CANN` toolkit/driver/kernels are proprietary vendor software governed by Huawei's EULA. Do **not** bundle or redistribute proprietary `CANN` installers/containers to external customers without Huawei's redistribution authorization; have the customer mount or pre-install licensed `CANN` on host nodes.
4. **Pretrained Model Checkpoints**:
   - Verify each model's standalone weight license before bundling checkpoints into customer deliveries (e.g., pass through Acceptable Use clauses under the *DeepSeek Model License*, or check commercial MAU thresholds if using non-Apache model checkpoints).
