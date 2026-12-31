"""Structured Data Contracts for Agent Patch Requests, Claims, and Attempt Records."""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------

@dataclass
class FileEdit:
    file_path: str
    symbol_name: str = ""
    search_code: str = ""
    replace_code: str = ""


@dataclass
class CudaExtensionSpec:
    """Accelerator C++ / CUDA / HIP / Ascend PyBind extension spec (`cuda_extension` kept for JSON compat)."""
    ext_name: str
    cuda_source: str
    cpp_source: str = ""
    extra_cuda_cflags: List[str] = field(default_factory=list)


@dataclass
class PatchRequest:
    req_id: str
    agent_id: str
    role: str
    target_scope: str
    hypothesis: str
    file_path: str = ""  # optional single-edit alias
    symbol_name: str = ""
    search_code: str = ""
    replace_code: str = ""
    edits: List[FileEdit] = field(default_factory=list)  # arbitrary-count atomic multi-location/multi-file edits
    cuda_extension: Optional[CudaExtensionSpec] = None  # optional CPU-precompiled C++/CUDA/HIP/NPU extension
    launch_updates: Dict[str, Any] = field(default_factory=dict)
    env_updates: Dict[str, Any] = field(default_factory=dict)
    prefill_launch_updates: Dict[str, Any] = field(default_factory=dict)
    decode_launch_updates: Dict[str, Any] = field(default_factory=dict)
    unit_test_code: str = ""
    recapture_decode_graph: Optional[bool] = None
    declared_eval_tier: str = ""  # Agent-declared at submission: "hot_fast" | "hot_graph" | "cold_restart"
    resolved_eval_tier: str = ""  # Engine-verified deterministic tier locked on CPU before ReadyQ
    # Program-assigned candidate lineage (design §4.4.9).  Empty on legacy /
    # direct-goal trivially constructed requests; never supplied by the Agent.
    proposal_id: str = ""
    root_proposal_id: str = ""
    parent_proposal_id: str = ""
    origin: str = "new"
    repair_count: int = 0
    created_ts: float = field(default_factory=time.time)

    def all_edits(self) -> List[FileEdit]:
        if self.edits:
            return list(self.edits)
        if self.file_path:
            return [
                FileEdit(
                    file_path=self.file_path,
                    symbol_name=self.symbol_name,
                    search_code=self.search_code,
                    replace_code=self.replace_code,
                )
            ]
        return []

    def normalized_fingerprint(self) -> str:
        ed_list = [
            {
                "f": e.file_path.strip().lstrip("/"),
                "s": e.symbol_name,
                "r": re.sub(r"\s+", " ", (e.replace_code or "").strip()),
            }
            for e in self.all_edits()
        ]
        ext_fp = (
            re.sub(r"\s+", " ", (self.cuda_extension.cuda_source + " " + self.cuda_extension.cpp_source).strip())
            if self.cuda_extension
            else ""
        )
        payload = {
            "edits": ed_list,
            "ext": ext_fp,
            "launch": self.launch_updates,
            "env": self.env_updates,
            "p_launch": self.prefill_launch_updates,
            "d_launch": self.decode_launch_updates,
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]


@dataclass
class ActiveClaim:
    agent_id: str
    role: str
    target_scope: str
    hypothesis: str
    claimed_at: float
    expires_at: float


@dataclass
class AttemptRecord:
    seq_id: int
    req_id: str
    agent_id: str
    role: str
    target_scope: str
    fingerprint: str
    hypothesis: str
    accepted: bool
    apply_mode: str
    before_ms: float
    after_ms: Optional[float]
    before_tok_s: float
    after_tok_s: Optional[float]
    speedup_pct: float
    byte_exact_passed: bool
    unit_test_passed: bool
    gpu_eval_sec: float
    reject_reason: str = ""
    git_commit: str = ""
    eval_telemetry: Dict[str, Any] = field(default_factory=dict)
    finished_ts: float = field(default_factory=time.time)
    # 红藤 3.0 TrialRecord status/decision (design §4.4.5–§4.4.6).  Empty on legacy records.
    status: str = ""
    decision: str = ""
    trial_id: str = ""
