"""Tests for Bilingual Terminal TUI & Web UI, 0-GPU Demo, Outer-Loop Meta-Evolution,
and Open-Source Release Completeness (`test_opensource_and_bilingual.py`).
"""

from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest

from redrsi_serve.demo import create_demo_run
from redrsi_serve.gui import render_terminal_frame
from redrsi_serve.outer_evolution import pareto_dominates_or_improves, run_outer_audit
from redrsi_serve.web_dashboard import ObservatoryStateCollector, build_index_html


REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


class TestOpenSourceReleaseAndBilingualUI(unittest.TestCase):
    def test_bilingual_terminal_tui_en_default_and_zh_switch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            demo_dir = create_demo_run(pathlib.Path(td))
            import json

            board = json.loads((demo_dir / "shared_board.json").read_text(encoding="utf-8"))
            strip_ansi = lambda s: re.sub(r"\x1b\[[0-9;]*m", "", s)
            en_frame = strip_ansi(render_terminal_frame(board))
            self.assertIn("Multi-Agent Serving Optimization Terminal [EN]", en_frame)
            self.assertIn("Task Scheduler:", en_frame)
            self.assertIn("4.73x", en_frame)

            zh_frame = strip_ansi(render_terminal_frame(board, lang="zh"))
            self.assertIn("多智能体推理服务自进化终端看板 [中文]", zh_frame)
            self.assertIn("验证任务调度:", zh_frame)
            self.assertIn("已采纳无损优化提交", zh_frame)

    def test_bilingual_web_observatory_en_default_and_zh_toggle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            runs_root = pathlib.Path(td)
            create_demo_run(runs_root)
            collector = ObservatoryStateCollector(local_runs_root=runs_root, clusters_json=runs_root / "none.json")
            snap = collector.snapshot()
            self.assertEqual(snap["summary"]["total_clusters"], 1)
            self.assertAlmostEqual(snap["summary"]["peak_live_mult"], 4.73, places=2)
            self.assertAlmostEqual(snap["summary"]["peak_report_mult"], 19.2, places=1)

            html_en = build_index_html(default_lang="en")
            self.assertIn("let lang = urlLang || localStorage.getItem('redrsi_lang') || 'en';", html_en)
            self.assertIn("toggleLang()", html_en)
            self.assertIn("RedRSI-Serve 实时多智能体观测台", html_en)
            self.assertIn("RedRSI-Serve Live Observatory", html_en)

            html_zh = build_index_html(default_lang="zh")
            self.assertIn("let lang = urlLang || localStorage.getItem('redrsi_lang') || 'zh';", html_zh)

    def test_outer_loop_monotonic_pareto_rollback_and_kb_distillation(self) -> None:
        ok1, _ = pareto_dominates_or_improves(
            {"speedup": 2.49, "tokens_m": 94.4, "wall_min": 130.0},
            {"speedup": 1.90, "tokens_m": 140.2, "wall_min": 136.0},
        )
        self.assertTrue(ok1)

        ok2, _ = pareto_dominates_or_improves(
            {"speedup": 1.66, "tokens_m": 37.1, "wall_min": 101.0},
            {"speedup": 1.66, "tokens_m": 144.0, "wall_min": 131.0},
        )
        self.assertTrue(ok2)

        ok3, msg3 = pareto_dominates_or_improves(
            {"speedup": 1.14, "tokens_m": 162.2, "wall_min": 165.0},
            {"speedup": 1.51, "tokens_m": 28.6, "wall_min": 73.0},
        )
        self.assertFalse(ok3)
        self.assertIn("Rollback", msg3)

        with tempfile.TemporaryDirectory() as td:
            demo_dir = create_demo_run(pathlib.Path(td))
            res = run_outer_audit(demo_dir, invoke_llm=False)
            md_text = pathlib.Path(res["distilled_markdown_path"]).read_text(encoding="utf-8")
            self.assertIn("Hardware-Scoped Experience Rules", md_text)
            self.assertIn("Prerequisite", md_text)

    def test_paper_figures_and_opensource_engines_complete(self) -> None:
        expected_figs = [
            "fig_teaser_overview.png",
            "fig_system_architecture.png",
            "fig_hotswap_runtime.png",
            "fig_convergence_6scenarios.png",
            "fig_hotswap_breakdown.png",
            "fig_950dt_long_horizon.png",
            "fig_workflow_meta_evolution.png",
        ]
        readme_en = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        readme_zh = (REPO_ROOT / "README_zh.md").read_text(encoding="utf-8")
        for fig in expected_figs:
            fp = REPO_ROOT / "assets" / "figures" / fig
            self.assertTrue(fp.is_file() and fp.stat().st_size > 10_000, f"Missing paper figure {fig}")
            self.assertIn(fig, readme_en)
            self.assertIn(fig, readme_zh)

        for hs in ("sglang-hotswap", "vllm-hotswap", "vllm-ascend-hotswap", "ppu-sglang-hotswap", "kunlun-sglang-hotswap"):
            hd = REPO_ROOT / "engines" / "hotswap-runtime" / hs
            self.assertTrue((hd / "install_hotswap_engine.sh").is_file())
            self.assertTrue((hd / "launch_hotswap_server.sh").is_file())
            self.assertTrue((hd / "README.md").is_file())
            self.assertTrue((hd / "README_zh.md").is_file())
            self.assertEqual(len(list(hd.glob("*.patch"))), 1)

        expected_releases = [
            "sglang-8xH800-Qwen-27B",
            "sglang-8xH800-Qwen-Next",
            "sglang-8xGPU-HM-DS-V4.1",
            "sglang-8xH20-DS-V4.1",
            "sglang-4xH20-Hy4-Flash",
            "vllm-8xH800-Qwen-27B",
            "vllm-ascend-16xAscend910C-DS-V4.1",
            "vllm-ascend-16xAscend950DT-Qwen-VL",
        ]
        for rel in expected_releases:
            rd = REPO_ROOT / "engines" / "releases" / rel
            for req_fn in ("engine.patch", "install_engine.sh", "start_server.sh", "README.md", "README_zh.md"):
                self.assertTrue((rd / req_fn).is_file(), f"Missing {req_fn} in {rel}")
        actual_releases = sorted(
            d.name for d in (REPO_ROOT / "engines" / "releases").iterdir() if d.is_dir()
        )
        self.assertEqual(actual_releases, sorted(expected_releases))

        tr_pdf = REPO_ROOT / "docs" / "RedRSI-Serve_Technical_Report.pdf"
        tr_en = REPO_ROOT / "docs" / "technical_report" / "README.md"
        tr_zh = REPO_ROOT / "docs" / "technical_report" / "README_zh.md"
        self.assertTrue(tr_pdf.is_file() and tr_pdf.stat().st_size > 500_000)
        self.assertTrue(tr_pdf.read_bytes().startswith(b"%PDF-"))
        self.assertTrue(tr_en.is_file() and tr_zh.is_file())
        self.assertIn("docs/RedRSI-Serve_Technical_Report.pdf", readme_en)
        self.assertIn("docs/RedRSI-Serve_Technical_Report.pdf", readme_zh)
        self.assertIn("docs/technical_report/README.md", readme_en)
        self.assertIn("docs/technical_report/README_zh.md", readme_zh)

    def test_repository_no_private_ips_or_hardcoded_keys(self) -> None:
        forbidden_patterns = [
            re.compile(r"\b10\.\d{1,3}\.\d{1,3}\.\d{1,3}\b"),
            re.compile(r"\b192\.168\.\d{1,3}\.\d{1,3}\b"),
            re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),
        ]
        skip_dirs = {".git", "__pycache__", ".pytest_cache", "runs", ".redrsi_jit_cache"}
        this_file = pathlib.Path(__file__).resolve()

        violations = []
        for p in sorted(REPO_ROOT.rglob("*")):
            if any(part in skip_dirs for part in p.parts) or not p.is_file():
                continue
            if p.resolve() == this_file:
                continue
            try:
                content = p.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            for pat in forbidden_patterns:
                m = pat.search(content)
                if m:
                    violations.append(f"{p.relative_to(REPO_ROOT)} matched {pat.pattern!r} -> {m.group(0)!r}")
        self.assertEqual(violations, [], "Private IP or hardcoded secret detected:\n" + "\n".join(violations))

    def test_cli_subcommands_help_and_python_resolution(self) -> None:
        from redrsi_serve.engine import ResidentSGLangEngine, _resolve_serving_python

        resolved = _resolve_serving_python("")
        self.assertTrue(pathlib.Path(resolved).is_file())
        for subcmd in ("start", "tui", "web", "prepare-engine", "demo", "evolve", "add-agent", "stop"):
            proc = subprocess.run(
                [sys.executable, "-m", "redrsi_serve.run", subcmd, "--help"],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"{subcmd} --help failed:\n{proc.stderr}")
            self.assertNotIn("option_strings", proc.stdout, f"{subcmd} --help leaked raw argparse dict")

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = pathlib.Path(tmp) / "run1"
            model_dir = pathlib.Path(tmp) / "Qwen-27B"
            model_dir.mkdir(parents=True)
            (model_dir / "config.json").write_text(
                json.dumps({"num_hidden_layers": 32, "hidden_size": 4096, "quantization_config": {"quant_method": "fp8"}}),
                encoding="utf-8",
            )
            eng = ResidentSGLangEngine(run_dir=run_dir, model_path=model_dir, source_engine_dir=pathlib.Path("auto"), python_bin="")
            # Before prepare_workspace() creates run_dir/engine, current_git_head() must return "" safely
            self.assertEqual(eng.current_git_head(), "")

    def test_roofline_hopper_alias_and_hypothesis_sanitization(self) -> None:
        from redrsi_serve.board import _clean_hypothesis_text, compute_roofline_bounds
        from redrsi_serve.gui import render_terminal_frame

        with tempfile.TemporaryDirectory() as tmp:
            mdir = pathlib.Path(tmp) / "Qwen-27B"
            mdir.mkdir()
            (mdir / "config.json").write_text(
                json.dumps(
                    {
                        "num_hidden_layers": 64,
                        "hidden_size": 5120,
                        "intermediate_size": 17408,
                        "num_attention_heads": 40,
                        "num_key_value_heads": 8,
                        "quantization_config": {"quant_method": "fp8"},
                    }
                ),
                encoding="utf-8",
            )
            rf_aliased = compute_roofline_bounds(
                model_dir=mdir,
                gpu_name="NVIDIA L20-80G-Alias",
                tp_size=8,
                prefill_tokens_total=48 * 3840,
                decode_tokens_total=48 * 192,
                active_decode_bs=48,
                accelerator_profile={"vendor": "nvidia", "arch": "sm_90a", "mem_gb": 79.6},
            )
            rf_h800 = compute_roofline_bounds(
                model_dir=mdir,
                gpu_name="NVIDIA H800",
                tp_size=8,
                prefill_tokens_total=48 * 3840,
                decode_tokens_total=48 * 192,
                active_decode_bs=48,
            )
            self.assertAlmostEqual(rf_aliased["sol_max_output_tok_s"], rf_h800["sol_max_output_tok_s"], places=1)
            self.assertIn("FP8 TFLOPS", rf_aliased["dominant_bound"])

        cleaned = _clean_hypothesis_text("Enable `chunked_prefill_size=16384` and `" + ("x" * 1300), max_chars=1200)
        self.assertEqual(cleaned.count("`") % 2, 0)

        frame = render_terminal_frame(
            {
                "status": "stopped_error",
                "stop_reason": "RuntimeError: Simulated startup failure for TUI diagnostic check",
                "started_ts": 1000.0,
                "wall_sec": 12.5,
                "model_name": "Qwen-27B",
                "topology_summary": "8x NVIDIA H800",
                "agents": [],
            },
            lang="en",
        )
        self.assertIn("Stop Reason:", frame)
        self.assertIn("Simulated startup failure", frame)


if __name__ == "__main__":
    unittest.main()
