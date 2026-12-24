import json
import pathlib
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

from redrsi_serve.bootstrap import (
    BOOT_LOAD_CRITICAL_KEYS,
    _reset_overrides_preserving_load_critical,
    initialize_with_recovery,
)


class BootstrapResumeTests(unittest.TestCase):
    def test_safe_boot_reset_preserves_model_load_critical_overrides(self):
        """Safe-boot ladder must strip performance knobs but keep quantization etc.

        Regression: clearing all overrides made SGLang auto-select compressed-tensors
        for an int-quantized checkpoint -> PPU sgl_kernel int8_scaled_mm crash.
        """
        engine = types.SimpleNamespace(initial_launch_overrides={
            "quantization": "w8a8_int8",
            "moe_runner_backend": "deep_gemm",
            "served_model_name": "DeepSeek-V4.1",
            "mem_fraction_static": 0.85,
            "max_running_requests": 256,
            "cuda_graph_max_bs_decode": 80,
            "chunked_prefill_size": 8192,
        })
        _reset_overrides_preserving_load_critical(engine)
        self.assertEqual(engine.initial_launch_overrides["quantization"], "w8a8_int8")
        self.assertEqual(engine.initial_launch_overrides["moe_runner_backend"], "deep_gemm")
        self.assertEqual(engine.initial_launch_overrides["served_model_name"], "DeepSeek-V4.1")
        for perf_key in ("mem_fraction_static", "max_running_requests", "cuda_graph_max_bs_decode", "chunked_prefill_size"):
            self.assertNotIn(perf_key, engine.initial_launch_overrides)
        self.assertIn("quantization", BOOT_LOAD_CRITICAL_KEYS)

    def test_matched_evidence_continues_investigation_without_repeating_failed_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=pathlib.Path(tmp);prior=root/'old/bootstrap/00';prior.mkdir(parents=True)
            run=root/'new';run.mkdir();model=root/'model';model.mkdir()
            (model/'config.json').write_text('{}')
            (prior/'evidence.json').write_text(json.dumps({'error':'known initialization failure',
                'current_launch':{'chunked_prefill_size':4096},'model_config':{},'diagnostics':{}}))
            engine=types.SimpleNamespace(run_dir=run,engine_dir=run/'engine',model_path=model,
                launch_cfg={'chunked_prefill_size':4096},initial_launch_overrides={},
                prepare_workspace=Mock(),current_git_head=lambda:'abc',stop_server=Mock(),
                extract_cli_schema=lambda:{'chunked_prefill_size':{'is_bool':False}},
                setup_workspace_and_start=Mock(return_value={'commit':'abcdef'}))
            board=types.SimpleNamespace(should_stop=lambda:(False,''),update_agent_status=Mock())
            llm=types.SimpleNamespace(chat_json=Mock(return_value={'action':'repair','hypothesis':'native safe flag',
                'launch_updates':{'chunked_prefill_size':8192},'edits':[]}))
            with patch('redrsi_serve.bootstrap.subprocess.check_output',return_value='abcdef\n'), \
                 patch('redrsi_serve.bootstrap.subprocess.run',return_value=types.SimpleNamespace(returncode=0)):
                result=initialize_with_recovery(engine,llm,board,resume_evidence=str(prior))
            self.assertEqual(result['commit'],'abc')
            engine.setup_workspace_and_start.assert_called_once()
            self.assertEqual(engine.initial_launch_overrides['chunked_prefill_size'],8192)
            self.assertFalse(json.loads((run/'bootstrap/00/evidence.json').read_text())['is_new_startup_measurement'])

    def test_changed_source_cannot_skip_startup_using_stale_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            prior=pathlib.Path(tmp)/'old/bootstrap/00';prior.mkdir(parents=True)
            (prior/'evidence.json').write_text(json.dumps({'current_launch':{}}))
            run=pathlib.Path(tmp)/'new';run.mkdir()
            engine=types.SimpleNamespace(run_dir=run,engine_dir=run/'engine',prepare_workspace=Mock(),current_git_head=lambda:'new',launch_cfg={})
            with patch('redrsi_serve.bootstrap.subprocess.check_output',side_effect=['old\n','new\n']), \
                 patch('redrsi_serve.bootstrap.subprocess.run',return_value=types.SimpleNamespace(returncode=0)):
                with self.assertRaisesRegex(ValueError,'source/launch changed'):
                    initialize_with_recovery(engine,Mock(),Mock(),resume_evidence=str(prior))

    def test_guaranteed_minimal_safe_boot_ladder_recovers_when_investigator_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            run = root / 'run'; run.mkdir()
            model = root / 'model'; model.mkdir()
            (model / 'config.json').write_text(json.dumps({'num_attention_heads': 32, 'engram_vocab_size': 1024}))
            calls = []
            def start():
                calls.append(dict(engine.initial_launch_overrides))
                if len(calls) == 1:
                    raise RuntimeError('aclrtHostRegisterV2 failed: rc=107000')
                return {'commit': 'clean_head'}
            engine = types.SimpleNamespace(
                run_dir=run, engine_dir=run / 'engine', model_path=model, gpu_count=4,
                accelerator_profile={'mem_gb': 96.0},
                launch_cfg={'tensor_parallel_size': 2, 'data_parallel_size': 2, 'engram_config': '{"cpu_offload":true}'},
                initial_launch_overrides={'data_parallel_size': 2},
                prepare_workspace=Mock(), current_git_head=lambda: 'clean_head', stop_server=Mock(),
                extract_cli_schema=lambda: {
                    'tensor_parallel_size': {'is_bool': False},
                    'data_parallel_size': {'is_bool': False},
                    'gpu_memory_utilization': {'is_bool': False},
                    'max_num_seqs': {'is_bool': False},
                    'engram_config': {'is_bool': False},
                },
                setup_workspace_and_start=start,
            )
            board = types.SimpleNamespace(should_stop=lambda: (False, ''), update_agent_status=Mock())
            llm = types.SimpleNamespace(chat_json=Mock(return_value={'action': 'blocked', 'reason': 'cannot edit /device/'}))
            with patch('redrsi_serve.bootstrap.subprocess.run', return_value=types.SimpleNamespace(returncode=0)):
                res = initialize_with_recovery(engine, llm, board)
            self.assertEqual(res['commit'], 'clean_head')
            self.assertEqual(len(calls), 2)
            self.assertNotIn('data_parallel_size', engine.initial_launch_overrides)
            self.assertIn('"dp_shared_memory":false', engine.initial_launch_overrides['engram_config'])


if __name__=='__main__':unittest.main()
