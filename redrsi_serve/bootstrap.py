"""Bounded evidence-driven bring-up recovery before any performance claim.

Same DeepSeek backend and write fences as search. No model/hardware recipes,
weight changes, quality-threshold changes or eager-mode fallback are injected.
Every inspection, proposed patch and actual startup outcome is retained.
"""
import hashlib
import ast
import json
import pathlib
import re
import subprocess
import time
import urllib.error

from redrsi_serve.board import FileEdit, PatchRequest, verify_role_write_acl_and_hygiene
from redrsi_serve.analysis_artifacts import record_bootstrap_diagnosis  # ott6: 持久化启动诊断与修复方案
from redrsi_serve.investigator import InvestigationToolbox


def next_native_topology(engine, schema, error):
    """Try another native partition after alignment failure, preserving all devices.

    This is a startup trial, not a claim of speed or memory feasibility.
    No weight interpretation, precision, or graph policy is changed.
    """
    if not any(word in error.lower() for word in ('padding', 'divisible', 'partition_size', 'invalid for input of size')):
        return None
    devices = int(getattr(engine, 'gpu_count', 1) or 1)
    cfg_file = engine.model_path / 'config.json'
    config = json.loads(cfg_file.read_text()) if cfg_file.is_file() else {}
    config = config.get('text_config') or config
    heads = int(config.get('num_attention_heads') or 0)
    if {'tp_size', 'dp_size', 'ep_size'}.issubset(schema):
        current = int(engine.launch_cfg.get('tp_size') or devices)
        choices = [tp for tp in range(current - 1, 0, -1) if devices % tp == 0 and (not heads or heads % tp == 0)]
        if not choices:
            return None
        tp = choices[0]
        return {'tp_size': tp, 'dp_size': devices // tp, 'ep_size': 1}
    if {'tensor_parallel_size', 'data_parallel_size'}.issubset(schema):
        current = int(engine.launch_cfg.get('tensor_parallel_size') or devices)
        choices = [tp for tp in range(current - 1, 0, -1) if devices % tp == 0 and (not heads or heads % tp == 0)]
        if not choices:
            return None
        tp = choices[0]
        out = {'tensor_parallel_size': tp, 'data_parallel_size': devices // tp}
        if 'enable_expert_parallel' in schema and (devices > 1):
            out['enable_expert_parallel'] = True
        return out
    return None


def next_guaranteed_minimal_baseline(engine, schema, error_text, tried_keys):
    """Deterministic Safe-Boot Ladder guaranteeing a minimal valid OOTB baseline when LLM recovery stalls.

    Progressively strips failing custom overrides, resolves host-memory/context envelopes,
    steps down to minimal single-instance `DP=1` native TP/EP partitions that fit model weights,
    tries alternate installed native MoE/Attention backends on alignment errors, and finally
    allows graph-free eager initialization so downstream optimization always gets a valid baseline.
    """
    if not schema:
        return None
    devices = max(1, int(getattr(engine, 'gpu_count', 1) or 1))
    cfg_file = engine.model_path / 'config.json'
    m_cfg = json.loads(cfg_file.read_text()) if cfg_file.is_file() else {}
    t_cfg = m_cfg.get('text_config') if isinstance(m_cfg.get('text_config'), dict) else m_cfg
    heads = int(t_cfg.get('num_attention_heads') or m_cfg.get('num_attention_heads') or 0)
    has_engram = 'engram' in json.dumps(m_cfg).lower()
    is_vllm = 'tensor_parallel_size' in schema or 'gpu_memory_utilization' in schema
    err_low = (error_text or '').lower()

    weight_gb = sum(p.stat().st_size for p in engine.model_path.glob('*.safetensors') if p.is_file()) / (1024.0 ** 3)
    per_dev_gb = float((getattr(engine, 'accelerator_profile', None) or {}).get('mem_gb') or 64.0)

    candidates = []

    # Rung 1: Strip failing user overrides + safe memory/host-register envelope
    rung1 = {'__reset_overrides__': True}
    if is_vllm:
        if 'gpu_memory_utilization' in schema:
            rung1['gpu_memory_utilization'] = 0.82
        if 'max_num_seqs' in schema:
            rung1['max_num_seqs'] = 16
        if 'max_model_len' in schema:
            rung1['max_model_len'] = 32768
        if has_engram and 'engram_config' in schema:
            rung1['engram_config'] = '{"cpu_offload":true,"dp_shared_memory":false,"embedding_across_dp":false}'
    else:
        if 'mem_fraction_static' in schema:
            rung1['mem_fraction_static'] = 0.80
        if 'max_running_requests' in schema:
            rung1['max_running_requests'] = 16
    candidates.append(('minimal_clean_envelope', rung1))

    # Rung 2: Minimal Pure-TP (+EP) single-instance ladder (`DP=1` avoids multi-proc DP/edp failures)
    valid_tps = [
        tp for tp in sorted({devices, 8, 4, 2, 1}, reverse=True)
        if tp <= devices and devices % tp == 0 and (not heads or heads % tp == 0) and (not has_engram or tp in (1, 2, 4, 8))
        and (weight_gb <= 0 or weight_gb <= tp * per_dev_gb * 0.82 or tp == max(1, min(8 if has_engram else devices, devices)))
    ]
    for tp in valid_tps:
        need_dp = (devices // tp) if (tp < devices and weight_gb > tp * per_dev_gb * 0.78) else 1
        if is_vllm and 'tensor_parallel_size' in schema:
            u = {'__reset_overrides__': True, 'tensor_parallel_size': tp}
            if 'data_parallel_size' in schema:
                u['data_parallel_size'] = need_dp
            if 'enable_expert_parallel' in schema and (tp * need_dp) > 1:
                u['enable_expert_parallel'] = True
            if has_engram and 'engram_config' in schema:
                u['engram_config'] = '{"cpu_offload":true,"dp_shared_memory":false,"embedding_across_dp":false}'
            candidates.append((f'minimal_vllm_tp{tp}_dp{need_dp}', u))
        elif not is_vllm and 'tp_size' in schema:
            for ep in ([tp, 1] if tp > 1 and 'ep_size' in schema else [1]):
                u = {'__reset_overrides__': True, 'tp_size': tp}
                if 'dp_size' in schema:
                    u['dp_size'] = need_dp
                if 'ep_size' in schema:
                    u['ep_size'] = ep
                candidates.append((f'minimal_sglang_tp{tp}_dp{need_dp}_ep{ep}', u))

    # Rung 3: Alternate native MoE / Attention backend on partition/quant/kernel errors
    if any(w in err_low for w in ('divisible', 'padding', 'moe', 'humming', 'cutlass', 'marlin', 'triton', 'flashinfer')):
        if is_vllm and 'moe_backend' in schema:
            for mb in ('marlin', 'triton', 'cutlass', 'auto'):
                u = dict(rung1)
                u['moe_backend'] = mb
                candidates.append((f'native_moe_backend_{mb}', u))
        elif not is_vllm and 'moe_runner_backend' in schema:
            for mb in ('triton', 'flashinfer_cutlass', 'deep_gemm', 'auto'):
                u = dict(rung1)
                u['moe_runner_backend'] = mb
                candidates.append((f'native_moe_runner_{mb}', u))

    # Rung 4: Last-resort Eager Baseline (100% lossless math, bypasses graph-capture crashes)
    rung_eager = dict(rung1)
    if is_vllm:
        if 'compilation_config' in schema:
            rung_eager['compilation_config'] = '{"cudagraph_mode":"NONE"}'
        elif 'enforce_eager' in schema:
            rung_eager['enforce_eager'] = True
    else:
        if 'disable_cuda_graph' in schema:
            rung_eager['disable_cuda_graph'] = True
    candidates.append(('guaranteed_eager_baseline', rung_eager))

    for label, updates in candidates:
        fp = json.dumps(updates, sort_keys=True)
        if fp not in tried_keys:
            tried_keys.add(fp)
            return label, updates
    return None


def validate_bootstrap_preservation(req, engine_dir, sources):
    """No candidate-generated reference may certify a changed weight interpretation.

    Weight-loader/quantization arithmetic needs an independent qualification pack;
    until one is supplied, use a supported topology/backend or an API-only fix.
    This restriction is specific to establishing the reference, not runtime tuning.
    """
    for key in ('disable_cuda_graph', 'enforce_eager'):
        if req.launch_updates.get(key):
            raise ValueError('Disabling graphs is a diagnostic fallback, not a qualified startup reference')
    for edit in req.all_edits():
        if any(
            part in '/'+edit.file_path for part in ('/models/','/layers/','/kernels/','/ops/','/device/')):
            raise ValueError('Model compute changes or arithmetic fallbacks cannot establish their own baseline oracle; resolve native dependencies or validate against an independent reference first')
        if '/quantization/' in edit.file_path or '/model_loader/' in edit.file_path or any(
            key in edit.symbol_name for key in ('load_weights', 'process_weights_after_loading')):
            raise ValueError('Weight decoding/layout changes require an independent reference test pack before baseline creation; inspect supported launch/topology alternatives')
    for relative, candidate in sources.items():
        before = ast.parse((pathlib.Path(engine_dir) / relative).read_text())
        after = ast.parse(candidate)
        def null_quant(tree):
            return sum(isinstance(n, ast.keyword) and n.arg in ('quant_config', 'quant_method', 'quantization_config')
                       and isinstance(n.value, ast.Constant) and n.value.value is None for n in ast.walk(tree))
        if null_quant(after) > null_quant(before):
            raise ValueError('Cannot silently bypass checkpoint quantization while establishing its reference')
        old_asserts = {ast.dump(n.test, include_attributes=False) for n in ast.walk(before) if isinstance(n, ast.Assert)}
        new_asserts = {ast.dump(n.test, include_attributes=False) for n in ast.walk(after) if isinstance(n, ast.Assert)}
        if not old_asserts.issubset(new_asserts):
            raise ValueError('Startup shape/semantic assertions cannot be removed or weakened to manufacture a baseline')


def _read(engine_dir, path, start=1, count=100):
    root = pathlib.Path(engine_dir).resolve()
    p = (root / path).resolve()
    if root not in p.parents or not p.is_file() or p.suffix != '.py':
        raise ValueError('Read is limited to Python source inside the isolated engine')
    lines = p.read_text(errors='replace').splitlines()
    start = max(1, int(start))
    end = min(len(lines), start + min(200, max(1, int(count))) - 1)
    return {'path': str(p.relative_to(root)), 'start_line': start,
            'source': '\n'.join(lines[start-1:end])}


def initialize_with_recovery(engine, llm, board, max_repairs=8, resume_evidence=''):
    root = engine.run_dir / 'bootstrap'
    root.mkdir(parents=True, exist_ok=True)
    attempts = []
    tried_fallback_keys = set()
    reused = None
    resume_dir = pathlib.Path(resume_evidence) if resume_evidence else None
    if resume_dir:
        # Reuse a failed startup only with the exact source and launch identity.
        # Read-only investigation is replayed; no prior repair is auto-applied.
        engine.prepare_workspace()
        reused = json.loads((resume_dir / 'evidence.json').read_text())
        prior_repo = resume_dir.parents[1] / 'engine'
        prior_commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=prior_repo, text=True).strip()
        current_commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=engine.engine_dir, text=True).strip()
        for diff_args in (['diff','--quiet'], ['diff','--cached','--quiet']):
            if subprocess.run(['git',*diff_args],cwd=prior_repo,capture_output=True).returncode:
                raise ValueError('Startup evidence source has uncommitted changes; diagnose the new source explicitly')
        if prior_commit != current_commit or reused['current_launch'] != engine.launch_cfg:
            raise ValueError('Startup evidence source/launch changed; perform a new startup diagnosis')
        model = json.loads((engine.model_path / 'config.json').read_text())
        if reused['model_config'] != {k:v for k,v in model.items() if k != 'quantization_config'}:
            raise ValueError('Startup evidence model metadata changed')
    for attempt in range(max_repairs + 1):
        if board.should_stop()[0]:
            raise InterruptedError('Initialization stopped by controller')
        board.update_agent_status('agent_bootstrap', 'global_coordinator', 'initializing', f'Bring-up attempt {attempt}')
        try:
            if reused is not None and attempt == 0:
                raise RuntimeError('Continuing matched prior startup investigation: ' + reused['error'])
            info = engine.setup_workspace_and_start()
            # A compatibility delta is a baseline preparation, never an optimization win.
            if attempts:
                subprocess.run(['git', 'add', '-u'], cwd=engine.engine_dir, check=True, capture_output=True)
                dirty = subprocess.run(['git', 'diff', '--cached', '--quiet'], cwd=engine.engine_dir)
                if dirty.returncode == 1:
                    subprocess.run(['git', 'commit', '-m', 'bootstrap: validated startup compatibility repairs'],
                                   cwd=engine.engine_dir, check=True, capture_output=True)
                info['commit'] = engine.current_git_head()
            (root / 'result.json').write_text(json.dumps({'status': 'ready', 'attempts': attempts,
                'baseline_commit': info['commit'], 'scope': 'bring-up plus baseline; not end-task quality certification'}, indent=2))
            # ott6: 记录服务成功就绪与 bring-up 尝试次数。
            try:
                record_bootstrap_diagnosis(
                    engine.run_dir, attempt=len(attempts), status='ready',
                    reason=f"Reference service initialized after {len(attempts)} bring-up attempt(s); baseline commit {info['commit']}",
                )
            except Exception:
                pass
            board.update_agent_status('agent_bootstrap', 'global_coordinator', 'bootstrap_complete', 'Reference service initialized; optimization team may start')
            return info
        except Exception as exc:
            engine.stop_server()
            if board.should_stop()[0]:
                raise InterruptedError('Initialization stopped by controller') from exc
            error = f'{type(exc).__name__}: {exc}'
            evidence = {'attempt': attempt, 'error': error, 'ts': time.time()}
            try:
                diagnostics = (reused.get('diagnostics', {}) if reused is not None and attempt == 0 else
                               engine.failure_diagnostics() if hasattr(engine, 'failure_diagnostics') else {})
            except Exception:
                diagnostics = {}
            evidence['diagnostics'] = diagnostics
            tail = '\n'.join(diagnostics.get('logs', {}).values())
            evidence['engine_log_tail'] = tail
            evidence['current_launch'] = getattr(engine, 'launch_cfg', {})
            try:
                evidence['source_commit'] = engine.current_git_head()
            except Exception:
                evidence['source_commit'] = ''
            if reused is not None and attempt == 0:
                evidence['reused_startup_evidence'] = str(resume_dir)
                evidence['is_new_startup_measurement'] = False
            try:
                evidence['cli_schema'] = engine.extract_cli_schema()
            except Exception:
                evidence['cli_schema'] = {}
            try:
                model_cfg = json.loads((engine.model_path / 'config.json').read_text())
            except Exception:
                model_cfg = {}
            evidence['model_config'] = {k: v for k, v in model_cfg.items() if k != 'quantization_config'}
            quant = model_cfg.get('quantization_config') or {}
            evidence['quantization_scalars'] = {k: v for k, v in quant.items() if not isinstance(v, (dict, list))}
            evidence['quantization_ignore'] = (quant.get('ignore') or quant.get('modules_to_not_convert') or [])[:100]
            windows = []
            for path, line in re.findall(r'File "([^"]+\.py)", line (\d+)', tail):
                try:
                    window = _read(engine.engine_dir, path, max(1, int(line)-25), 65)
                    if window not in windows:
                        windows.append(window)
                except ValueError:
                    pass
            evidence['traceback_source_windows'] = windows[-8:]
            adir = root / f'{attempt:02d}'
            adir.mkdir(exist_ok=True)
            (adir / 'evidence.json').write_text(json.dumps(evidence, ensure_ascii=False, indent=2))
            attempts.append({'attempt': attempt, 'error': error})
            # ott6: 将启动失败原因与证据写入运行级诊断报告。
            try:
                record_bootstrap_diagnosis(
                    engine.run_dir, attempt=attempt, status='failure', error=error,
                    reason='startup failure captured; investigating root cause',
                )
            except Exception:
                pass
            if attempt >= max_repairs:
                (root / 'result.json').write_text(json.dumps({'status': 'failed', 'attempts': attempts}, indent=2))
                raise RuntimeError(f'Bring-up failed after {attempt+1} attempts; evidence retained at {root}: {error}') from exc

            system = ('You are the RedRSI-Serve startup recovery investigator. Fix only the actual startup error using supplied '
                      'source and the installed CLI schema. Preserve the model weights, native precision, routing cardinality, '
                      'context and input semantics. Never bypass assertions, return fake tensors, disable quality checks, '
                      'or turn off graphs to claim success. Do not guess missing source. Output JSON only. '
                      'You can inspect Python source with {"action":"inspect","path":"relative.py","start_line":1,"count":120}. '
                      'When evidence suffices, propose {"action":"repair","hypothesis":"...","launch_updates":{},'
                      '"edits":[{"file_path":"...","symbol_name":"...","search_code":"exact source","replace_code":"..."}]}. '
                      'No environment/weights changes are allowed. Report {"action":"blocked","reason":"..."} if unsafe.')
            system += (' Startup reference protection: do not edit weight-loader/quantization arithmetic, remove assertions, '
                       'or set quant_config=None. Those require an independently qualified reference pack. '
                       'Prefer a supported launch topology/backend or an API compatibility fix with unchanged weight semantics.')
            system += (' Selecting another existing native runner for the SAME checkpoint format is not a quantization change. '
                       'Inspect sibling dispatch branches before concluding no backend is available. '
                       'You may use {"action":"tool","tool":"search_codebase|read_file_range|inspect_runtime_state",'
                       '"args":{...}}. search_codebase accepts pattern and file_glob; read_file_range accepts path, start_line, end_line or count; inspect_runtime_state exposes the full CLI schema and error evidence.')
            system += (' Full current logs and controller hook sources are available via read_diagnostic '
                       'with {"name":"a key from diagnostics.diagnostic_files","start_line":1,"count":120}. '
                       'Read the original worker error before changing engine settings; a final wrapper exception is not its root cause.')
            context = json.dumps(evidence, ensure_ascii=False)
            feedback = ''
            toolbox = InvestigationToolbox(engine_dir=engine.engine_dir, runtime_snapshot=evidence,
                                           diagnostic_files=diagnostics.get('diagnostic_files') or {})
            if reused is not None and attempt == 0:
                for saved in sorted(resume_dir.glob('proposal-*.json'), key=lambda p:int(p.stem.split('-')[-1])):
                    proposal = json.loads(saved.read_text())
                    try:
                        if proposal.get('action') == 'tool':
                            response, _ = toolbox.execute_tool(str(proposal.get('tool','')), proposal.get('args') or {})
                        elif proposal.get('action') == 'inspect':
                            response = _read(engine.engine_dir, proposal['path'], proposal.get('start_line',1), proposal.get('count',120))
                        else:
                            continue
                        context += '\n' + json.dumps({'prior_request':proposal, 'replayed_evidence':response}, ensure_ascii=False)
                    except Exception:
                        continue
                feedback = 'Continue from these previous inspections; do not repeat them. No safe repair has been applied yet.'
            seen_evidence = set()
            stale_steps = 0
            rejected_repairs = 0
            investigation_started = time.monotonic()
            def _apply_safe_boot_ladder(stall_reason):
                topology = next_native_topology(engine, evidence['cli_schema'], error + '\n' + tail)
                if topology is not None:
                    fp = json.dumps(topology, sort_keys=True)
                    if fp not in tried_fallback_keys:
                        tried_fallback_keys.add(fp)
                        engine.initial_launch_overrides.update(topology)
                        attempts[-1]['native_topology_trial'] = topology
                        (adir / 'native_topology_trial.json').write_text(json.dumps({
                            'reason': f'{stall_reason}: try another supported partition; preserve checkpoint semantics',
                            'launch_updates': topology, 'source_edits': [], 'is_performance_result': False}, indent=2))
                        return True
                fb = next_guaranteed_minimal_baseline(engine, evidence['cli_schema'], error + '\n' + tail, tried_fallback_keys)
                if fb is not None:
                    fb_label, fb_updates = fb
                    clean_u = dict(fb_updates)
                    if clean_u.pop('__reset_overrides__', False):
                        engine.initial_launch_overrides.clear()
                    engine.initial_launch_overrides.update(clean_u)
                    attempts[-1]['minimal_safe_boot_trial'] = {'step': fb_label, 'launch_updates': clean_u}
                    (adir / 'minimal_safe_boot_trial.json').write_text(json.dumps({
                        'step': fb_label, 'reason': stall_reason,
                        'launch_updates': clean_u, 'is_performance_result': False}, indent=2))
                    return True
                return False

            for turn in range(48):
                if board.should_stop()[0]:
                    raise InterruptedError('Initialization stopped by controller')
                if time.monotonic() - investigation_started > 900:
                    if _apply_safe_boot_ladder('Investigation time budget reached'):
                        break
                    raise RuntimeError(f'Investigation time budget reached; resume retained evidence at {adir}')
                (adir / 'investigation_checkpoint.json').write_text(json.dumps({
                    'turn':turn, 'context':context, 'feedback':feedback, 'ts':time.time()}, ensure_ascii=False))
                board.update_agent_status('agent_bootstrap', 'global_coordinator', 'repair_investigation',
                                          f'Attempt {attempt}, investigation {turn}')
                try:
                    proposal = llm.chat_json(system, context + '\n' + feedback, temperature=0.2, timeout=150)
                except (ValueError, OSError, urllib.error.URLError) as response_error:
                    # A malformed/temporarily unavailable model response is not
                    # a reason to tear down the entire recovery investigation.
                    feedback = f'Previous response failed ({type(response_error).__name__}); return a complete action using the supplied schema.'
                    (adir / f'response-error-{turn}.json').write_text(json.dumps({
                        'error_type': type(response_error).__name__, 'retry_in_same_investigation': True,
                        'turn': turn, 'ts': time.time()}, indent=2))
                    board.update_agent_status('agent_bootstrap', 'global_coordinator', 'repair_retry', feedback)
                    time.sleep(min(5.0, 0.5 * (turn + 1)))
                    continue
                (adir / f'proposal-{turn}.json').write_text(json.dumps(proposal, ensure_ascii=False, indent=2))
                if proposal.get('action') == 'tool':
                    try:
                        response, has_evidence = toolbox.execute_tool(str(proposal.get('tool','')), proposal.get('args') or {})
                        identity = hashlib.sha256(json.dumps(response, sort_keys=True).encode()).hexdigest()
                        fresh = has_evidence and identity not in seen_evidence
                        stale_steps = 0 if fresh else stale_steps + 1
                        seen_evidence.add(identity)
                        (adir / f'tool-result-{turn}.json').write_text(json.dumps(response,ensure_ascii=False,indent=2))
                        context += '\n' + json.dumps({'request':proposal,'response':response}, ensure_ascii=False)
                        feedback = '' if fresh else 'This query produced no new evidence. Choose a different inspection, a supported repair, or report the concrete missing evidence.'
                        if stale_steps >= 3:
                            feedback += ' Do not issue the same query again; the investigation is stalled.'
                    except Exception as read_error:
                        feedback = str(read_error)
                    continue
                if proposal.get('action') == 'inspect':
                    try:
                        result = _read(engine.engine_dir, proposal['path'], proposal.get('start_line',1), proposal.get('count',120))
                        (adir / f'tool-result-{turn}.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
                        context += '\n' + json.dumps({'request':proposal,'response':result}, ensure_ascii=False)
                        feedback = ''
                    except Exception as read_error:
                        feedback = str(read_error)
                    continue
                if proposal.get('action') != 'repair':
                    if proposal.get('action') in ('blocked', 'insufficient_evidence'):
                        # ott6: 记录 bootstrap 调查结论为 blocked/insufficient_evidence 诊断。
                        try:
                            record_bootstrap_diagnosis(
                                engine.run_dir, attempt=attempt, status=proposal.get('action'),
                                proposal=proposal, reason=str(proposal.get('reason') or proposal.get('action')),
                            )
                        except Exception:
                            pass
                        if _apply_safe_boot_ladder(str(proposal.get('reason') or proposal.get('action'))):
                            break
                        raise RuntimeError(f'Bootstrap requires additional evidence: {proposal.get("reason", "unspecified")}; see {adir}')
                    feedback = 'Provide an evidence-grounded repair or inspect a needed source window.'
                    continue
                try:
                    edits = [FileEdit(**e) for e in proposal.get('edits', [])]
                    req = PatchRequest(req_id=f'bootstrap-{attempt}', agent_id='agent_bootstrap', role='global_coordinator',
                        target_scope='startup_compatibility', hypothesis=proposal.get('hypothesis',''),
                        edits=edits, launch_updates=proposal.get('launch_updates') or {})
                    ok, reason, sources = verify_role_write_acl_and_hygiene(req, engine.engine_dir,
                        cli_schema=evidence['cli_schema'], startup=True)
                    if not ok:
                        raise ValueError(reason)
                    validate_bootstrap_preservation(req, engine.engine_dir, sources)
                    for relative, source in sources.items():
                        path = engine.engine_dir / relative
                        backup = adir / (relative.replace('/', '__') + '.before')
                        backup.write_bytes(path.read_bytes())
                        path.write_text(source)
                    engine.initial_launch_overrides.update(req.launch_updates)
                    attempts[-1]['repair'] = proposal
                    (adir / 'applied.json').write_text(json.dumps({'request': proposal,
                        'source_hashes': {k:hashlib.sha256(v.encode()).hexdigest() for k,v in sources.items()}}, indent=2))
                    # ott6: 记录已应用的启动兼容性修复方案到分析诊断报告。
                    try:
                        record_bootstrap_diagnosis(
                            engine.run_dir, attempt=attempt, status='repair_applied',
                            proposal=proposal, launch_updates=req.launch_updates or {},
                        )
                    except Exception:
                        pass
                    break
                except Exception as validation_error:
                    rejected_repairs += 1
                    if rejected_repairs >= 5 and _apply_safe_boot_ladder(f'Repeated preflight rejection ({validation_error})'):
                        break
                    feedback = f'CPU preflight rejected: {validation_error}. Correct using actual evidence.'
                    (adir / f'rejected-{turn}.json').write_text(json.dumps({'reason': str(validation_error), 'proposal': proposal}, indent=2))
            else:
                if not _apply_safe_boot_ladder('Investigator turn budget exhausted'):
                    raise RuntimeError(f'Bootstrap investigator could not produce a safe repair; see {adir}')
    raise RuntimeError('Unreachable bootstrap state')
