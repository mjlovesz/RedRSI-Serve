"""External hardware sampling across NVIDIA GPU, Huawei Ascend NPU, Kunlunxin XPU, and PPU.

Run beside an experiment; raw JSONL samples preserve missing observations as missing.
Idle fraction is device-samples with compute utilization <=5%, not wall-clock kernel occupancy.
"""
import argparse
import csv
import json
import os
import pathlib
import re
import shutil
import subprocess
import time


def sample_kunlun():
    xbin = shutil.which('xpu-smi') or '/usr/local/xpu/bin/xpu-smi'
    p = subprocess.run([xbin], capture_output=True, text=True, timeout=4, env={**os.environ, 'LD_LIBRARY_PATH': ''})
    if p.returncode:
        raise RuntimeError(p.stderr.strip()[:200])
    rows = re.findall(r'\|\s*([^|]*?)\s*\|\s*(\d+)\s*MiB\s*/\s*(\d+)\s*MiB\s*\|\s*(\d+)%', p.stdout or '')
    devices = []
    for idx, (col1, mu, mt, util) in enumerate(rows):
        pm = re.search(r'(\d+(?:\.\d+)?)\s*W\s*/', col1)
        devices.append(dict(
            uuid=f'xpu-{idx}',
            sm_util_pct=float(util),
            memory_used_mib=float(mu),
            memory_total_mib=float(mt),
            power_w=float(pm.group(1)) if pm else None,
        ))
    if not devices:
        raise RuntimeError('No Kunlunxin XPU device samples returned')
    return devices


def sample_ascend():
    nbin = shutil.which('npu-smi') or '/usr/local/Ascend/driver/tools/npu-smi'
    p = subprocess.run([nbin, 'info'], capture_output=True, text=True, timeout=4)
    if p.returncode or 'Ascend' not in (p.stdout or ''):
        raise RuntimeError((p.stderr or p.stdout or 'npu-smi failed').strip()[:200])
    rows = re.findall(r'\|\s*(?:[0-9A-Fa-f]{4}:[^\n|]+|NA)\s*\|\s*(\d+)\s+\d+\s*/\s*\d+\s+(\d+)\s*/\s*(\d+)', p.stdout or '')
    devices = []
    for idx, (util, mu, mt) in enumerate(rows):
        devices.append(dict(
            uuid=f'npu-{idx}',
            sm_util_pct=float(util),
            memory_used_mib=float(mu),
            memory_total_mib=float(mt),
            power_w=None,
        ))
    if not devices:
        raise RuntimeError('No Ascend NPU device samples returned')
    return devices


def sample_nvidia(smi_bin: str = 'nvidia-smi'):
    p = subprocess.run([smi_bin, '--query-gpu=uuid,utilization.gpu,memory.used,power.draw',
                        '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=4)
    if p.returncode:
        raise RuntimeError(p.stderr.strip()[:200])
    devices = []
    for row in csv.reader(p.stdout.splitlines()):
        if len(row) != 4:
            continue
        def number(value):
            try:
                return float(value.strip())
            except ValueError:
                return None
        devices.append(dict(uuid=row[0].strip(), sm_util_pct=number(row[1]), memory_used_mib=number(row[2]),
                            power_w=number(row[3])))
    if not devices:
        raise RuntimeError('No device samples returned')
    return devices


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--duration-sec', type=float, default=3600)
    ap.add_argument('--interval-sec', type=float, default=5)
    ap.add_argument('--owner-pid', type=int, default=0)
    args = ap.parse_args()
    root = pathlib.Path(args.run_dir)
    root.mkdir(parents=True, exist_ok=True)
    end = time.monotonic() + args.duration_sec
    valid = idle = 0
    samples = failed_samples = 0
    util_sum = 0.0
    owner_birth = None
    if args.owner_pid:
        stat = pathlib.Path('/proc') / str(args.owner_pid) / 'stat'
        if not stat.exists():
            return
        owner_birth = stat.read_text().rsplit(')',1)[1].split()[19]
    while time.monotonic() < end:
        if args.owner_pid:
            try:
                fields = (pathlib.Path('/proc') / str(args.owner_pid) / 'stat').read_text().rsplit(')',1)[1].split()
                if fields[0] == 'Z' or fields[19] != owner_birth:
                    break
            except FileNotFoundError:
                break
        start = time.monotonic()
        samples += 1
        has_xpu = bool(shutil.which('xpu-smi') or pathlib.Path('/usr/local/xpu/bin/xpu-smi').is_file())
        has_ppu = bool(shutil.which('ppu-smi'))
        has_npu = bool(shutil.which('npu-smi') or pathlib.Path('/usr/local/Ascend/driver/tools/npu-smi').is_file())
        src_name = 'xpu-smi' if has_xpu else ('ppu-smi' if has_ppu else ('npu-smi' if has_npu else 'nvidia-smi'))
        record = dict(ts=time.time(), source=src_name, devices=[], error=None)
        try:
            board = json.loads((root/'shared_board.json').read_text())
            lock = board.get('gpu_lock') or {}
            record['scheduler'] = {key: lock.get(key) for key in ('locked','holder','stage','ready_queue_depth')}
        except (OSError, ValueError):
            record['scheduler'] = None
        try:
            if has_xpu:
                record['devices'] = sample_kunlun()
            elif has_ppu:
                record['devices'] = sample_nvidia('ppu-smi')
            elif has_npu:
                record['devices'] = sample_ascend()
            else:
                record['devices'] = sample_nvidia('nvidia-smi')
            for d in record['devices']:
                u = d['sm_util_pct']
                if u is not None:
                    valid += 1
                    idle += int(u <= 5)
                    util_sum += u
        except Exception as exc:
            record['error'] = str(exc)
            failed_samples += 1
        record['observer_sec'] = round(time.monotonic() - start, 4)
        with (root / 'hardware_samples.jsonl').open('a') as f:
            f.write(json.dumps(record) + '\n')
        summary = dict(ts=record['ts'], source=record['source'], valid_device_samples=valid,
                       samples=samples, failed_samples=failed_samples,
                       mean_sm_util_pct=util_sum/valid if valid else None,
                       idle_device_sample_fraction=idle/valid if valid else None, idle_threshold_pct=5,
                       measurement='sampled hardware utilization; includes startup, recovery and profiling',
                       latest=record)
        tmp = root / 'hardware_utilization.tmp'
        tmp.write_text(json.dumps(summary, indent=2))
        tmp.replace(root / 'hardware_utilization.json')
        time.sleep(max(0.1, args.interval_sec - (time.monotonic() - start)))


if __name__ == '__main__':
    main()
