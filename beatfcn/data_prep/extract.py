"""Full-database MERT feature extraction without Modal.

The original ``beatfcn.cloud.full_database_app`` bound this pipeline to a Modal
H100 container. The compute body never needed Modal: it reads jobs from a
contract, decodes audio, runs MERT layers 12/23 and commits per-audio feature
folders. This module keeps that body and drops the container shell, so any
CUDA box can run it.

Local usage:
    python -m scripts.data_prep extract --data-root /data --contract <json>
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import os
import time

import numpy as np
from .contract import (GPU_UTILIZATION_REQUIRED, GPU_TAKE_INTERVAL_S,
    GPU_ROLLING_INTERVALS, GPU_CHECK_AFTER_S, FEATURE_FILES, StableGpuMonitor,
    verify_feature_folder)

ROOT = '/data'
REMOTE_ROOT = 'full-database-v1'
CHECKPOINT = '/data/full-database-v1/mert2-checkpoint'
# Decode/write threads: mostly IO plus numpy, but a big box can feed the GPU faster than 8.
CPU_WORKERS = max(8, min(32, (os.cpu_count() or 8) // 2))
_ENCODER = None


def set_root(path):
    """Point the extractor at a different corpus root."""
    global ROOT
    ROOT = str(path)
    return ROOT


def set_checkpoint(path):
    """Point the MERT checkpoint loader at a different local directory."""
    global CHECKPOINT
    CHECKPOINT = str(path)
    return CHECKPOINT


def _commit():
    """No-op stand-in for modal.Volume.commit; kept for call-site parity."""


def encoder(checkpoint=None, device='cuda'):
    global _ENCODER
    if _ENCODER is None:
        from beatfcn.audio.mert2 import FrozenMert2
        _ENCODER = FrozenMert2(device=device, local_source=checkpoint or CHECKPOINT)
    return _ENCODER


def verify_beatfcn_sources(contract):
    """Verify local beatfcn source hashes against the frozen pilot contract."""
    import beatfcn
    package_root = Path(beatfcn.__file__).resolve().parent.parent
    for name, expected in contract.get('source_sha256', {}).items():
        if not name.startswith('beatfcn/'):
            continue
        path = package_root / name
        if not path.is_file():
            raise ValueError('Local source missing: ' + name)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('Local source differs from frozen contract: ' + name)


def _prefetch(job, data_root, temporary_root):
    from beatfcn.audio.local_mel_cache import complete_song_mel
    from beatfcn.train.full_database import decoded_audio
    audio, original, wave = decoded_audio(job, data_root, temporary_root)
    mel = complete_song_mel(wave)
    return dict(job=job, audio=audio, original=original, wave=wave, mel=mel)


def _write_feature(prefetched, output_root_path, temporary_root, features, expected, backend):
    from beatfcn.train.full_database import commit_feature
    started = time.monotonic()
    result = commit_feature(prefetched['audio'], Path(prefetched['original']), output_root_path,
        temporary_root, features, prefetched['mel'], expected, backend=backend)
    result['wall_s'] = time.monotonic() - started
    return result


def encode(contract, *, data_root=None, checkpoint=None, device='cuda',
           deadline_unix=None, cpu_workers=CPU_WORKERS, temporary_root=None):
    """Extract every job in ``contract`` into ``<data_root>/<output_root>/features``.

    Returns the same report shape as the Modal function, minus Volume calls.
    """
    from beatfcn.audio.mert2 import validate_local_source
    from beatfcn.train.full_database import feature_payloads
    if isinstance(contract, str):
        contract = json.loads(contract)
    data_root = str(data_root or ROOT)
    checkpoint = str(checkpoint or Path(data_root) / REMOTE_ROOT / 'mert2-checkpoint')
    verify_beatfcn_sources(contract)
    validate_local_source(checkpoint)
    output_root = contract['output_root']
    if not output_root.startswith(REMOTE_ROOT + '/'):
        raise ValueError('Output root must stay inside full-database-v1')
    jobs = contract['jobs']
    if not jobs or len({job['audio_sha256'] for job in jobs}) != len(jobs):
        raise ValueError('Jobs must be nonempty and unique by audio hash')
    model = encoder(checkpoint, device)
    if model.spec.layers != (12, 23):
        raise ValueError('Full database requires frozen MERT layers 12/23')
    encoder_dtype = str(getattr(model, 'dtype', 'torch.bfloat16')).split('.')[-1]
    backend = 'cuda_fp16' if encoder_dtype == 'float16' else 'cuda_bf16'
    output_root_path = Path(data_root) / output_root
    temporary_root = Path(temporary_root or Path(data_root) / 'work' / 'audio-cache').resolve()
    temporary_root.mkdir(parents=True, exist_ok=True)
    records = []
    failures = []
    stopped = False
    monitor = StableGpuMonitor()
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=cpu_workers, thread_name_prefix='full-db-cpu') as pool:
        ready = []
        # Existing receipts and their local recovery checks are cold setup, not stable GPU work.
        for job in jobs:
            folder = output_root_path / 'features' / job['audio_sha256']
            if (folder / 'receipt.json').exists():
                verified = verify_feature_folder(folder, job, model.revision)
                records.append(dict(audio_sha256=job['audio_sha256'], complete=True,
                    wall_s=0., files=verified['files'], existing=True))
            else:
                ready.append(job)
        if not ready:
            utilization = monitor.summary(applicable=False)
            return dict(run_id=contract.get('run_id'), output_root=output_root,
                attempted=len(records), planned=len(jobs), successes=records, failures=[],
                stopped=False, wall_s=time.monotonic() - started,
                recovery_verified=[record['audio_sha256'] for record in records],
                gpu_utilization=utilization, all_existing=True)
        monitor.start()
        new_audio_seconds = 0.
        try:
            prefetch_future = pool.submit(_prefetch, ready[0], data_root, temporary_root)
            writer_futures = []
            index = 0
            while index < len(ready):
                if (deadline_unix is not None and time.time() >= deadline_unix) or monitor.stop_reason:
                    stopped = True
                    break
                job = ready[index]
                try:
                    prefetched = prefetch_future.result()
                    if index + 1 < len(ready):
                        prefetch_future = pool.submit(_prefetch, ready[index + 1], data_root, temporary_root)
                    features, _, expected = feature_payloads(prefetched['wave'], model,
                        mel=prefetched['mel'])
                    writer_futures.append((job, pool.submit(_write_feature, prefetched,
                        output_root_path, temporary_root, features, expected, backend)))
                except Exception as exc:
                    failures.append(dict(audio_sha256=job['audio_sha256'],
                        error=f'{type(exc).__name__}: {exc}'))
                    stopped = True
                    break
                index += 1
                _commit()
                if index % 5 == 0 or index == len(ready):
                    print(dict(stage='full-database-mert', gpu_submitted=index,
                        successes=len(records) + len(writer_futures), failures=len(failures),
                        wall_s=time.monotonic() - started, gpu_monitor=monitor.summary()), flush=True)
            for job, future in writer_futures:
                try:
                    result = future.result()
                    records.append(dict(audio_sha256=job['audio_sha256'],
                        complete=result['complete'], wall_s=result['wall_s'],
                        files=result['files'], existing=False))
                    new_audio_seconds += float(job['audio_sec'])
                except Exception as exc:
                    failures.append(dict(audio_sha256=job['audio_sha256'],
                        error=f'{type(exc).__name__}: {exc}'))
            _commit()
        finally:
            monitor.close()
        utilization = monitor.summary()
        recovery = list(pool.map(lambda record: verify_feature_folder(
            output_root_path / 'features' / record['audio_sha256'],
            next(job for job in jobs if job['audio_sha256'] == record['audio_sha256']),
            model.revision), records))
    stable_s = utilization.get('stable_observed_s') or 0.
    throughput = dict(new_audio_seconds=new_audio_seconds,
        stable_pipeline_seconds=stable_s,
        audio_seconds_per_second=new_audio_seconds / stable_s if stable_s > 0 else None,
        new_jobs_per_second=sum(not record['existing'] for record in records) / stable_s
            if stable_s > 0 else None)
    return dict(run_id=contract.get('run_id'), output_root=output_root,
        attempted=len(records) + len(failures), planned=len(jobs),
        successes=records, failures=failures,
        stopped=stopped or bool(utilization['rolling_stop_reason']),
        recovery_verified=[record['audio_sha256'] for record in recovery],
        throughput=throughput, wall_s=time.monotonic() - started,
        gpu_utilization=utilization, all_existing=False)
