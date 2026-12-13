"""Feature extraction for new songs without Modal.

The Modal app only wrapped ``scripts.draft_song --extract-only``. This module
calls the same CLI locally, so extraction uses the same decoder/MERT build as
the training database. The process group is killed on timeout, as the Modal
function did, so one bad file cannot hang the run forever.
"""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def extract(audio, features_dir, *, data_root='/data', checkpoint=None,
            device='cuda', out_dir=None, extra=None, repo=None, timeout=1700):
    """Run ``draft_song --extract-only`` and return ``{'returncode', 'features_dir', 'tail'}``."""
    repo = str(repo or Path(__file__).resolve().parents[2])
    checkpoint = str(checkpoint or f'{data_root}/full-database-v1/mert2-checkpoint')
    out_dir = str(out_dir or Path(data_root) / 'work' / 'draft-extract')
    cmd = [sys.executable, '-u', '-m', 'scripts.draft_song', '--extract-only',
           '--audio', str(audio), '--features-dir', str(features_dir),
           '--out-dir', out_dir, '--mert-source', checkpoint, '--device', device]
    if extra:
        cmd += list(extra)
    env = dict(os.environ, PYTHONPATH=repo)
    if os.environ.get('PYTHONPATH'):
        env['PYTHONPATH'] += os.pathsep + os.environ['PYTHONPATH']
    started = time.monotonic()
    print(' '.join(cmd), flush=True)
    proc = subprocess.Popen(cmd, cwd=repo, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, start_new_session=True)
    try:
        out, _ = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        out, _ = proc.communicate()
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
    return dict(returncode=proc.returncode, features_dir=str(features_dir),
                tail=(out or '')[-4000:], wall_s=round(time.monotonic() - started, 1))
