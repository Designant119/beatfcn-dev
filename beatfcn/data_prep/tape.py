"""Build the full-database native training tape without Modal.

The Modal app only wrapped ``scripts.build_full_native_tape`` in a CPU
container. Locally there is nothing to wrap: call the CLI with absolute paths.
"""
import os
import subprocess
import sys
from pathlib import Path


def build(data_root='/data', targets_root=None, features_root=None, output=None,
          workers=16, limit=0, repo=None):
    """Run the tape builder and return ``{'returncode', 'output'}``."""
    data_root = str(data_root)
    targets_root = targets_root or f'{data_root}/full-database-v1/targets/targets'
    features_root = features_root or f'{data_root}/full-database-v1/mert-graph-diagnostic-v2/features'
    output = output or f'{data_root}/full-database-v1/native-v2-tape'
    repo = str(repo or Path(__file__).resolve().parents[2])
    cmd = [sys.executable, '-u', '-m', 'scripts.build_full_native_tape',
           '--targets-root', targets_root, '--features-root', features_root,
           '--output', output, '--workers', str(workers)]
    if limit:
        cmd += ['--limit', str(limit)]
    env = dict(os.environ, PYTHONPATH=repo)
    if os.environ.get('PYTHONPATH'):
        env['PYTHONPATH'] += os.pathsep + os.environ['PYTHONPATH']
    print(' '.join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=repo, env=env, text=True)
    return dict(returncode=proc.returncode, output=output)
