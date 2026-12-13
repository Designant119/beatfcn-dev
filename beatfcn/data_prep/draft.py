"""Feature extraction for new songs without Modal.

The Modal app only wrapped ``scripts.draft_song --extract-only``. This module
calls the same CLI locally, so extraction uses the same decoder/MERT build as
the training database.
"""
import json
import subprocess
import sys
from pathlib import Path


def extract(audio, features_dir, *, data_root='/data', checkpoint=None,
            device='cuda', out_dir=None, extra=None, repo=None):
    """Run ``draft_song --extract-only`` and return ``{'returncode', 'features_dir'}``."""
    repo = str(repo or Path(__file__).resolve().parents[2])
    checkpoint = str(checkpoint or f'{data_root}/full-database-v1/mert2-checkpoint')
    out_dir = str(out_dir or Path(data_root) / 'work' / 'draft-extract')
    cmd = [sys.executable, '-u', '-m', 'scripts.draft_song', '--extract-only',
           '--audio', str(audio), '--features-dir', str(features_dir),
           '--out-dir', out_dir, '--mert-source', checkpoint, '--device', device]
    if extra:
        cmd += list(extra)
    print(' '.join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=repo, text=True)
    return dict(returncode=proc.returncode, features_dir=str(features_dir))
