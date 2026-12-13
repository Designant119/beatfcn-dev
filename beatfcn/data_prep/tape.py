"""Build the full-database native training tape without Modal.

The Modal app only wrapped ``scripts.build_full_native_tape`` in a CPU
container. Locally there is nothing to wrap: call the CLI with absolute paths.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def build(data_root='/data', targets_root=None, features_root=None, output=None,
          workers=16, limit=0, repo=None, phrase_bounds='mert', keep_base=False):
    """Run the tape builder, then re-cut at MERT phrase boundaries.

    ``build_full_native_tape`` cuts at a fixed ``MAX_CORE_US`` grid; the phrase
    rebuild is what makes requests follow the music. ``rephrase`` keeps the
    fixed-grid tape untouched and writes a ``-phrase`` sibling.
    """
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
    result = dict(returncode=proc.returncode, output=output, phrase_output=None)
    if proc.returncode or phrase_bounds == 'none':
        return result
    tape_json = Path(output)/('tape.json' if not limit else f'tape-limit{limit}.json')
    if not tape_json.is_file():
        return result
    phrase_output = f'{output}-phrase'
    # ``build_full_native_tape`` takes the ``features`` folder itself;
    # ``rebuild_native_tape_mert`` takes its parent and appends ``features`` internally.
    cmd = [sys.executable, '-u', '-m', 'scripts.rebuild_native_tape_mert',
           '--tape', str(tape_json), '--features-root', str(Path(features_root).parent),
           '--output', phrase_output, '--phrase-bounds', phrase_bounds]
    print(' '.join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=repo, env=env, text=True)
    result.update(returncode=proc.returncode, phrase_output=phrase_output, phrase_bounds=phrase_bounds)
    phrase_tape = Path(phrase_output)/'tape.json'
    if proc.returncode == 0 and phrase_tape.is_file() and not keep_base:
        rebuilt = json.loads(phrase_tape.read_text())
        if rebuilt.get('complete') and not rebuilt.get('skipped'):
            # The fixed-grid tape was only the phrase rebuild's source; keeping it
            # next to a complete phrase tape just doubles the disk for nothing.
            shutil.rmtree(Path(output), ignore_errors=True)
            result['base_removed'] = True
    return result
