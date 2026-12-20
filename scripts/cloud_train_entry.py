"""Run one frozen training plan on any Linux GPU box: the Modal-free entry point.

Modal only packed the image, mounted the volume and spawned the driver. The driver itself
(``scripts.run_local_song_baseline``) is plain Python, so any machine with a CUDA GPU, the
repo and the data can run the same plan:

    python -m scripts.cloud_train_entry --plan /data/stage0/plans/xxx.json

Checks the GPU, the plan's data paths and the repo, then runs the driver with the log
tee'd to ``logs/<plan>.log``. Pass ``--background`` for a detached run.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _check_gpu():
    try:
        import torch
    except ImportError as exc:
        raise SystemExit('torch is not installed; install the CUDA build first') from exc
    if not torch.cuda.is_available():
        raise SystemExit('no CUDA GPU visible; this plan needs one')
    free, total = torch.cuda.mem_get_info()
    return dict(name=torch.cuda.get_device_name(0), total_gb=round(total / 2**30, 1),
                free_gb=round(free / 2**30, 1))


def _rewrite(value, old, new):
    """Replace an absolute path prefix inside a plan, including dict keys."""
    if isinstance(value, str) and (value == old or value.startswith(old + '/')):
        return new + value[len(old):]
    if isinstance(value, dict):
        rewritten = {}
        for key, item in value.items():
            new_key = _rewrite(key, old, new) if isinstance(key, str) else key
            if new_key in rewritten:
                raise ValueError('path rewrite would merge duplicate keys: ' + str(new_key))
            rewritten[new_key] = _rewrite(item, old, new)
        return rewritten
    if isinstance(value, list):
        return [_rewrite(v, old, new) for v in value]
    return value


def _prepare_plan(plan_path, data_root, *, repo=REPO):
    plan_path = Path(plan_path)
    repo = Path(repo).resolve()
    data_root = str(Path(data_root).expanduser().resolve())
    plan = json.loads(plan_path.read_text())
    if data_root != '/data':
        rewritten = _rewrite(plan, '/data', data_root.rstrip('/'))
        # Only stage a rebased plan when /data actually appears. Staging an
        # identical copy changes the plan sha; a later stage_from_plan pointing
        # at the original JSON then fails load_stage's sha identity check.
        if rewritten != plan:
            staged = plan_path.with_name(plan_path.stem + '.data-root.json')
            staged.write_text(json.dumps(rewritten, ensure_ascii=False, indent=2) + '\n')
            plan, plan_path = rewritten, staged

    def resolve(value):
        path = Path(value).expanduser()
        return path if path.is_absolute() else (repo / path).resolve()

    for key in ('tape', 'mert_features'):
        value = plan.get(key)
        if value and not resolve(value).exists():
            raise SystemExit(f'plan {key} is missing: {value}')
    for key in ('output', 'checkpoint_dir'):
        value = plan.get(key)
        if value:
            resolve(value).parent.mkdir(parents=True, exist_ok=True)
    return plan, plan_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--data-root', default='/data')
    parser.add_argument('--repo', default=str(REPO))
    parser.add_argument('--background', action='store_true')
    parser.add_argument('--log', default=None)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    gpu = dict(skipped=True) if args.dry_run else _check_gpu()
    repo = Path(args.repo).resolve()
    if not (repo / 'scripts' / 'run_local_song_baseline.py').is_file():
        raise SystemExit(f'not a beatfcn repo: {repo}')
    plan, plan_path = _prepare_plan(args.plan, args.data_root, repo=repo)
    log = Path(args.log) if args.log else repo / 'logs' / (plan_path.stem + '.log')
    log.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, '-m', 'scripts.run_local_song_baseline', '--plan', str(plan_path.resolve())]
    if args.resume:
        cmd.append('--resume')
    pythonpath = str(repo)
    if os.environ.get('PYTHONPATH'):
        pythonpath += os.pathsep + os.environ['PYTHONPATH']
    env = dict(os.environ, PYTHONPATH=pythonpath)
    print(json.dumps(dict(phase='preflight', gpu=gpu, plan=str(plan_path), repo=str(repo),
                          log=str(log), command=cmd), ensure_ascii=False, indent=1))
    if args.dry_run:
        return 0
    with log.open('ab') as stream:
        if args.background:
            proc = subprocess.Popen(cmd, cwd=str(repo), env=env, stdout=stream,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            print(json.dumps(dict(phase='spawned', pid=proc.pid, log=str(log)), ensure_ascii=False))
            return 0
        proc = subprocess.run(cmd, cwd=str(repo), env=env, stdout=stream, stderr=subprocess.STDOUT)
    print(json.dumps(dict(phase='finished', returncode=proc.returncode, log=str(log)), ensure_ascii=False))
    return proc.returncode


if __name__ == '__main__':
    sys.exit(main())
