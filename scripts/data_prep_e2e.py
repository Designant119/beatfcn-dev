"""真机一条命令跑完数据准备全链路。

    python -m scripts.data_prep_e2e --data-root /data --osu-shards 0 --phira-limit 20

步骤（失败即停，每步打印下一句该看什么）：

  1. 自检          scripts.smoke_data_prep
  2. 下载解析语料  scripts.data_prep ingest
  3. 下载 MERT 权重 prepare --stage checkpoint
  4. 切训练目标    prepare --stage targets
  5. 生成提特征合同 jobs
  6. GPU 提特征    extract
  7. 拼训练 tape   tape --limit

先小规模跑通（1 个 osu shard、20 首 phira），确认全链路没问题再放开全量。
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def run(cmd, label):
    print(f'\n===== {label} =====', flush=True)
    print(' '.join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=str(REPO))
    if proc.returncode:
        raise SystemExit(f'{label} 失败，退出码 {proc.returncode}')
    print(f'===== {label} 完成 =====', flush=True)


def find_tape(root, limit=0):
    """Where this run's tape actually landed.

    Full builds use ``native-v2-tape-phrase/tape.json`` (or ``tape.json`` before
    a phrase rebuild). Limited smoke builds keep their own
    ``native-v2-tape-limit{N}-phrase/tape.json`` so they never overwrite or
    delete the full phrase/base artifacts.
    """
    base = Path(root) / 'full-database-v1' / 'native-v2-tape'
    if limit:
        phrase = Path(root) / 'full-database-v1' / f'native-v2-tape-limit{limit}-phrase'
        candidates = (phrase / 'tape.json', base / f'tape-limit{limit}.json')
    else:
        phrase = Path(root) / 'full-database-v1' / 'native-v2-tape-phrase'
        candidates = (phrase / 'tape.json', base / 'tape.json')
    for path in candidates:
        if path.is_file():
            return path
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', default='/data')
    parser.add_argument('--osu-shards', default='0', help='先用一个 shard 试')
    parser.add_argument('--phira-limit', type=int, default=20)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--limit', type=int, default=1, help='tape 只拼几首')
    parser.add_argument('--skip-ingest', action='store_true')
    parser.add_argument('--skip-checkpoint', action='store_true')
    parser.add_argument('--skip-extract', action='store_true')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    root = Path(args.data_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    contract = root / 'contract.json'

    py = [sys.executable, '-u', '-m']
    print('\n===== 1/7 自检 =====', flush=True)
    smoke = subprocess.run(py + ['scripts.smoke_data_prep', '--data-root', str(root)], cwd=str(REPO))
    if smoke.returncode:
        print('自检有缺项，继续跑；ingest/prepare 会补数据。', flush=True)
    if not args.skip_ingest:
        run(py + ['scripts.data_prep', 'ingest', '--data-root', str(root),
                  '--osu-shards', args.osu_shards, '--phira-limit', str(args.phira_limit),
                  '--workers', str(args.workers)], '2/7 下载解析语料')
    contract.write_text(json.dumps({'output_root': 'full-database-v1',
                                    'manifest': 'manifest/charts.jsonl'}, indent=2) + '\n')
    if not args.skip_checkpoint:
        run(py + ['scripts.data_prep', 'prepare', '--data-root', str(root),
                  '--stage', 'checkpoint', '--contract', str(contract)], '3/7 下载 MERT 权重')
    run(py + ['scripts.data_prep', 'prepare', '--data-root', str(root),
              '--stage', 'targets', '--contract', str(contract)], '4/7 切训练目标')
    jobs = root / 'jobs.json'
    run(py + ['scripts.data_prep', 'jobs', '--data-root', str(root),
              '--manifest', str(root / 'manifest' / 'charts.jsonl'), '--out', str(jobs)], '5/7 生成提特征合同')
    if not args.skip_extract:
        run(py + ['scripts.data_prep', 'extract', '--data-root', str(root),
                  '--contract', str(jobs), '--device', args.device], '6/7 GPU 提特征')
    run(py + ['scripts.data_prep', 'tape', '--data-root', str(root),
              '--limit', str(args.limit)], '7/7 拼训练 tape')
    # A limited run names its file tape-limit{N}.json; a complete phrase rebuild
    # deletes the fixed-grid directory. Look for whichever one actually exists.
    tape = find_tape(root, args.limit)
    if tape is None:
        raise SystemExit(f'tape 缺失：{root}/full-database-v1 下没有 native-v2-tape(-phrase)/tape*.json')
    manifest = json.loads(tape.read_text())
    if not manifest.get('complete') or manifest.get('failures') or manifest.get('missing_charts'):
        raise SystemExit('tape 不完整或有失败/缺失项，看上面的输出')
    if not manifest.get('charts'):
        raise SystemExit('tape 的 charts 为空，拒绝判通过')
    skipped = manifest.get('skipped') or []
    if skipped:
        print(f'\n有 {len(skipped)} 首没切成，前 3 条：')
        for item in skipped[:3]:
            print(json.dumps(item, ensure_ascii=False))
        raise SystemExit('tape 有跳过的谱面，修完再跑')
    print(f'\n全链路通过：{tape}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
