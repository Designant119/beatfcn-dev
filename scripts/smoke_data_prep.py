"""真机自检：数据准备链路缺什么，一条命令说清楚。

在同学的 GPU 机器上跑：
    python -m scripts.smoke_data_prep --data-root /data

只读检查，不下载、不训练、不写数据。
"""
import argparse
import importlib.util
import shutil
import sys
from pathlib import Path


def check(label, ok, detail='', hint=''):
    if ok:
        text = f'：{detail}' if detail else ''
    else:
        text = f'：{hint or detail}' if (hint or detail) else ''
    print(f'[{"ok" if ok else "缺"}] {label}{text}')
    return bool(ok)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', default='/data')
    args = parser.parse_args()
    root = Path(args.data_root)
    good = True

    good &= check('python', True, sys.version.split()[0])
    good &= check('ffmpeg', shutil.which('ffmpeg') is not None, hint='装 ffmpeg')
    for name in ('requests', 'numpy', 'torch', 'huggingface_hub'):
        good &= check(name, importlib.util.find_spec(name) is not None, hint=f'pip install {name}')
    try:
        import torch
        available = torch.cuda.is_available()
        good &= check('CUDA', available, detail=torch.cuda.get_device_name(0) if available else '',
                      hint='extract 需要显卡')
    except Exception as exc:  # noqa: BLE001 - 任何导入失败都要报出来
        good &= check('CUDA', False, hint=repr(exc))

    good &= check('数据根', root.is_dir(), detail=str(root), hint='建目录或换 --data-root')
    good &= check('phira 清单',
                  (root / 'phira_all_charts.jsonl').is_file() or Path('phira_all_charts.jsonl').is_file(),
                  hint='ingest 需要 phira_all_charts.jsonl')
    good &= check('mel10 缓存', (root / 'mel10').is_dir(), hint='先跑 ingest')
    good &= check('raw 音频', (root / 'raw').is_dir(), hint='先跑 ingest')
    good &= check('MERT 权重', (root / 'full-database-v1' / 'mert2-checkpoint').is_dir(),
                  hint='先跑 prepare --stage checkpoint')
    # The phrase tape is what training eats; the fixed-grid one is only its source
    # and is deleted after a complete rebuild, so never require it.
    base = root / 'full-database-v1' / 'native-v2-tape'
    tapes = sorted((root / 'full-database-v1' / 'native-v2-tape-phrase').glob('tape*.json')) \
        + sorted(base.glob('tape*.json'))
    good &= check('native tape', bool(tapes), detail=', '.join(t.name for t in tapes),
                  hint='先跑 tape')
    good &= check('MERT 特征', (root / 'full-database-v1' / 'mert-graph-diagnostic-v2' / 'features').is_dir(),
                  hint='先跑 extract')

    print()
    print('全部就绪，可以跑训练。' if good else '上面标“缺”的先补齐。')
    return 0 if good else 1


if __name__ == '__main__':
    raise SystemExit(main())
