"""Local data preparation entry point.

Subcommands:
    ingest    download + parse the osu/phira corpus under --data-root
    jobs      build the extract job contract from manifest/charts.jsonl
    extract   run MERT layers 12/23 over a prepared job contract
    prepare   build targets / verify raw content / verify mel / fetch checkpoint
    tape      build the full-database native training tape
    draft     extract features for one new song (draft_song --extract-only)

Examples:
    python -m scripts.data_prep ingest --data-root /data
    python -m scripts.data_prep extract --data-root /data --contract jobs.json
    python -m scripts.data_prep prepare --data-root /data --stage targets --contract plan.json
    python -m scripts.data_prep tape --data-root /data
    python -m scripts.data_prep draft --audio song.mp3 --features-dir /data/out/feat
"""
import argparse
import json
import sys
import time
from pathlib import Path


def _write(path, value):
    text = json.dumps(value, ensure_ascii=False, indent=1)
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(text + '\n', encoding='utf-8')
        print(f'written {path}')
    else:
        print(text)


def _run_ingest(args):
    from beatfcn.data_prep import ingest
    return ingest.run(data_root=args.data_root, osu_shards=args.osu_shards,
                      phira_limit=args.phira_limit, out=args.out, workers=args.workers,
                      clock_mode=args.clock_mode)


def _run_extract(args):
    import torch
    from beatfcn.data_prep import extract
    if args.device != 'cpu' and not torch.cuda.is_available():
        raise SystemExit('extract needs CUDA: no GPU visible. The GPU monitor stops a CPU run immediately; '
                         'use a CUDA machine for the full database.')
    contract = json.loads(Path(args.contract).read_text(encoding='utf-8'))
    return extract.encode(contract, data_root=args.data_root, checkpoint=args.checkpoint,
                          device=args.device, cpu_workers=args.cpu_workers,
                          temporary_root=args.temporary_root)


def _run_prepare(args):
    from beatfcn.data_prep import prepare
    prepare.set_root(args.data_root)
    contract_json = Path(args.contract).read_text(encoding='utf-8')
    run_id = args.run_id or f'local-{int(time.time())}'
    stages = {'targets': prepare.prepare_targets, 'raw': prepare.verify_raw,
              'mel': prepare.verify_mel, 'checkpoint': prepare.download_checkpoint}
    return stages[args.stage](run_id, contract_json)


def _run_jobs(args):
    from collections import defaultdict
    from beatfcn.data_prep.tape import manifest_row_admitted
    rows = [json.loads(line) for line in Path(args.manifest).read_text(encoding='utf-8').splitlines()
            if line.strip()]
    grouped = defaultdict(list)
    for row in rows:
        if not manifest_row_admitted(row):
            continue
        grouped[row['audio_sha256']].append(row)
    jobs, missing = [], []
    for audio, values in sorted(grouped.items()):
        representative = values[0]
        candidates = []
        if representative['source'] == 'osu':
            candidates.append(dict(kind='audio',
                path=f"raw/osu/audio/{audio}.{representative['audio_ext']}"))
        else:
            for native in sorted({row['native_id'] for row in values if row['source'] == 'phira'}):
                candidates.append(dict(kind='zip', path=f"raw/phira/zips/{native}.zip"))
        mel_path = Path(args.data_root) / 'mel10' / (audio + '.json')
        if not mel_path.is_file():
            missing.append(dict(audio_sha256=audio, reason='mel_receipt_missing'))
            continue
        jobs.append(dict(audio_sha256=audio, split=representative.get('split'),
            source=representative['source'], audio_sec=representative.get('audio_sec'),
            expected_mel_frames=json.loads(mel_path.read_text())['frames'],
            candidates=candidates))
    contract = dict(run_id=args.run_id or f'local-{int(time.time())}',
                    output_root=args.output_root, jobs=jobs)
    out = args.out or str(Path(args.data_root) / 'full-database-v1' / 'mert-jobs.json')
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(contract, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(f'jobs {len(jobs)} -> {out}  missing {len(missing)}')
    return dict(output=out, jobs=len(jobs), missing=missing)


def _run_tape(args):
    from beatfcn.data_prep import tape
    result = tape.build(data_root=args.data_root, targets_root=args.targets_root,
                        features_root=args.features_root, output=args.output,
                        workers=args.workers, limit=args.limit,
                        phrase_bounds=args.phrase_bounds, keep_base=args.keep_base,
                        core_us=args.core_us)
    if result.get('returncode'):
        raise SystemExit(result['returncode'])
    return result


def _run_draft(args):
    from beatfcn.data_prep import draft
    result = draft.extract(args.audio, args.features_dir, data_root=args.data_root,
                           checkpoint=args.checkpoint, device=args.device,
                           out_dir=args.out_dir, extra=args.extra, timeout=args.timeout)
    if result.get('returncode'):
        raise SystemExit(result['returncode'])
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description='Local data preparation')
    sub = parser.add_subparsers(dest='command', required=True)

    p = sub.add_parser('ingest', help='download and parse the corpus')
    p.add_argument('--clock-mode', choices=('original', 'acoustic'), default='original',
                   help='Original chart timing by default. Acoustic research mode can shift or quarantine charts.')
    p.add_argument('--data-root', default='/data')
    p.add_argument('--osu-shards', default='', help='comma list, empty means all 205')
    p.add_argument('--phira-limit', type=int, default=0)
    p.add_argument('--out', default=None)
    p.add_argument('--workers', type=int, default=4)
    p.set_defaults(func=_run_ingest)

    p = sub.add_parser('extract', help='extract MERT features for a job contract')
    p.add_argument('--data-root', default='/data')
    p.add_argument('--contract', required=True, help='JSON file with output_root and jobs')
    p.add_argument('--checkpoint', default=None)
    p.add_argument('--device', default='cuda')
    p.add_argument('--cpu-workers', type=int, default=8)
    p.add_argument('--temporary-root', default=None,
                   help='audio decode cache (default <data-root>/work/audio-cache; /tmp can fill up)')
    p.add_argument('--out', default=None)
    p.set_defaults(func=_run_extract)

    p = sub.add_parser('prepare', help='targets / raw / mel / checkpoint stages')
    p.add_argument('--data-root', default='/data')
    p.add_argument('--stage', required=True, choices=['targets', 'raw', 'mel', 'checkpoint'])
    p.add_argument('--contract', required=True)
    p.add_argument('--run-id', default=None)
    p.add_argument('--out', default=None)
    p.set_defaults(func=_run_prepare)

    p = sub.add_parser('jobs', help='build the extract job contract from a parsed manifest')
    p.add_argument('--data-root', default='/data')
    p.add_argument('--manifest', required=True, help='manifest/charts.jsonl from ingest')
    p.add_argument('--output-root', default='full-database-v1/mert-graph-diagnostic-v2')
    p.add_argument('--run-id', default=None)
    p.add_argument('--out', default=None, help='contract output path (default <data-root>/full-database-v1/mert-jobs.json)')
    p.set_defaults(func=_run_jobs)

    p = sub.add_parser('tape', help='build the native training tape')
    p.add_argument('--data-root', default='/data')
    p.add_argument('--targets-root', default=None)
    p.add_argument('--features-root', default=None)
    p.add_argument('--output', default=None)
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--phrase-bounds', choices=('mert', 'none'), default='mert',
                   help='按 MERT 乐段切（默认），或 none 只留固定网格')
    p.add_argument('--keep-base', action='store_true', help='乐段版建成后保留固定网格那份')
    p.add_argument('--core-us', type=int, default=0,
                   help='单个请求的硬上限（微秒）；0=不额外压，固定 8 秒窗口传 8000000')
    p.add_argument('--out', default=None)
    p.set_defaults(func=_run_tape)

    p = sub.add_parser('draft', help='extract features for one new song')
    p.add_argument('--audio', required=True)
    p.add_argument('--features-dir', required=True)
    p.add_argument('--data-root', default='/data')
    p.add_argument('--checkpoint', default=None)
    p.add_argument('--device', default='cuda')
    p.add_argument('--out-dir', default=None)
    p.add_argument('--timeout', type=int, default=1700,
                   help='kill the extraction process group after this many seconds')
    p.add_argument('--extra', nargs=argparse.REMAINDER, default=None,
                   help='extra flags forwarded to draft_song')
    p.add_argument('--out', default=None)
    p.set_defaults(func=_run_draft)

    args = parser.parse_args(argv)
    result = args.func(args)
    if args.command not in ('ingest', 'jobs'):
        _write(args.out, result)
    return 0


if __name__ == '__main__':
    sys.exit(main())
