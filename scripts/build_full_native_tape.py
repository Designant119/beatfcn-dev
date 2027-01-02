"""Build a native-v1 / same-onset-keep4 tape directly from full-database receipts.

The full database already stores filtered.npy and receipts per chart; this avoids
re-reading canonical archives.  Output target/token files are written beside the
tape and referenced by portable paths relative to the tape directory (legacy
absolute paths remain readable by the panels). Charts are built in parallel and
resume from verified per-chart sidecars; a --limit smoke writes tape-limitN.json
and never overwrites the full tape.json.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from beatfcn.audio.mert2 import SR
from beatfcn.data_prep.tape import manifest_row_admitted
from beatfcn.events.canonical import Event, LaneLoc, LineLoc, TYPES, build_model_view
from beatfcn.train.data import validate_target_clock
from beatfcn.train.same_onset_filter import RULE, cap_same_onset_mask
from scripts.prepare_local_request_tape import requests_for_chart

NAMES = {index: name for index, name in enumerate(TYPES)}
BUILD_CONTRACT_VERSION = 3


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


REQUEST_CODE_SHA = sha(Path(__file__).with_name('prepare_local_request_tape.py'))


def source_signature(folder, receipt, *, features_receipt_sha256, request_core_us):
    """Identity of everything a chart's requests were derived from.

    Sidecars only validated the output files they wrote themselves; after a
    smoke->full rerun the target receipt can change split/shift (or point to a
    different canonical) while old outputs still hash fine. Also bind to the
    features receipt (duration source), current rule id, request builder and
    the effective core cap: the same output directory reused with --core-us
    8000000 vs 96000000 must never silently serve old 8 s request chunks.
    """
    receipt_rule = receipt.get('rule')
    if receipt_rule != RULE:
        rule_id = receipt_rule.get('id') if isinstance(receipt_rule, dict) else receipt_rule
        raise ValueError('target receipt was built with filtering rule %r, expected %r; '
                         'rebuild targets with the current rule before building a tape'
                         % (rule_id, RULE['id']))
    filtered = Path(folder) / 'filtered.npy'
    actual = sha(filtered)
    recorded = (receipt.get('files') or {}).get('filtered.npy', {}).get('sha256')
    if not recorded:
        raise ValueError('target receipt lacks a filtered.npy sha256; refusing to trust it')
    if recorded != actual:
        raise ValueError('filtered.npy changed from its source receipt')
    return dict(build_contract=BUILD_CONTRACT_VERSION,
        canonical_sha256=receipt.get('canonical_sha256'),
        split=receipt.get('split'), rule=receipt.get('rule'),
        rule_id=RULE['id'], request_code_sha256=REQUEST_CODE_SHA,
        request_core_us=int(request_core_us),
        features_receipt_sha256=features_receipt_sha256,
        model_shift_us=receipt.get('statistics', {}).get('model_shift_us'),
        filtered_sha256=actual)


def chart_events(path, mode):
    values = np.load(path, allow_pickle=False)
    if values.ndim != 2 or values.shape[1] != 4:
        raise ValueError('filtered target must be [N,4]')
    if len(values):
        removed, overflow = cap_same_onset_mask(values[:, 0], values[:, 2],
            max_events=RULE['max_events_per_onset'])
        if removed.any():
            raise ValueError('filtered target violates same-onset keep4 rule: '
                             f'{int(removed.sum())} objects removed at {len(overflow)} overfull onsets')
    return [Event(f'e{index}', int(onset), int(end), NAMES[int(kind)],
                  LineLoc('rhythm', 'above', 0.) if mode != 'mania_4k' else LaneLoc(int(lane)))
            for index, (onset, end, kind, lane) in enumerate(values)]


def duration_us(features_root, audio):
    receipt = json.loads((Path(features_root)/audio/'receipt.json').read_text())
    return int(receipt['metadata']['real_samples']) * 1_000_000 // SR


def build_chart(job):
    """Heavy per-chart work; resumable through a sidecar written last."""
    folder, receipt, features_root, output = job
    chart_id, audio, mode = receipt['chart_id'], receipt['audio_sha256'], receipt['mode']
    stem = chart_id.replace(':', '-')
    tp, kp = Path(output)/f'{stem}-targets.npz', Path(output)/f'{stem}-tokens.npy'
    sidecar = Path(output)/f'{stem}-chart.json'
    try:
        import os
        from beatfcn.model import features as FE
        request_core_us = int(os.environ.get('BEATFCN_CORE_US') or 0) or FE.MAX_CORE_US
        features_receipt = Path(features_root)/audio/'receipt.json'
        signature = source_signature(folder, receipt,
            features_receipt_sha256=sha(features_receipt), request_core_us=request_core_us)
        if sidecar.is_file() and tp.is_file() and kp.is_file():
            chart = json.loads(sidecar.read_text())
            chart['component'] = chart.get('component') or f'a:{audio}'
            if (chart.get('source_signature') == signature
                    and chart.get('target_sha256') == sha(tp) and chart.get('token_sha256') == sha(kp)):
                # Sidecars written before contract v3 stored host-absolute paths;
                # return portable relative names even without rewriting the sidecar.
                chart['target_path'], chart['token_path'] = tp.name, kp.name
                return chart
        raw = chart_events(Path(folder)/'filtered.npy', mode)
        # Same millisecond model view and lossless rule as the 580-chart tape
        # (scripts/prepare_native_training_tape.py): quantize, reject collisions.
        view = build_model_view(mode, (), tuple(raw))
        events = tuple(e for g in view.target_groups for e in g.events)
        if view.quarantine or len(events) != len(raw):
            raise ValueError('Native model view is not lossless under the event codec: '
                             + ','.join(sorted({i.code for i in view.quarantine})))
        duration = duration_us(features_root, audio)
        rows, tokens, targets = requests_for_chart(events, mode, duration, receipt['split'],
                                                   core_us=request_core_us)
        np.savez(tp, **targets)
        np.save(kp, tokens, allow_pickle=False)
        chart = dict(chart_id=chart_id, component=receipt.get('component') or f'a:{audio}',
            split=receipt['split'], mode=mode, stratum=receipt.get('stratum'),
            audio_sha256=audio, canonical_sha256=receipt['canonical_sha256'],
            model_rhythm_sha256=receipt.get('model_rhythm_sha256'),
            duration_us=duration, target_path=tp.name, token_path=kp.name,
            target_sha256=sha(tp), token_sha256=sha(kp),
            source_signature=signature, requests=rows)
        temporary = sidecar.with_suffix('.tmp')
        temporary.write_text(json.dumps(chart, ensure_ascii=False))
        temporary.replace(sidecar)
        return chart
    except Exception as exc:
        return dict(failure=True, folder=str(folder), chart_id=chart_id,
                    reason=f'{type(exc).__name__}: {exc}')


def main():
    from concurrent.futures import ProcessPoolExecutor
    import os
    import time
    parser = argparse.ArgumentParser()
    parser.add_argument('--targets-root', required=True)
    parser.add_argument('--features-root', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--workers', type=int, default=os.cpu_count() or 1)
    parser.add_argument('--io-threads', type=int, default=32)
    parser.add_argument('--manifest', default=None,
                        help='current manifest/charts.jsonl; rejects stale target receipts from old manifests')
    parser.add_argument('--canonical-root', default=None,
                        help='canon/ root used to verify each target receipt canonical_sha256 against the current file')
    args = parser.parse_args()
    root = Path(args.targets_root).expanduser().resolve()
    features_root = Path(args.features_root).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    jobs, seen, splits, skipped, stale_targets, failures = [], set(), {}, [], [], []
    if not root.is_dir():
        raise SystemExit(f'targets 目录不存在：{root}（先跑 prepare --stage targets）')
    manifest_rows = None
    admitted_ids = None
    if args.manifest:
        manifest_path = Path(args.manifest).expanduser().resolve()
        if not manifest_path.is_file():
            raise SystemExit(f'manifest 不存在：{manifest_path}（先跑 ingest）')
        manifest_rows = {}
        for line in manifest_path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get('status') == 'parsed':
                if row['chart_id'] in manifest_rows:
                    raise SystemExit('manifest contains duplicate chart_id: ' + row['chart_id'])
                manifest_rows[row['chart_id']] = row
        admitted_ids = {chart_id for chart_id, row in manifest_rows.items()
                        if manifest_row_admitted(row)}
    canonical_root = Path(args.canonical_root).expanduser().resolve() if args.canonical_root else None
    if manifest_rows is not None and canonical_root is None:
        inferred = Path(args.manifest).expanduser().resolve().parent.parent / 'canon'
        if inferred.is_dir():
            canonical_root = inferred
        else:
            raise SystemExit('--manifest 需要同时提供 --canonical-root（也未能从 manifest 推导出 canon/ 目录）')
    elif canonical_root is not None and manifest_rows is None:
        raise SystemExit('--canonical-root 必须与 --manifest 一起使用')
    folders = sorted(root.iterdir())

    def read_receipt(folder):
        # Network-volume metadata reads dominate; done concurrently, decided serially.
        try:
            if not (folder/'filtered.npy').is_file():
                return folder, None, None, None
            receipt = json.loads((folder/'receipt.json').read_text())
        except FileNotFoundError:
            return folder, None, None, None
        except Exception as exc:
            return folder, None, f'{type(exc).__name__}: {exc}', None
        if manifest_rows is not None:
            row = manifest_rows.get(receipt.get('chart_id'))
            if row is None:
                return folder, None, None, dict(reason='stale_not_in_manifest',
                    chart_id=receipt.get('chart_id'))
            if receipt.get('chart_id') not in admitted_ids:
                return folder, None, None, dict(reason='not_admitted',
                    chart_id=receipt.get('chart_id'))
            if (receipt.get('split') != row.get('split')
                    or receipt.get('audio_sha256') != row.get('audio_sha256')):
                return folder, None, None, dict(reason='stale_manifest_mismatch',
                    chart_id=receipt.get('chart_id'))
            if canonical_root is not None:
                try:
                    source, native = str(receipt['chart_id']).split(':', 1)
                    canonical = canonical_root / source / (native + '.json')
                    if not canonical.is_file():
                        return folder, None, None, dict(reason='stale_canonical_missing',
                            chart_id=receipt.get('chart_id'))
                    if receipt.get('canonical_sha256') != sha(canonical):
                        return folder, None, None, dict(reason='stale_canonical_sha',
                            chart_id=receipt.get('chart_id'))
                except Exception as exc:
                    return folder, None, None, dict(
                        reason=f'stale_canonical_error:{type(exc).__name__}: {exc}',
                        chart_id=receipt.get('chart_id'))
            # Validate before de-duplication and before a cached sidecar can be reused.
            try:
                validate_target_clock(row, receipt)
            except ValueError as exc:
                return folder, None, str(exc), None
        return folder, receipt, None, None

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=args.io_threads) as io:
        receipts = list(io.map(read_receipt, folders))
    print(json.dumps(dict(phase='receipts', folders=len(folders),
                          readable=sum(r is not None for _, r, _, _ in receipts))), flush=True)
    # Cheap serial decisions: identity, de-duplication and audio-level split checks.
    valid_receipt_ids = set()
    for folder, receipt, error, stale in receipts:
        if error:
            failures.append(dict(folder=str(folder), reason=error, stage='receipt'))
            continue
        if stale:
            stale_targets.append(dict(folder=str(folder), **stale))
            continue
        if receipt is None:
            continue
        chart_id, audio = receipt['chart_id'], receipt['audio_sha256']
        if chart_id in seen:
            continue
        seen.add(chart_id)
        valid_receipt_ids.add(chart_id)
        if audio in splits and splits[audio] != receipt['split']:
            skipped.append(dict(chart_id=chart_id, reason='audio_cross_split'))
            continue
        splits[audio] = receipt['split']
        jobs.append((str(folder), receipt, str(features_root), str(output)))
        if args.limit and len(jobs) >= args.limit:
            break
    missing_charts = []
    if manifest_rows is not None:
        if not admitted_ids:
            failures.append(dict(reason='no_admitted_charts'))
        if not args.limit:
            missing_charts = [dict(chart_id=chart_id, reason='no_valid_target_receipt')
                              for chart_id in sorted(admitted_ids - valid_receipt_ids)]
            failures.extend(missing_charts)
    if args.limit and len(jobs) < args.limit:
        failures.append(dict(reason='limit_not_met', requested=args.limit, selected=len(jobs)))
    started, charts = time.monotonic(), []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, result in enumerate(pool.map(build_chart, jobs, chunksize=8)):
            if result.get('failure'):
                failures.append(result)
            else:
                charts.append(result)
            if index % 500 == 0:
                print(json.dumps(dict(done=index+1, of=len(jobs), charts=len(charts),
                    skipped=len(skipped), failures=len(failures),
                    elapsed_s=round(time.monotonic()-started, 1))), flush=True)
    charts.sort(key=lambda c: c['chart_id'])
    tape = dict(complete=not failures and not skipped, failures=failures,
        missing_charts=missing_charts, skipped=skipped,
        stale_targets=stale_targets,
        clock_contract='native-v1', drag_policy_id=RULE['id'],
        source_tape_sha256=None, canonical_receipt_sha256=None,
        charts=charts, removals=[], limit=args.limit or None,
        summary={f'{m}/{s}': n for (m, s), n in sorted(Counter((c['mode'], c['split']) for c in charts).items())})
    name = 'tape.json' if not args.limit else f'tape-limit{args.limit}.json'
    temporary = output/(name+'.tmp')
    temporary.write_text(json.dumps(tape, ensure_ascii=False, indent=1)+'\n')
    temporary.replace(output/name)
    print(json.dumps(dict(charts=len(charts), requests=sum(len(c['requests']) for c in charts),
        skipped=len(skipped), stale=len(stale_targets), missing=len(missing_charts),
        failures=len(failures), complete=tape['complete'], output=str(output/name)),
        ensure_ascii=False))
    if not tape['complete']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
