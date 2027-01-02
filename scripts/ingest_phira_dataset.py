"""把 Phira 谱面 zip 目录建成 full database（canon + targets/*.npy + receipt）。

就是 phira_zip_row() -> prepare_chart() 这条链的批量封装，网页 04 页的
「建数据集」按钮最终调这个。zip 一律只读，产物全写到 --out 下。

  python -m scripts.ingest_phira_dataset --zips /data/phira_charts \
      --meta phira_charts_meta.json --out /data/phira_db

断点续跑：receipt 已存在的谱面会被 prepare_chart 自己校验通过后跳过。
"""
import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_meta(path):
    raw = Path(path).read_text(encoding='utf-8').strip()
    try:
        obj = json.loads(raw)
        rows = obj if isinstance(obj, list) else (obj.get('results') or obj.get('charts') or [obj])
    except json.JSONDecodeError:
        rows = [json.loads(x) for x in raw.splitlines() if x.strip()]
    return {str(r['id']): r for r in rows if isinstance(r, dict) and r.get('id') is not None}


def split_for(audio_sha256):
    """按音频指纹切 train/val（80/20）。同一音频永远落同一边，避免同曲跨集泄漏。

    meta 和 zip 里都没有 split 字段，过去的 receipt 因此是 None，采样器一条训练样本都挑不出来。
    """
    import hashlib
    if not audio_sha256:
        return 'train'
    h = int(hashlib.sha256(str(audio_sha256).encode()).hexdigest()[:8], 16)
    return 'val' if h % 5 == 0 else 'train'


def zip_id(path, known=None):
    """从 zip 名里取 Phira 谱面 id。

    真实语料长这样：`10057_Endless Summer (LUM!X Remix)_14.zip`、`1000_アイドル_AT Lv.15.zip`，
    id 在开头、难度 level 在尾巴。旧版「取最后一串数字」会把末尾的 level（1~20）当成 id，
    于是整包被记成 `no_meta` 丢掉。现在两头候选都留着，有 meta 就按 meta 认，
    没有 meta 才按头段优先的顺序退。
    """
    stem = Path(path).stem
    head = stem.split('_', 1)[0]
    tail = stem.rsplit('_', 1)[-1]
    cands = [c for c in (head, tail) if c.isdigit()]
    if known is not None:
        for c in cands:
            if str(c) in known:
                return c
    return cands[0] if cands else None


def validate_target_values(values, mode, duration_us):
    """Validate an already materialized [N,4] target array against the tape contract."""
    import numpy as np
    from beatfcn.train.same_onset_filter import RULE, cap_same_onset_mask
    if values.ndim != 2 or values.shape[1] != 4:
        return 'filtered target shape %r != [N,4]' % (list(values.shape),)
    if len(values):
        try:
            removed, overflow = cap_same_onset_mask(values[:, 0], values[:, 2],
                max_events=RULE['max_events_per_onset'])
        except ValueError as exc:
            return 'same-onset keep4 contract error: %s' % exc
        if removed.any():
            return ('target violates same-onset keep4 rule: %d objects removed at %d overfull onsets'
                    % (int(removed.sum()), len(overflow)))
        if values[:, 0].min() < 0 or values[:, 0].max() >= duration_us or values[:, 1].max() > duration_us:
            return ('target event outside audio clock (duration_us=%d, max_onset=%d, max_end=%d)'
                    % (duration_us, int(values[:, 0].max()), int(values[:, 1].max())))
    from beatfcn.events.canonical import Event, LaneLoc, LineLoc, TYPES, build_model_view
    names = {i: name for i, name in enumerate(TYPES)}
    try:
        raw = tuple(Event(f'e{index}', int(on), int(end), names[int(kind)],
                          LineLoc('rhythm', 'above', 0.) if mode != 'mania_4k' else LaneLoc(int(lane)))
                    for index, (on, end, kind, lane) in enumerate(values))
        view = build_model_view(mode, (), raw)
    except Exception as exc:                         # noqa: BLE001
        return 'model view error: %s: %s' % (type(exc).__name__, exc)
    if view.quarantine:
        return 'model_view_quarantine: ' + ','.join(sorted({i.code for i in view.quarantine}))
    merged = tuple(e for group in view.target_groups for e in group.events)
    if len(merged) != len(raw):
        return 'model_view_lost_events: %d -> %d' % (len(raw), len(merged))
    return None


def validate_receipt_for_tape(folder, receipt, document):
    """按 build_full_native_tape 的真实门槛预检这条谱面，返回 None 或拒绝原因。

    本地建库脚本原先只看 prepare_chart 是否成功，把 validation_quarantine
    （目标事件越过音频末尾、量化后重音符/事件冲突等）全放进了 manifest；
    这类谱面会在 PTA 建 tape 时变成 failures 让整份 tape incomplete。
    """
    import numpy as np
    mode = receipt.get('mode') or document.get('mode')
    if mode not in ('phira', 'mania_4k'):
        return 'unknown mode %r' % (mode,)
    audio_sec = document.get('audio_sec')
    if not isinstance(audio_sec, (int, float)) or audio_sec <= 0:
        return 'missing positive audio_sec'
    duration_us = int(round(float(audio_sec) * 1_000_000))
    from beatfcn.model.full_event_codec import EventVocabulary
    max_vocab_us = int(EventVocabulary().max_duration_ms) * 1000
    if duration_us > max_vocab_us:
        return ('audio duration %.3fs exceeds event vocabulary %.1fs'
                % (float(audio_sec), max_vocab_us / 1_000_000))
    from beatfcn.train.same_onset_filter import RULE, cap_same_onset_mask
    if receipt.get('rule') != RULE:
        rule_id = receipt.get('rule')
        if isinstance(rule_id, dict):
            rule_id = rule_id.get('id')
        return ('target receipt was built with filtering rule %r, expected %r'
                % (rule_id, RULE['id']))
    folder = Path(folder)
    files = receipt.get('files')
    expected_files = {'native.npy', 'filtered.npy', 'removed.npy'}
    if not isinstance(files, dict) or set(files) != expected_files:
        return 'target receipt file closure differs from %s' % sorted(expected_files)
    for name in sorted(expected_files):
        info = files.get(name)
        path = folder / name
        if (not isinstance(info, dict) or not path.is_file()
                or path.stat().st_size != info.get('bytes')
                or hashlib.sha256(path.read_bytes()).hexdigest() != info.get('sha256')):
            return 'target receipt file hash/closure mismatch: ' + name
    target = folder / 'filtered.npy'
    if not target.is_file():
        return 'filtered target missing'
    try:
        values = np.load(target, allow_pickle=False)
    except Exception as exc:                         # noqa: BLE001
        return 'filtered target unreadable: %s: %s' % (type(exc).__name__, exc)
    return validate_target_values(values, mode, duration_us)


def write_manifest_from_db(out, *, clock_mode='original', rebake=True):
    """Rebuild the manifest from verified receipts, preserving splits.

    Original mode never rewrites targets. A different target clock is a database
    mismatch and must abort before replacing the manifest. Acoustic research
    explicitly opts into diagnostic admission and optional target rebaking.
    """
    from beatfcn.ingest.clock import check_clock_mode
    from beatfcn.ingest.pipeline import apply_offset_decisions
    from beatfcn.train.data import model_shift_us, validate_target_clock
    from beatfcn.train.full_database import event_arrays, prepare_chart

    check_clock_mode(clock_mode)
    out = Path(out)
    targets = out / 'targets'
    raw_rows, skipped = [], []
    for receipt_path in sorted(targets.glob('*/receipt.json')):
        try:
            receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
        except Exception as exc:                     # noqa: BLE001
            skipped.append({'receipt': str(receipt_path), 'why': f'{type(exc).__name__}: {exc}'})
            continue
        chart_id = receipt.get('chart_id')
        if not chart_id or ':' not in str(chart_id):
            skipped.append({'receipt': str(receipt_path), 'why': 'missing chart_id'})
            continue
        source, native = str(chart_id).split(':', 1)
        canonical = out / 'canon' / source / (native + '.json')
        if not canonical.is_file():
            skipped.append({'receipt': str(receipt_path), 'why': 'canonical missing'})
            continue
        canon_sha = hashlib.sha256(canonical.read_bytes()).hexdigest()
        if receipt.get('canonical_sha256') != canon_sha:
            skipped.append({'receipt': str(receipt_path), 'why': 'canonical sha mismatch'})
            continue
        try:
            document = json.loads(canonical.read_text(encoding='utf-8'))
        except Exception as exc:                     # noqa: BLE001
            skipped.append({'receipt': str(receipt_path), 'why': f'{type(exc).__name__}: {exc}'})
            continue
        if chart_id in {r['chart_id'] for r in raw_rows}:
            raise ValueError('duplicate target receipt for chart_id: ' + str(chart_id))
        audio = receipt.get('audio_sha256') or document.get('audio_sha256')
        split = receipt.get('split') or document.get('split') or split_for(audio)
        raw_rows.append(dict(
            chart_id=chart_id, source=source, native_id=native, status='parsed',
            kept=True, quarantine_reasons=[], split=split, audio_sha256=audio,
            canonical_sha256=canon_sha, mode=document.get('mode') or receipt.get('mode'),
            title=document.get('title') or '', artist=document.get('artist') or '',
            audio_sec=document.get('audio_sec'), codec=document.get('codec'),
            audio_ext=document.get('audio_ext'),
            _document=document, _receipt=receipt, _folder=receipt_path.parent,
            _canonical=canonical, _canon_sha=canon_sha))

    if clock_mode == 'acoustic':
        for row in raw_rows:
            row.update(p0_quarantine=[], validation_quarantine=[],
                       offset=(row['_document'].get('diagnostics') or {}).get('offset'))
        apply_offset_decisions(raw_rows)

    manifest_rows, rebaked = [], 0
    for row in raw_rows:
        document, receipt, folder = row.pop('_document'), row.pop('_receipt'), row.pop('_folder')
        canonical, canon_sha = row.pop('_canonical'), row.pop('_canon_sha')
        if clock_mode == 'original':
            validate_target_clock(row, receipt)
        problem = validate_receipt_for_tape(folder, receipt, document)
        if problem:
            skipped.append({'receipt': str(folder / 'receipt.json'), 'chart_id': row['chart_id'],
                            'why': problem})
            continue
        if clock_mode == 'acoustic' and row['kept'] and rebake:
            expected_shift = model_shift_us(row, True)
            stats = receipt.get('statistics')
            old_shift = (stats or {}).get('model_shift_us', 0)
            clock_verified = bool((stats or {}).get('clock_verified'))
            needs_clock_receipt = isinstance(stats, dict) and not clock_verified
            if old_shift != expected_shift or needs_clock_receipt:
                # 先在内存里验一遍按新偏移落盘的数组，避免把会越界的 target 写坏再丢弃。
                _raw, clean, _removed, _stats = event_arrays(document, row)
                duration_us = int(round(float(document['audio_sec']) * 1_000_000))
                shifted_problem = validate_target_values(clean, document.get('mode') or receipt.get('mode'), duration_us)
                if shifted_problem:
                    skipped.append({'receipt': str(folder / 'receipt.json'), 'chart_id': row['chart_id'],
                                    'why': 'after_offset: ' + shifted_problem})
                    continue
                receipt = prepare_chart(row, canonical, out, canonical_sha256=canon_sha)
                rebaked += 1
                problem = validate_receipt_for_tape(folder, receipt, document)
                if problem:
                    skipped.append({'receipt': str(folder / 'receipt.json'), 'chart_id': row['chart_id'],
                                    'why': 'rebaked: ' + problem})
                    continue
            row['audio_sha256'] = receipt.get('audio_sha256') or row['audio_sha256']
        if clock_mode == 'acoustic' and row['kept']:
            validate_target_clock(row, receipt)
        # stale internal receipt object shouldn't leak into manifest; fields above already set.
        offset = row.get('offset')
        if isinstance(offset, dict):
            row['offset'] = {k: v for k, v in offset.items() if k != 'agree_counts'}
        manifest_rows.append(row)

    manifest_dir = out / 'manifest'
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest = manifest_dir / 'charts.jsonl'
    temporary = manifest.with_suffix('.jsonl.tmp')
    temporary.write_text(''.join(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n'
                                 for row in sorted(manifest_rows, key=lambda r: r['chart_id'])),
                         encoding='utf-8')
    temporary.replace(manifest)
    return dict(clock_mode=clock_mode, rows=len(manifest_rows), kept=sum(bool(r.get('kept')) for r in manifest_rows),
                quarantined=sum(bool(r.get('quarantined')) for r in manifest_rows),
                rebaked=rebaked, skipped=skipped, path=str(manifest))


def main(argv=None):
    from beatfcn.ingest.clock import CLOCK_MODES, clear_acoustic_fields
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--zips', help='谱面 zip 目录')
    ap.add_argument('--meta', default=str(ROOT / 'phira_charts_meta.json'), help='谱面元数据 json/jsonl')
    ap.add_argument('--out', required=True, help='full database 输出根（会建 canon/ 和 targets/）')
    ap.add_argument('--limit', type=int, default=0, help='只处理前 N 个（冒烟用）')
    ap.add_argument('--every', type=int, default=200, help='每处理多少个打一次进度')
    ap.add_argument('--manifest-only', action='store_true', help='只从已有的 canon/targets 回填 manifest，不重新解压 zip')
    ap.add_argument('--clock-mode', choices=CLOCK_MODES, default='original',
                    help='Original chart timing by default. Acoustic research mode can quarantine charts '
                         'and rewrite targets even with --manifest-only.')
    args = ap.parse_args(argv)
    if args.manifest_only:
        info = write_manifest_from_db(args.out, clock_mode=args.clock_mode)
        print(json.dumps({'manifest': info['path'], 'clock_mode': info['clock_mode'],
                          'rows': info['rows'], 'rebaked': info['rebaked'], 'skipped': info['skipped'][:10]},
                         ensure_ascii=False))
        return 0
    if not args.zips:
        ap.error('--zips is required unless --manifest-only is used')

    from beatfcn.ingest.pipeline import phira_zip_row
    from beatfcn.train.full_database import prepare_chart, digest

    zips_dir = Path(args.zips)
    out = Path(args.out)
    canon_dir = out / 'canon' / 'phira'
    canon_dir.mkdir(parents=True, exist_ok=True)
    meta = load_meta(args.meta)

    files = sorted(p for p in zips_dir.rglob('*.zip'))
    if args.limit:
        files = files[:args.limit]

    counts = Counter()
    failed = []
    started = time.time()
    tmpdir = tempfile.mkdtemp(prefix='ingest-')
    for i, zpath in enumerate(files, 1):
        pid = zip_id(zpath, meta)
        cand = meta.get(str(pid))
        if cand is None:
            counts['no_meta'] += 1
            failed.append({'zip': zpath.name, 'why': 'meta 里没有这个 id'})
            continue
        try:
            row = phira_zip_row(str(out), str(zpath), cand, tmpdir)
        except Exception as e:                    # noqa: BLE001
            counts['row_error'] += 1
            failed.append({'zip': zpath.name, 'why': f'{type(e).__name__}: {e}'[:200]})
            continue
        status = row.get('status')
        if status != 'parsed':
            counts[status or 'unknown'] += 1
            failed.append({'zip': zpath.name, 'why': status or 'unknown'})
            continue
        if args.clock_mode == 'original':
            clear_acoustic_fields(row)
        canon = canon_dir / f'{pid}.json'
        if not canon.is_file():
            counts['canon_missing'] += 1
            failed.append({'zip': zpath.name, 'why': 'canon 没写出来'})
            continue
        if not row.get('split'):
            try:
                audio = json.loads(canon.read_text(encoding='utf-8')).get('audio_sha256')
            except Exception:                     # noqa: BLE001
                audio = row.get('audio_sha256')
            row['split'] = split_for(audio)
        try:
            receipt = prepare_chart(row, canon, out, canonical_sha256=digest(canon),
                                    allow_clock_reset=args.clock_mode == 'acoustic')
        except Exception as e:                    # noqa: BLE001
            counts['target_error'] += 1
            failed.append({'zip': zpath.name, 'why': f'{type(e).__name__}: {e}'[:200]})
            continue
        counts['ok' if receipt.get('targets_prepared') else 'prepared_partial'] += 1
        if args.every and i % args.every == 0:
            el = time.time() - started
            print(f'[{i}/{len(files)}] ok={counts["ok"]} 失败={len(failed)} '
                  f'{i / max(el, 1e-9):.2f} 个/秒', flush=True)

    manifest = write_manifest_from_db(out, clock_mode=args.clock_mode)
    report = {'zips': len(files), 'elapsed_s': round(time.time() - started, 1),
              'counts': dict(counts), 'failed': failed[:200],
              'failed_total': len(failed), 'out': str(out), 'manifest': manifest}
    (out / 'ingest_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\n完成：{counts.get("ok", 0)} 个建好，{len(failed)} 个失败，'
          f'用时 {(time.time() - started) / 60:.1f} 分')
    print(f'报告：{out / "ingest_report.json"}')
    print(f'manifest：{manifest["path"]}（{manifest["rows"]} 行，跳过 {len(manifest["skipped"])}）')
    return 0 if not failed else 1


if __name__ == '__main__':
    sys.exit(main())
