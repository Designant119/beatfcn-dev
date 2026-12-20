"""Build the full-database native training tape without Modal.

The Modal app only wrapped ``scripts.build_full_native_tape`` in a CPU
container. Locally there is nothing to wrap: call the CLI with absolute paths.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


DUP_REASONS = {'duplicate_object', 'duplicate_object_in_source'}
OSU_APPROVED = (1, 2)


def manifest_row_admitted(row):
    """Mirror beatfcn.train.data.load_manifest(kept_only=True, select=True).

    Target materialization audits every parsed chart, but only admitted charts
    may enter a training tape. Keep the two predicates in lockstep with
    beatfcn/train/data.py.
    """
    if row.get('status') != 'parsed':
        return False
    audio_sec = row.get('audio_sec')
    if isinstance(audio_sec, (int, float)) and audio_sec > 0:
        from beatfcn.model.full_event_codec import EventVocabulary
        max_sec = int(EventVocabulary().max_duration_ms) * 1000 / 1_000_000
        if float(audio_sec) > max_sec:
            return False
    reasons = set(row.get('quarantine_reasons') or [])
    if not row.get('kept') and not (reasons and reasons <= DUP_REASONS):
        return False
    source = row.get('source')
    if source == 'phira':
        return True
    if source == 'osu':
        return int(row.get('approved') or 0) in OSU_APPROVED
    return False


def _resolve_path(value, repo):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (repo / path).resolve()


def validate_tape_manifest(manifest, label, *, require_limit_key=False):
    """Reject incomplete, skipped, or limited tapes before production training.

    Phrase tapes written before the ``limit`` field existed cannot prove they
    are not a smoke subset; require the explicit key for those.
    """
    if require_limit_key and 'limit' not in manifest:
        raise SystemExit('乐段版 tape 缺少 limit 字段（旧版产物），无法确认不是 smoke；'
                         '请重跑 data_prep tape：%s' % (label,))
    if not manifest.get('complete') or manifest.get('failures'):
        raise SystemExit('tape 不完整或有失败项：%s' % (label,))
    if manifest.get('skipped'):
        raise SystemExit('tape 有 skipped 谱面，先修好再训练：%s' % (label,))
    if manifest.get('limit'):
        raise SystemExit('tape 是限额 smoke（limit=%s），不能拿来跑生产全量：%s'
                         % (manifest['limit'], label))


def resolve_tape(path):
    """训练要用 MERT 乐段版 tape：硬切版只是重建的原料，完整重建成功后会被删掉。

    配置写硬切路径时优先用旁边的 -phrase/tape.json；直接写乐段路径也做同样
    的完整性与来源校验。乐段版不完整就报错，不退回硬切版。旧数据只有硬切
    版时才用原路径。
    """
    path = Path(path)
    phrase_suffix = '-phrase'
    if path.parent.name.endswith(phrase_suffix):
        base = path.parent.with_name(path.parent.name[:-len(phrase_suffix)]) / 'tape.json'
        return _validate_phrase_tape(path, base)
    phrase = path.parent.with_name(path.parent.name + phrase_suffix) / 'tape.json'
    if phrase.is_file():
        return _validate_phrase_tape(phrase, path)
    if not path.is_file():
        raise SystemExit('tape 不存在：%s（也没有乐段版 %s）' % (path, phrase))
    validate_tape_manifest(json.loads(path.read_text(encoding='utf-8')), path)
    return path


def _validate_phrase_tape(phrase, base):
    if not phrase.is_file():
        raise SystemExit('乐段版 tape 不存在：%s' % (phrase,))
    manifest = json.loads(phrase.read_text(encoding='utf-8'))
    validate_tape_manifest(manifest, phrase, require_limit_key=True)
    source_sha = manifest.get('source_tape_sha256')
    if not source_sha:
        raise SystemExit('乐段版 tape 缺少 source_tape_sha256，无法验证来源；'
                         '请重跑 data_prep tape：%s' % (phrase,))
    if base.is_file():
        base_manifest = json.loads(base.read_text(encoding='utf-8'))
        validate_tape_manifest(base_manifest, base)
        base_ids = {chart.get('chart_id') for chart in base_manifest.get('charts', [])}
        phrase_ids = {chart.get('chart_id') for chart in manifest.get('charts', [])}
        if not phrase_ids or base_ids != phrase_ids:
            raise SystemExit('乐段版 tape 与硬切 tape 的谱面集合不一致（旧产物或漏谱面），'
                             '请重跑 data_prep tape：%s' % (phrase,))
        if digest(base) != source_sha:
            raise SystemExit('乐段版 tape 与当前硬切 tape 的 SHA 不一致（旧产物），'
                             '请重跑 data_prep tape：%s' % (phrase,))
    return phrase


def resolve_features_dir(value, *, repo=None):
    """Accept either the direct feature store (<dir>/<sha>/receipt.json) or its parent.

    ``batch_extract_features --features-dir DIR`` writes ``DIR/features/<sha>/`` while
    tape/plan readers need the directory directly containing ``<sha>/receipt.json``.
    Only auto-descend when the direct level has no receipts and ``features/`` does,
    so explicit direct paths and empty smoke paths keep their old meaning.
    """
    path = Path(value).expanduser()
    if repo is not None and not path.is_absolute():
        path = Path(repo) / path
    if path.is_dir():
        def has_receipts(folder):
            return any((child / 'receipt.json').is_file()
                       for child in folder.iterdir() if child.is_dir())
        if has_receipts(path):
            return path.resolve()
        nested = path / 'features'
        if nested.is_dir() and has_receipts(nested):
            return nested.resolve()
    return path


def build(data_root='/data', targets_root=None, features_root=None, output=None,
          workers=16, limit=0, repo=None, phrase_bounds='mert', keep_base=False, core_us=0):
    """Run the tape builder, then re-cut at MERT phrase boundaries.

    ``build_full_native_tape`` cuts at a fixed ``MAX_CORE_US`` grid; the phrase
    rebuild is what makes requests follow the music. ``rephrase`` keeps the
    fixed-grid tape untouched and writes a ``-phrase`` sibling. Limited smoke
    builds get their own ``-limit{N}`` phrase sibling and never delete/overwrite
    the full training artifacts.
    """
    core_us = int(core_us or 0)
    if core_us < 0:
        raise ValueError('core_us must be nonnegative')
    repo_path = Path(repo or Path(__file__).resolve().parents[2]).expanduser().resolve()
    data_root = _resolve_path(data_root, repo_path)
    if targets_root:
        targets_root = _resolve_path(targets_root, repo_path)
    else:
        default_targets = data_root / 'full-database-v1' / 'targets' / 'targets'
        flat_targets = data_root / 'targets'
        # The standalone ingest_phira_dataset.py writes canonical/ and targets/
        # directly under --out; accept that flat database layout as well as the
        # unified data_prep full-database-v1 tree.
        targets_root = default_targets if default_targets.is_dir() or not flat_targets.is_dir() else flat_targets
    features_root = (_resolve_path(features_root, repo_path) if features_root
                     else data_root / 'full-database-v1' / 'mert-graph-diagnostic-v2' / 'features')
    features_root = resolve_features_dir(features_root)
    output = (_resolve_path(output, repo_path) if output
              else data_root / 'full-database-v1' / 'native-v2-tape')
    repo = str(repo_path)
    manifest = data_root / 'manifest' / 'charts.jsonl'
    if not manifest.is_file():
        print(f'manifest 不存在：{manifest}（先跑 ingest，拒绝无准入信息的 tape 构建）', flush=True)
        return dict(returncode=1, output=str(output), phrase_output=None,
                    failure='manifest missing')
    cmd = [sys.executable, '-u', '-m', 'scripts.build_full_native_tape',
           '--targets-root', str(targets_root), '--features-root', str(features_root),
           '--output', str(output), '--workers', str(workers),
           # Reject stale target receipts left by an earlier smoke manifest whose
           # canonical sha / split no longer matches the current dataset.
           '--manifest', str(manifest)]
    if limit:
        cmd += ['--limit', str(limit)]
    canonical_root = data_root / 'canon'
    if canonical_root.is_dir():
        cmd += ['--canonical-root', str(canonical_root)]
    env = dict(os.environ, PYTHONPATH=repo)
    if os.environ.get('PYTHONPATH'):
        env['PYTHONPATH'] += os.pathsep + os.environ['PYTHONPATH']
    if core_us:
        env['BEATFCN_CORE_US'] = str(core_us)
    print(' '.join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=repo, env=env, text=True)
    result = dict(returncode=proc.returncode, output=str(output), phrase_output=None)
    if proc.returncode or phrase_bounds == 'none':
        return result
    tape_json = output / ('tape.json' if not limit else f'tape-limit{limit}.json')
    if not tape_json.is_file():
        return result
    base_manifest = json.loads(tape_json.read_text(encoding='utf-8'))
    if (not base_manifest.get('complete') or base_manifest.get('failures')
            or base_manifest.get('missing_charts') or base_manifest.get('skipped')):
        result['returncode'] = 1
        result['failure'] = 'base tape is incomplete'
        return result
    suffix = '-phrase' if not limit else f'-limit{limit}-phrase'
    phrase_output = output.with_name(output.name + suffix)
    cmd = [sys.executable, '-u', '-m', 'scripts.rebuild_native_tape_mert',
           '--tape', str(tape_json), '--features-dir', str(features_root),
           '--output', str(phrase_output), '--phrase-bounds', phrase_bounds]
    if core_us:
        cmd += ['--core-us', str(core_us)]
    print(' '.join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=repo, env=env, text=True)
    result.update(returncode=proc.returncode, phrase_output=str(phrase_output),
                  phrase_bounds=phrase_bounds)
    phrase_tape = phrase_output / 'tape.json'
    if (proc.returncode == 0 and phrase_tape.is_file() and not keep_base
            and not limit and base_manifest.get('limit') is None):
        rebuilt = json.loads(phrase_tape.read_text())
        base_ids = {c.get('chart_id') for c in base_manifest.get('charts', [])}
        phrase_ids = {c.get('chart_id') for c in rebuilt.get('charts', [])}
        if (rebuilt.get('complete') and not rebuilt.get('skipped')
                and not rebuilt.get('failures')
                and base_ids and base_ids == phrase_ids):
            # The fixed-grid full tape was only the phrase rebuild's source;
            # keeping it next to a complete phrase tape just doubles the disk.
            # Limiting builds never remove the full base, and never overwrite
            # the full phrase tape above.
            shutil.rmtree(output, ignore_errors=True)
            result['base_removed'] = True
    return result
