"""Rebuild a native tape with the MERT receipt clock (D94 tape can differ by >1us)."""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

from beatfcn.audio.mert2 import SR
from beatfcn.events.canonical import Event, LaneLoc, LineLoc, TYPES
from beatfcn.model.full_event_codec import EventVocabulary
from beatfcn.train.same_onset_filter import RULE, cap_same_onset_mask
from scripts.prepare_local_request_tape import requests_for_chart

NAMES = {i: name for i, name in enumerate(TYPES)}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def duration(features_dir, audio):
    receipt = json.loads((Path(features_dir)/audio/'receipt.json').read_text())
    return int(receipt['metadata']['real_samples']) * 1_000_000 // SR


def events_from(path, mode):
    with np.load(path, allow_pickle=False) as archive:
        onsets = archive['onset_us']
        ends = archive['end_us']
        kinds = archive['kind']
        lanes = archive['lane']
    if len(onsets):
        removed, overflow = cap_same_onset_mask(onsets, kinds,
            max_events=RULE['max_events_per_onset'])
        if removed.any():
            raise ValueError('source target violates same-onset keep4 rule: '
                             f'{int(removed.sum())} objects removed at {len(overflow)} overfull onsets')
    return [Event(f'e{i}', int(on), int(end), NAMES[int(kind)],
                  LaneLoc(int(lane)) if mode == 'mania_4k' else LineLoc('rhythm', 'above', 0.))
            for i, (on, end, kind, lane) in enumerate(zip(onsets, ends, kinds, lanes))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tape', required=True)
    features = parser.add_mutually_exclusive_group(required=True)
    features.add_argument('--features-dir',
                          help='folder directly containing <audio_sha256>/receipt.json (preferred)')
    features.add_argument('--features-root',
                          help='legacy parent folder containing a features/ subdirectory')
    parser.add_argument('--output', required=True)
    parser.add_argument('--phrase-bounds', choices=('none', 'mert', 'auto'), default='auto',
                        help='Cut requests at MERT phrase boundaries instead of a fixed grid; '
                             'auto = mert when the feature cache has L12, else none')
    parser.add_argument('--phrase-count', type=int, default=None,
                        help='Max phrase boundaries per song; default/0 = no cap (let MERT decide)')
    parser.add_argument('--phrase-gap', type=float, default=6.0)
    parser.add_argument('--core-us', type=int, default=0,
                        help='Optional hard cap on one request; 0 reads BEATFCN_CORE_US, else no cap')
    args = parser.parse_args()
    if args.core_us:
        os.environ['BEATFCN_CORE_US'] = str(args.core_us)
    source_path = Path(args.tape).expanduser().resolve()
    source = json.loads(source_path.read_text())
    if (not source.get('complete') or source.get('failures')
            or source.get('missing_charts') or source.get('skipped')):
        raise SystemExit('源 tape 不完整或有 failures/missing_charts/skipped，先修数据集再重建乐段版：'
                         + str(source_path))
    if source.get('drag_policy_id') != RULE['id']:
        raise SystemExit('源 tape 的清洗规则是 %r，不是当前规则 %r；先用新规则重建普通 native tape，'
                         '再用它重建乐段版：%s'
                         % (source.get('drag_policy_id'), RULE['id'], source_path))
    from beatfcn.data_prep.tape import resolve_features_dir
    if args.features_dir:
        features_dir = resolve_features_dir(Path(args.features_dir).expanduser()).resolve()
    else:
        features_dir = resolve_features_dir(Path(args.features_root).expanduser() / 'features').resolve()
    output = Path(args.output).expanduser().resolve()
    existing_tape = output / 'tape.json'
    if source.get('limit') and existing_tape.is_file():
        try:
            existing = json.loads(existing_tape.read_text())
        except Exception:
            existing = {}
        if existing.get('limit') is None:
            raise SystemExit('限额重建拒绝覆盖全量乐段 tape：%s' % existing_tape)
    output.mkdir(parents=True, exist_ok=True)
    from beatfcn.model import features as FE
    explicit_core_us = args.core_us or (int(os.environ['BEATFCN_CORE_US'])
                                        if os.environ.get('BEATFCN_CORE_US') else 0)
    request_core_us = int(explicit_core_us or 0)
    charts, skipped = [], []
    retries = int(os.environ.get('BEATFCN_REBUILD_RETRIES', '2'))
    for chart in source['charts']:
        reason = None
        for attempt in range(retries + 1):
            try:
                dur = duration(features_dir, chart['audio_sha256'])
                raw_target = Path(chart['target_path'])
                if not raw_target.is_absolute():
                    raw_target = source_path.parent / raw_target
                if not raw_target.is_file():
                    raise FileNotFoundError(f'target file missing: {raw_target}')
                expected_target_sha = chart.get('target_sha256')
                if not expected_target_sha:
                    raise ValueError('source chart lacks target_sha256: ' + str(raw_target))
                if sha(raw_target) != expected_target_sha:
                    raise ValueError('source target changed from its tape sha256: ' + str(raw_target))
                events = events_from(str(raw_target), chart['mode'])
                bounds = ()
                phrase_mode = args.phrase_bounds
                if phrase_mode == 'auto':
                    cached = features_dir / chart['audio_sha256'] / 'L12.npy'
                    phrase_mode = 'mert' if cached.is_file() else 'none'
                if phrase_mode == 'mert':
                    from beatfcn.audio.phrases import bounds_from_features
                    # A training tape is not bound by inference RAM: a phrase stays whole unless
                    # --core-us (or BEATFCN_CORE_US) explicitly asks for a hard cap. No boundary
                    # count cap either: MERT picks every strong structural change it finds.
                    count = None if args.phrase_count in (None, 0) else args.phrase_count
                    bounds, _record = bounds_from_features(
                        features_dir, chart['audio_sha256'], dur,
                        count=count, gap=args.phrase_gap,
                        max_phrase_us=explicit_core_us or None, direct_dir=True)
                rows, tokens, targets = requests_for_chart(
                    events, chart['mode'], dur, chart['split'], bounds=bounds,
                    core_us=request_core_us if (request_core_us or phrase_mode == 'mert') else None)
                stem = chart['chart_id'].replace(':', '-')
                tp, kp = output/f'{stem}-targets.npz', output/f'{stem}-tokens.npy'
                np.savez(tp, **targets)
                np.save(kp, tokens, allow_pickle=False)
                charts.append(dict(chart, duration_us=dur, target_path=tp.name, token_path=kp.name,
                    target_sha256=sha(tp), token_sha256=sha(kp), phrase_mode=phrase_mode,
                    phrase_bounds=[int(b) for b in bounds], requests=rows))
                reason = None
                break
            except Exception as exc:
                reason = f'{type(exc).__name__}: {exc}'
        if reason:
            skipped.append(dict(chart_id=chart.get('chart_id'), reason=reason, attempts=retries + 1))
    # Longest request in the tape. export_final_model reads this so the exported
    # checkpoint states the core it actually saw; no flag to remember at export time.
    longest_request_us = max(
        (int(q['request']['end_us'])-int(q['request']['start_us'])
         for c in charts for q in c['requests']), default=0)
    tape = dict(complete=not skipped, failures=[], skipped=skipped,
        clock_contract='native-v1', drag_policy_id=RULE['id'],
        vocabulary=asdict(EventVocabulary()),
        source_tape_sha256=sha(source_path), canonical_receipt_sha256=None,
        longest_request_us=longest_request_us, request_core_us=request_core_us,
        charts=charts, removals=[], limit=source.get('limit'))
    temporary = output/'tape.json.tmp'
    temporary.write_text(json.dumps(tape, ensure_ascii=False, indent=1)+'\n')
    temporary.replace(output/'tape.json')
    print(json.dumps(dict(charts=len(charts), requests=sum(len(c['requests']) for c in charts),
        skipped=len(skipped), output=str(output)), ensure_ascii=False))
    if skipped:
        sys.exit(1)


if __name__ == '__main__':
    main()
