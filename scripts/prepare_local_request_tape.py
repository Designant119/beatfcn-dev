"""Prepare complete-song event requests, without changing model or loss."""
import argparse
from collections import Counter
from dataclasses import asdict, fields
import hashlib
import os
import json
from pathlib import Path
import time

import numpy as np

from beatfcn.events.canonical import build_model_view, TYPES
from beatfcn.model.event_canvas import RhythmEvent
from beatfcn.model.full_event_codec import EventRequest, EventVocabulary, encode_events
from beatfcn.train.data import chart_from_canon, model_shift_us
from beatfcn.train.event_conditions import encode_controls, training_labels
from beatfcn.train.local_canonical_audit import rhythm_fingerprint
from beatfcn.train.same_onset_filter import RULE

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


_REQUEST_LIMITS = {f.name: f.default for f in fields(EventRequest)}


def _fit_dense_span(events, heads, start, end):
    """Keep a dense phrase within EventRequest's event/token guard without dropping events.

    Ordinary phrases return exactly one span. A very dense phrase (e.g. >4096 notes
    inside 96 s on real Phira charts) is cut on onset-group boundaries into as few
    sub-spans as fit; the next span still receives any crossing hold via known_carry.
    """
    max_events = int(_REQUEST_LIMITS['max_events'])
    max_tokens = int(_REQUEST_LIMITS['max_tokens'])
    lo = int(np.searchsorted(heads, start, side='left'))
    hi = int(np.searchsorted(heads, end, side='left'))
    if lo == hi:
        return [(start, end)]
    spans, cursor, index = [], start, lo
    while index < hi:
        cursor_index, groups, holds = index, 0, 0
        while cursor_index < hi:
            onset = events[cursor_index].onset_us
            group_end = cursor_index + 1
            while group_end < hi and events[group_end].onset_us == onset:
                group_end += 1
            group_holds = sum(1 for e in events[cursor_index:group_end] if e.is_hold)
            candidate_n = group_end - index
            candidate_g = groups + 1
            candidate_h = holds + group_holds
            # Exact token count for one nonempty request (verified against encode_events).
            tokens = 5 * candidate_g + 1 + 2 * candidate_n + 3 * candidate_h
            if candidate_n > max_events or tokens > max_tokens:
                break
            cursor_index, groups, holds = group_end, candidate_g, candidate_h
        if cursor_index == index:
            raise ValueError('a single onset group exceeds EventRequest capacity; cannot split')
        if cursor_index >= hi:
            spans.append((cursor, end))
            break
        cut = int(events[cursor_index].onset_us)
        if cut <= cursor:
            raise ValueError('dense-span split did not advance')
        spans.append((cursor, cut))
        cursor, index = cut, cursor_index
    return spans


def keep4_events(events):
    """Apply the current same-onset keep4 rule in canonical input order."""
    from beatfcn.train.same_onset_filter import RULE, cap_same_onset_mask
    events = tuple(events)
    removed, _ = cap_same_onset_mask([e.onset_us for e in events],
        [TYPES.index(e.type) for e in events], max_events=RULE['max_events_per_onset'])
    return tuple(event for event, drop in zip(events, removed) if not drop)


def requests_for_chart(events, mode, duration_us, split, bounds=(), core_us=None):
    events = sorted(events, key=lambda e: (e.onset_us, e.event_id))
    if any(e.onset_us < 0 or e.onset_us >= duration_us or e.end_us > duration_us for e in events):
        raise ValueError('Model-view event exceeds decoded sample clock; never clip it')
    heads = np.array([e.onset_us for e in events], np.int64)
    tokens, rows = [], []
    token_offset = 0
    # A phrase is as long as the music says; an explicit BEATFCN_CORE_US lowers that.
    # Phrase-bound requests with no explicit cap stay natural (core_us=0 means never
    # split on a metronome). Fixed-grid requests with neither bounds nor a cap keep
    # the legacy MAX_CORE_US fallback.
    if core_us is None:
        env = os.environ.get('BEATFCN_CORE_US')
        if env:
            core_us = int(env)
        elif bounds:
            core_us = 0
        else:
            from beatfcn.model import features as FE
            core_us = FE.MAX_CORE_US
    phrase_bounds = sorted({int(b) for b in (bounds or ()) if 0 < int(b) < duration_us})
    edges = [0, *phrase_bounds, duration_us]
    for phrase_index, (phrase_start, phrase_end) in enumerate(zip(edges, edges[1:])):
        if core_us and phrase_end - phrase_start > core_us:
            # Never emit a request longer than the model's core.
            cuts = list(range(phrase_start, phrase_end, core_us)) + [phrase_end]
            spans = list(zip(cuts, cuts[1:]))
        else:
            spans = [(phrase_start, phrase_end)]
        dense_fitted = []
        for span_start, span_end in spans:
            dense_fitted.extend(_fit_dense_span(events, heads, span_start, span_end))
        for start, end in dense_fitted:
            lo, hi = map(int, np.searchsorted(heads, [start, end]))
            carry = tuple(RhythmEvent.from_event(e, mode) for e in events
                          if e.is_hold and e.onset_us < start < e.end_us)
            request = EventRequest(mode, start, end, duration_us, known_carry=carry)
            target = [RhythmEvent.from_event(e, mode) for e in events[lo:hi]]
            # encode_events independently replays and checks the exact multiset.
            encoded = encode_events(target, request)
            bands, actual = training_labels(mode, events, (start, end))
            controls = encode_controls(mode, {}, (start, end), origin_us=start,
                values=actual if split == 'train' else None)
            row = dict(request=asdict(request), target_start=lo, target_stop=hi,
                token_start=token_offset, token_stop=token_offset+len(encoded),
                tokens=len(encoded), event_count=hi-lo,
                types=dict(Counter(e.type for e in events[lo:hi])), incoming_holds=len(carry),
                crossing_outgoing_holds=sum(e.is_hold and e.end_us > end for e in events[lo:hi]),
                controls=controls.tolist(), bands=bands if split == 'train' else None,
                condition_source='training target scope' if split == 'train' else 'unspecified; no hidden target attributes',
                reference='unknown_region',
                scope_role='training_or_teacher_forced_diagnostic; whole-song generation builds its own carries')
            if phrase_bounds:
                # Only explicit phrase cuts own a phrase identity. Fixed-grid windows
                # (no bounds, e.g. plan A) must not collapse one whole song into a
                # single shared phrase key.
                row.update(phrase_index=phrase_index, phrase_start_us=int(phrase_start),
                           phrase_end_us=int(phrase_end))
            rows.append(row)
            tokens.extend(encoded)
            token_offset += len(encoded)
    if sum(r['event_count'] for r in rows) != len(events):
        raise ValueError('Window partition lost event heads')
    return rows, np.asarray(tokens, np.int32), dict(
        onset_us=np.asarray([e.onset_us for e in events], np.int64),
        end_us=np.asarray([e.end_us for e in events], np.int64),
        kind=np.asarray([TYPES.index(e.type) for e in events], np.int8),
        lane=np.asarray([e.location.lane if mode == 'mania_4k' else -1 for e in events], np.int8))


def run(plan_path):
    plan = json.loads(plan_path.read_text())
    for name, expected in plan['inputs_sha256'].items():
        if sha(ROOT/name) != expected:
            raise ValueError(f'Frozen request source changed: {name}')
    output = ROOT/plan['report']
    code = {p: sha(ROOT/p) for p in ['scripts/prepare_local_request_tape.py',
        'beatfcn/model/full_event_codec.py', 'beatfcn/events/canonical.py',
        'beatfcn/train/event_conditions.py', 'beatfcn/events/controls.py', 'beatfcn/train/data.py']}
    result = json.loads(output.read_text()) if output.exists() else dict(id=plan['id'],
        plan_sha256=sha(plan_path), code_sha256=code,
        clock_contract='native-v1', drag_policy_id=RULE['id'],
        vocabulary=asdict(EventVocabulary()),  # tape 词表指纹：panel 加载时不一致即拒绝
        charts=[], failures=[], attempts=[], complete=False,
        training_ready=False, optimizer_updates=0, cloud_compute_calls=0)
    if result['plan_sha256'] != sha(plan_path) or result['code_sha256'] != code or result['failures']:
        raise ValueError('Request identity changed or unresolved failure remains')
    if result['complete']:
        raise ValueError('Request tape already prepared')
    panel = json.loads((ROOT/plan['panel']).read_text())
    policy = json.loads((ROOT/plan['policy']).read_text())
    if not policy['all_prepared_panels_policy_pass']:
        raise ValueError('Latest Phira rating/vote gate has not passed')
    clock = {r['audio_sha256']: r for r in json.loads((ROOT/plan['clock']).read_text())['audio']}
    manifest = {r['chart_id']: r for r in map(json.loads, (ROOT/plan['manifest']).read_text().splitlines())}
    files = {r['path']: r for r in json.loads((ROOT/plan['canonical_receipt']).read_text())['files']}
    wanted = set(panel['tiers'][str(plan['tier'])]) | set(panel['validation'])
    charts = [r for r in panel['charts'] if r['component'] in wanted]
    seen = {r['chart_id'] for r in result['charts']}
    started = time.monotonic()
    attempt = dict(started_at_unix=time.time(), new_charts=0)
    result['attempts'].append(attempt)
    result['tier'] = plan['tier']
    result['feature_panel'] = plan['panel']
    result['train_components'] = panel['tiers'][str(plan['tier'])]
    result['validation_components'] = panel['validation']

    def save():
        result.update(updated_at_unix=time.time(), prepared_charts=len(result['charts']),
            expected_charts=len(charts), complete=len(result['charts']) == len(charts) and not result['failures'])
        # Longest request in the tape. export_final_model reads this so a retrained
        # checkpoint carries the core it actually saw, with no flag to remember.
        result['longest_request_us'] = max(
            (q['request']['end_us']-q['request']['start_us']
             for r in result['charts'] for q in r['requests']), default=0)
        result['summary'] = {}
        # A "partial" request means shorter than one core. The core is whatever this run
        # was cut to: the tape's own longest request is the honest answer when the caller
        # did not pin BEATFCN_CORE_US. A flat 8 s fallback would mislabel every phrase-cut
        # request longer than 8 s as partial.
        core_us = int(os.environ.get('BEATFCN_CORE_US') or result['longest_request_us'] or 8_000_000)
        for split in ('train', 'val'):
            subset = [r for r in result['charts'] if r['split'] == split]
            requests = [q for r in subset for q in r['requests']]
            result['summary'][split] = dict(charts=len(subset), requests=len(requests),
                songs=len({r['component'] for r in subset}),
                modes=dict(Counter(r['mode'] for r in subset)),
                events=sum(q['event_count'] for q in requests), tokens=sum(q['tokens'] for q in requests),
                empty_requests=sum(q['event_count'] == 0 for q in requests),
                partial_end_requests=sum(q['request']['end_us']-q['request']['start_us'] < core_us for q in requests),
                incoming_hold_requests=sum(q['incoming_holds'] > 0 for q in requests),
                outgoing_hold_requests=sum(q['crossing_outgoing_holds'] > 0 for q in requests))
        tmp = output.with_suffix('.tmp')
        tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
        tmp.replace(output)

    save()
    for chart in charts:
        if chart['chart_id'] in seen:
            continue
        if time.monotonic()-started > plan['max_wall_s']:
            break
        try:
            row = manifest[chart['chart_id']]
            receipt = files[f"canon/{row['source']}/{row['native_id']}.json"]
            path = ROOT/receipt['local']
            if sha(path) != receipt['sha256']:
                raise ValueError('Canonical cache changed')
            source = chart_from_canon(json.loads(path.read_text()), model_shift_us(row, True))
            retained = keep4_events(source.events)
            view = build_model_view(row['mode'], (), retained)
            events = tuple(e for group in view.target_groups for e in group.events)
            if view.quarantine or len(events) != len(retained) or rhythm_fingerprint(row['mode'], events) != chart['model_rhythm_sha256']:
                raise ValueError('Model target differs from source gate')
            duration = clock[chart['audio_sha256']]['decoded_samples']*1_000_000//24000
            requests, tokens, targets = requests_for_chart(events, row['mode'], duration, chart['split'])
            folder = ROOT/plan['cache_root']
            folder.mkdir(parents=True, exist_ok=True)
            stem = chart['chart_id'].replace(':', '-')
            target_path, token_path = folder/(stem+'-targets.npz'), folder/(stem+'-tokens.npy')
            if target_path.exists() or token_path.exists():
                raise FileExistsError('Unregistered request cache exists; inspect before replacing')
            np.savez(target_path, **targets)
            np.save(token_path, tokens, allow_pickle=False)
            result['charts'].append(dict(chart_id=chart['chart_id'], component=chart['component'],
                split=chart['split'], mode=chart['mode'], stratum=chart['stratum'],
                audio_sha256=chart['audio_sha256'], canonical_sha256=receipt['sha256'],
                model_rhythm_sha256=chart['model_rhythm_sha256'], duration_us=duration,
                target_path=str(target_path.relative_to(ROOT)), token_path=str(token_path.relative_to(ROOT)),
                target_sha256=sha(target_path), token_sha256=sha(token_path), requests=requests))
            attempt['new_charts'] += 1
            save()
        except Exception as exc:
            result['failures'].append(dict(chart_id=chart['chart_id'], error=f'{type(exc).__name__}: {exc}'))
            save()
            raise
    attempt.update(ended_at_unix=time.time(), wall_s=time.monotonic()-started)
    save()
    print(json.dumps(dict(complete=result['complete'], summary=result['summary'], wall_s=attempt['wall_s'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--core-us', type=int, default=0,
                        help='单个请求的硬上限（微秒）；0=读环境变量或默认 MAX_CORE_US')
    args = parser.parse_args()
    if args.core_us:
        if args.core_us < 0:
            raise SystemExit('--core-us must be nonnegative')
        os.environ['BEATFCN_CORE_US'] = str(args.core_us)
    run(args.plan)
