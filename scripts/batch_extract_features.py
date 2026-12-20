"""Batch MERT + mel feature extraction for the database songs on a new machine ("compute on the spot").

Same writer as scripts/draft_song.py (prepare_features -> full_database.commit_feature), MERT loaded ONCE,
audio decoded by a thread pool ahead of the GPU. The tape is the clock authority: a decode LONGER than the
tape's duration (newer ffmpeg mp3 tail padding; verified on DEV to sit at the end, head frames identical) is
truncated to the tape's sample count and recorded; a SHORTER decode is skipped and recorded.
Re-scans the audio folder until every tape song has features (audio may still be downloading).

  python -m scripts.batch_extract_features --tape-dir DIR --audio-dir DIR --features-dir DIR \
      --mert-source DIR [--device cuda --decode-workers 6 --log extract.jsonl --until-idle-s 900]
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SR = 24000
FEATURE_FILES = frozenset({'L12.npy', 'L23.npy', 'times_s.npy', 'intervals_s.npy', 'mel10_complete.npy'})


def valid_complete_receipt(features_dir, sha, expected_sample_count=None):
    """Cheaply verify that a receipt and every referenced feature file are present and coherent.

    Avoids hashing hundreds of GB on every restart; the tape admission step still verifies
    full sha256 digests before training. A malformed, incomplete, stale-audio or truncated
    receipt returns False so the song is extracted again instead of being trusted forever.
    """
    folder = Path(features_dir) / 'features' / sha
    path = folder / 'receipt.json'
    if not path.is_file():
        return False
    try:
        receipt = json.loads(path.read_text())
    except (OSError, ValueError):
        return False
    if not isinstance(receipt, dict) or receipt.get('complete') is not True or receipt.get('audio_sha256') != sha:
        return False
    decoded = receipt.get('decoded_samples')
    if type(decoded) is not int or decoded <= 0:
        return False
    if expected_sample_count is not None and decoded != int(expected_sample_count):
        return False
    if receipt.get('frames') != (decoded + 959) // 960:
        return False
    if not isinstance(receipt.get('metadata'), dict) or receipt['metadata'].get('real_samples') != decoded:
        return False
    from beatfcn.audio.mert2 import REVISION
    if receipt['metadata'].get('revision') != REVISION:
        return False
    backend = str((receipt.get('draft_song') or {}).get('extractor', {}).get('backend')
                  or receipt.get('backend') or '')
    if backend.startswith('injected'):
        return False
    files = receipt.get('files')
    if not isinstance(files, dict) or set(files) != FEATURE_FILES:
        return False
    for name, info in files.items():
        if not isinstance(info, dict) or type(info.get('bytes')) is not int:
            return False
        file_path = folder / name
        if not file_path.is_file() or file_path.stat().st_size != info['bytes']:
            return False
    return True


CLOCK_PAD_SAMPLES = 2


def expected_samples(duration_us):
    """Smallest sample count n with n * 1e6 // SR >= duration_us (receipt clock)."""
    n = math.ceil(int(duration_us) * SR / 1e6)
    while n * 1_000_000 // SR < int(duration_us):
        n += 1
    while n > 0 and (n - 1) * 1_000_000 // SR >= int(duration_us):
        n -= 1
    return n


def align_decoded_wave(wave, expected):
    """Align a decoded 24 kHz mono wave to the tape_min receipt sample clock.

    ``tape_min/*-chart.json`` durations came from 4-decimal rounded seconds
    (``round(samples / 24000, 4)``); ``expected_samples`` rounds that duration
    back up, so the real ffmpeg decode can legitimately be up to 2 samples
    shorter (50 us rounding = 1.2 samples, ceiling + integer rounding).
    Padding at most ``CLOCK_PAD_SAMPLES`` trailing zeros keeps the feature
    receipt clock >= the old tape duration and all chart targets inside it.
    A larger shortfall is still a real truncated/bad decode and is rejected.
    """
    expected = int(expected)
    info = dict(decoded=len(wave), expected=expected)
    if len(wave) < expected:
        missing = expected - len(wave)
        if missing > CLOCK_PAD_SAMPLES:
            return None, dict(info, res='short_decode')
        import numpy as np
        info['padded'] = missing
        wave = np.pad(wave, (0, missing))
    elif len(wave) > expected:
        info['truncated'] = len(wave) - expected
        wave = wave[:expected]
    return wave, info


def main():
    from scripts.draft_song import make_extractor, prepare_features
    from beatfcn.ingest.pipeline import decode
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--tape-dir', type=Path, required=True)
    a.add_argument('--audio-dir', type=Path, required=True)
    a.add_argument('--features-dir', type=Path, required=True)
    a.add_argument('--mert-source', required=True, help='pinned MERT source directory (flat or split layout), or hf')
    a.add_argument('--device', default='cuda')
    a.add_argument('--decode-workers', type=int, default=6)
    a.add_argument('--log', type=Path, required=True)
    a.add_argument('--until-idle-s', type=float, default=900., help='stop after this long with nothing new to do')
    a.add_argument('--shard', default='0/1', help='i/n: this process handles songs whose index mod n == i')
    a.add_argument('--prefetch', type=int, default=32, help='decoded songs held ahead of the GPU (memory bound)')
    args = a.parse_args()
    if not args.tape_dir.is_dir():
        print(f'tape-dir 不存在：{args.tape_dir}', file=sys.stderr)
        return 1
    durations = {}
    for f in sorted(args.tape_dir.glob('*-chart.json')):
        c = json.loads(f.read_text())
        durations.setdefault(c['audio_sha256'], int(c['duration_us']))
    if not durations:
        print(f'tape-dir 中没有 *-chart.json：{args.tape_dir}', file=sys.stderr)
        return 1
    try:
        si, sn = (int(x) for x in args.shard.split('/'))
    except ValueError:
        print(f'--shard 应写成 i/n，当前是 {args.shard!r}', file=sys.stderr)
        return 1
    if sn <= 0 or not 0 <= si < sn:
        print(f'--shard 要求 0 <= i < n 且 n > 0，当前是 {args.shard!r}', file=sys.stderr)
        return 1
    if not args.audio_dir.is_dir():
        print(f'audio-dir 不存在：{args.audio_dir}', file=sys.stderr)
        return 1
    if args.decode_workers < 1:
        print(f'--decode-workers 必须 >= 1，当前是 {args.decode_workers}', file=sys.stderr)
        return 1
    if args.prefetch < 1:
        print(f'--prefetch 必须 >= 1，当前是 {args.prefetch}', file=sys.stderr)
        return 1
    if args.until_idle_s < 0:
        print(f'--until-idle-s 不能为负数，当前是 {args.until_idle_s}', file=sys.stderr)
        return 1
    # A chart longer than the codec vocabulary ceiling (20 min) cannot be encoded
    # into a training tape at all; do not burn GPU time or ~hundreds of MB of disk
    # extracting features that admission will always reject. Log and exclude it.
    from beatfcn.model.full_event_codec import EventVocabulary
    max_vocab_us = int(EventVocabulary().max_duration_ms) * 1000
    over_vocab = {sha: dur for sha, dur in durations.items() if dur > max_vocab_us}
    if over_vocab:
        durations = {sha: dur for sha, dur in durations.items() if sha not in over_vocab}
        print(f'跳过 {len(over_vocab)} 首超过词表时长上限 {max_vocab_us / 1e6:.0f}s 的音频：{sorted(over_vocab)}',
              file=sys.stderr)
    if not durations:
        print('所有 tape_min 音频都超过事件词表时长上限，没有可提取的歌', file=sys.stderr)
        return 1
    mine = {sha for k, sha in enumerate(sorted(durations)) if k % sn == si}
    args.log.parent.mkdir(parents=True, exist_ok=True)
    log = open(args.log, 'a')
    if over_vocab:
        log.write(json.dumps(dict(event='SKIPPED_VOCAB_LIMIT', max_duration_us=max_vocab_us,
                                  durations=over_vocab)) + '\n')
        log.flush()
    state = dict(done=set(), skipped=set())
    # Filesystem receipts are the source of truth; old log error lines are not
    # permanent bans because the operator may have fixed the audio and rerun.
    # A malformed/partial/stale receipt is retried instead of being trusted.
    for sha in mine:
        if valid_complete_receipt(args.features_dir, sha, expected_samples(durations[sha])):
            state['done'].add(sha)
        else:
            receipt_path = args.features_dir / 'features' / sha / 'receipt.json'
            if receipt_path.is_file():
                # prepare_features refuses to overwrite any existing receipt folder;
                # move the invalid receipt aside so a clean retry can write new features.
                receipt_path.replace(receipt_path.with_name('receipt.invalid.json'))

    extractor = backend = extractor_info = None

    def decoded(item):
        sha, path = item
        try:
            wave = decode(str(path))
        except Exception as e:  # noqa: BLE001
            return sha, path, None, dict(res='decode_error', err=type(e).__name__)
        n = expected_samples(durations[sha])
        wave, info = align_decoded_wave(wave, n)
        if wave is None:
            return sha, path, None, info
        return sha, path, wave, info

    idle_since = time.monotonic()
    while True:
        todo, seen_todo = [], set()
        for p in sorted(args.audio_dir.iterdir()):
            # Ignore subdirectories and in-progress uploads (*.part, *.tmp, ...);
            # otherwise a partial upload could be decoded as a permanent short_decode.
            if not p.is_file() or p.name.endswith(('.part', '.tmp', '.download', '.crdownload')):
                continue
            sha = p.name.split('.')[0]
            if sha in mine and sha not in state['done'] and sha not in state['skipped'] and sha not in seen_todo:
                seen_todo.add(sha)
                todo.append((sha, p))
        if not todo:
            unfinished = mine - state['done']
            if not unfinished:
                log.write(json.dumps(dict(event='EXTRACT_COMPLETE', songs=len(mine))) + '\n'); log.flush()
                return 0
            failed = unfinished & state['skipped']
            if unfinished <= failed:
                log.write(json.dumps(dict(event='EXTRACT_FAILED', remaining=sorted(unfinished))) + '\n')
                log.flush()
                return 1
            waited = time.monotonic() - idle_since
            if waited > args.until_idle_s:
                log.write(json.dumps(dict(event='EXTRACT_IDLE_EXIT', remaining=len(unfinished),
                                          missing=sorted(unfinished - failed))) + '\n')
                log.flush()
                return 1
            time.sleep(min(60.0, max(1.0, args.until_idle_s - waited)))
            continue
        idle_since = time.monotonic()
        if extractor is None:
            from scripts.draft_song import resolve_mert_source, extractor_identity
            assembled = None
            try:
                source, source_identity, assembled = resolve_mert_source(args.mert_source)
                try:
                    extractor, backend = make_extractor(args.device, source)
                finally:
                    if assembled is not None:
                        shutil.rmtree(assembled, ignore_errors=True)
                extractor_info = extractor_identity(extractor, backend, args.device, source_identity)
            except (Exception, SystemExit) as exc:  # noqa: BLE001
                message = f'{type(exc).__name__}: {str(exc)[:500]}'
                log.write(json.dumps(dict(event='EXTRACT_FAILED', stage='mert_load', error=message)) + '\n')
                log.flush()
                print('MERT 源加载失败：' + message, file=sys.stderr)
                return 2
        def bounded(pool, items):
            # never more than --prefetch decoded songs in memory (Executor.map submits everything at once)
            from collections import deque
            q = deque()
            it = iter(items)
            for item in it:
                q.append(pool.submit(decoded, item))
                if len(q) >= args.prefetch:
                    break
            while q:
                yield q.popleft().result()
                nxt = next(it, None)
                if nxt is not None:
                    q.append(pool.submit(decoded, nxt))
        with ThreadPoolExecutor(args.decode_workers) as pool:
            for sha, path, wave, info in bounded(pool, todo):
                t0 = time.monotonic()
                if wave is None:
                    state['skipped'].add(sha)
                    log.write(json.dumps(dict(sha=sha, **info)) + '\n'); log.flush()
                    continue
                try:
                    ns = SimpleNamespace(codec='batch', mert_source=str(args.mert_source), mert_device=args.device,
                                         device=args.device)
                    receipt, rec = prepare_features(path, sha, args.features_dir, ns, extractor=extractor,
                                                    decoder=lambda _p, w=wave: w)
                    # prepare_features labels a passed-in extractor 'injected' (test path); this one is the real pinned
                    # MERT loaded once, and the decoder is ffmpeg (+ tail truncation recorded below)
                    receipt['backend'] = backend
                    if extractor_info is not None:
                        receipt['draft_song']['extractor'] = extractor_info
                    receipt['draft_song']['decoder']['injected'] = False
                    receipt['batch_extract'] = dict(backend=backend, **info)
                    receipt_path = args.features_dir / 'features' / sha / 'receipt.json'
                    temporary_receipt = receipt_path.with_name('receipt.json.tmp')
                    temporary_receipt.write_text(json.dumps(receipt, indent=1) + '\n')
                    temporary_receipt.replace(receipt_path)
                    state['done'].add(sha)
                    log.write(json.dumps(dict(sha=sha, res='ok', s=round(time.monotonic() - t0, 2), **info)) + '\n')
                except (Exception, SystemExit) as e:  # noqa: BLE001 - one bad song never stops the batch
                    state['skipped'].add(sha)
                    log.write(json.dumps(dict(sha=sha, res='error', err=f'{type(e).__name__}: {str(e)[:200]}', **info)) + '\n')
                log.flush()


if __name__ == '__main__':
    sys.exit(main())
