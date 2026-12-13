"""Reproducible mode/song/chart/request sampling for local learning curves."""
from collections import Counter, defaultdict
import hashlib
import json
import random

TRAIN_SLOTS = 4   # one exposure update is always four request slots (exposure_loader loops range(0, 4, ...))
MODES = ('phira', 'mania_4k')
DEFAULT_RATIO = {'phira': 3, 'mania_4k': 1}


def parse_ratio(text):
    """``"3:1"`` -> phira 3, mania_4k 1. Empty -> default."""
    if text is None or text == '':
        return None
    parts = str(text).replace(' ', '').split(':')
    if len(parts) != 2:
        raise ValueError('Ratio must look like "3:1" (phira:mania_4k)')
    return {mode: int(part) for mode, part in zip(MODES, parts)}


def batch_modes(available, ratio=None):
    """The four mode slots of one update.

    A mode with no song is dropped and its slots are refilled from the modes that
    do exist (that keeps the old "only phira data" case alive). A ratio the caller
    spelled out explicitly is never silently degraded: asking for mania_4k on a
    phira-only pool is an error, not a quiet 4:0.
    """
    plan = dict(DEFAULT_RATIO if ratio is None else ratio)
    unknown = set(plan) - set(MODES)
    if unknown:
        raise ValueError(f'Unknown mode in ratio: {sorted(unknown)}')
    if any(int(n) != n or n < 0 for n in plan.values()):
        raise ValueError('Ratio counts must be non-negative integers')
    plan = {m: int(n) for m, n in plan.items() if int(n)}
    if sum(plan.values()) != TRAIN_SLOTS:
        raise ValueError(f'Ratio must fill exactly {TRAIN_SLOTS} request slots, got {sum(plan.values())}')
    missing = [m for m in plan if m not in available]
    if missing and ratio is not None:
        raise ValueError(f'Ratio asks for {missing}, but no training song exists for that mode')
    slots = [m for m, n in plan.items() for _ in range(n) if m in available]
    if not slots:
        raise ValueError('No admitted training mode has any song')
    while len(slots) < TRAIN_SLOTS:
        slots.extend(slots[:TRAIN_SLOTS - len(slots)])
    return tuple(slots)


class LocalRequestSampler:
    def __init__(self, records, *, seed, ratio=None):
        self.records = records
        self.pool_identity = hashlib.sha256(json.dumps(records, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        self.rng = random.Random(seed)
        self.queues = {}
        self.pools = {}
        songs, charts, requests = defaultdict(set), defaultdict(set), defaultdict(list)
        for index, row in enumerate(records):
            if row['split'] != 'train':
                continue
            mode, song, chart = row['mode'], row['component'], row['chart_id']
            songs[mode].add(song)
            charts[(mode, song)].add(chart)
            requests[(mode, song, chart)].append(index)
        # Batch mix: default phira 3 + mania_4k 1; ``ratio`` overrides it and must
        # still fill four slots, because one exposure update is four requests.
        self.modes = tuple(m for m in MODES if songs[m])
        if not self.modes:
            raise ValueError('No admitted training mode has any song')
        for mode in self.modes:
            self.pools[('song', mode)] = sorted(songs[mode])
        self.ratio = dict(DEFAULT_RATIO if ratio is None else ratio)
        self.batch_modes = batch_modes(self.modes, ratio)
        for (mode, song), values in charts.items():
            self.pools[('chart', mode, song)] = sorted(values)
        for (mode, song, chart), values in requests.items():
            self.pools[('request', mode, song, chart)] = values
        self.exposure = {k: Counter() for k in ('mode', 'song', 'chart', 'stratum', 'request')}

    def _take(self, key):
        if not self.queues.get(key):
            queue = list(self.pools[key])
            self.rng.shuffle(queue)
            self.queues[key] = queue
        return self.queues[key].pop()

    def next_batch(self):
        indices = []
        for mode in self.batch_modes:
            song = self._take(('song', mode))
            chart = self._take(('chart', mode, song))
            index = self._take(('request', mode, song, chart))
            row = self.records[index]
            for field, value in [('mode', mode), ('song', song), ('chart', chart),
                                 ('stratum', mode+'/'+row['stratum']), ('request', str(index))]:
                self.exposure[field][value] += 1
            indices.append(index)
        self.rng.shuffle(indices)
        return indices

    def state_dict(self):
        return dict(pool_identity=self.pool_identity, ratio=self.ratio, batch_modes=list(self.batch_modes),
                    random_state=self.rng.getstate(), queues=self.queues,
                    exposure={k: dict(v) for k, v in self.exposure.items()})

    def load_state_dict(self, state):
        if state['pool_identity'] != self.pool_identity or not set(state['queues']) <= self.pools.keys():
            raise ValueError('Sampler checkpoint belongs to another request pool')
        # Older checkpoints have no ratio; only a recorded one can be compared.
        if state.get('ratio') is not None and state['ratio'] != self.ratio:
            raise ValueError('Sampler checkpoint was built with another mode ratio')
        for key, values in state['queues'].items():
            if len(set(values)) != len(values) or not set(values) <= set(self.pools[key]):
                raise ValueError('Invalid sampler queue checkpoint')
        self.rng.setstate(state['random_state'])
        self.queues = {k: list(v) for k, v in state['queues'].items()}
        self.exposure = {k: Counter(v) for k, v in state['exposure'].items()}
