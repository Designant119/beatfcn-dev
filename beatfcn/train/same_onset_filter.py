"""Owner v3 data rule: cap every exact onset to the first four JSON objects.

All original objects at the same ``onset_us`` count, including repeated objects
at the same position and objects of different types.  Canonical JSON event
order is preserved: the first four appearances survive and every later
appearance at that onset is removed.  The predicate is evaluated once on the
original complete chart; removal is not iterated or re-evaluated.
"""
import numpy as np


RULE = dict(
    id='same-onset-keep4-json-order-v1',
    max_events_per_onset=4,
    time_tolerance_us=0,
    predicate='count(ALL original objects at the exact same onset_us) > 4',
    event_unit='Every original object counts once at its onset; hold end is not a second event; same-position duplicates count separately',
    order='Keep the first 4 objects in canonical JSON events order; remove later objects at that onset',
    removal='Remove every object after the first 4 at an overfull exact onset, across all event types; other onsets unchanged; no chart removal',
    detection_scope='Entire original chart once before request slicing; no iterative recomputation',
)


def cap_same_onset_mask(onsets, kinds=None, *, max_events=4):
    """Return ``(removed_mask, overflow_groups)`` for the same-onset 4-cap rule.

    ``removed_mask`` follows the input array order.  ``overflow_groups`` holds
    ``(onset_us, total_objects, removed_objects)`` tuples for every overfull
    onset, ordered by onset time.  ``kinds`` is accepted for call-site
    compatibility and validated for shape, but type plays no role in selection.
    """
    values = np.asarray(onsets)
    if values.ndim != 1:
        raise ValueError('Invalid same-onset contract: onsets must be one-dimensional')
    if values.size and not np.issubdtype(values.dtype, np.integer):
        raise ValueError('Invalid same-onset contract: onsets must be integers')
    if type(max_events) is not int or max_events < 1:
        raise ValueError('Invalid same-onset contract: max_events must be a positive int')
    values = values.astype(np.int64, copy=False)
    if kinds is not None:
        kind_values = np.asarray(kinds)
        if kind_values.shape != values.shape:
            raise ValueError('Invalid same-onset contract: kinds and onsets shapes differ')
    removed = np.zeros(len(values), dtype=bool)
    if not len(values):
        return removed, []
    # Stable sort keeps original canonical JSON order inside every onset group.
    order = np.argsort(values, kind='stable')
    sorted_values = values[order]
    starts = np.flatnonzero(np.r_[True, sorted_values[1:] != sorted_values[:-1]])
    counts = np.diff(np.r_[starts, len(sorted_values)])
    ranks = np.arange(len(sorted_values), dtype=np.int64) - np.repeat(starts, counts)
    removed[order] = ranks >= max_events
    overflow = []
    for start, count in zip(starts.tolist(), counts.tolist()):
        if count > max_events:
            overflow.append((int(sorted_values[start]), int(count), int(count - max_events)))
    return removed, overflow