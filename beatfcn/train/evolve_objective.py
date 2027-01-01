"""Fine-tune objective: the round-5 terms plus optional token weights and distillation.

With no weights and no distillation this is exactly training_objective.exposure_group_loss.
"""
import torch
from torch.nn import functional as F

from beatfcn.events.canonical import TYPES
from beatfcn.model.full_event_codec import FIELDS
from beatfcn.train.training_objective import objective_terms, onset_pos_weight_from_counts


def token_weight_table(vocab, field_weights=None, kind_class_weights=None):
    """Weight per target token [V], or None when nothing is weighted.

    ``field_weights`` {field: w}; ``kind_class_weights`` {type: w}, on top of the field weight. Only Phira emits
    ``kind`` tokens, so kind classes are Phira type weights. Token weights shift the learned prior: at convergence
    a class weight w adds log w to that class's logit."""
    field_weights, kind_class_weights = dict(field_weights or {}), dict(kind_class_weights or {})
    if not field_weights and not kind_class_weights:
        return None
    if set(field_weights)-set(FIELDS) or set(kind_class_weights)-set(TYPES):
        raise ValueError('Unknown loss field or kind class')
    if any(w < 0 for w in (*field_weights.values(), *kind_class_weights.values())):
        raise ValueError('Token weights must be nonnegative')
    table = torch.ones(vocab.size)
    offset = 2
    for field, size in zip(FIELDS, vocab.sizes):
        table[offset:offset+size] = float(field_weights.get(field, 1.))
        offset += size
    for kind, weight in kind_class_weights.items():
        table[vocab.token('kind', TYPES.index(kind))] *= float(weight)
    return table


def distillation_loss(logits, teacher_logits, sequence, temperature, *, group_size=4,
                      group_requests=None):
    """Hinton T^2 KL(teacher || student) over the legal support, mean per decision token, equal weight per request."""
    allowed, valid = sequence['allowed'], sequence['valid']
    keep = valid & (allowed.sum(-1) > 1)
    student = F.log_softmax(logits.float().masked_fill(~allowed, -1e9)/temperature, -1)
    teacher = F.softmax(teacher_logits.float().masked_fill(~allowed, -1e9)/temperature, -1)
    kl = F.kl_div(student, teacher, reduction='none').sum(-1)*temperature**2
    count = keep.sum(-1)
    per_request = (kl*keep).sum(-1)/count.clamp_min(1)
    if group_requests is None:
        return per_request.sum()/(count > 0).sum().clamp_min(1)
    batch = max(1, int(valid.shape[0]))
    return per_request.sum()*(group_size/batch)/max(1., float(group_requests))


def microbatch_group_context(batches, settings, onset_settings):
    """Normalization context for one 4-request exposure group split into microbatches.

    Mirrors scripts/run_local_song_baseline.microbatch_group_context: the
    complete group's active-kind request count, onset positive weight and KD
    active-request count are computed once and shared by every micro loss.
    """
    loss = settings or {}
    kind_index = FIELDS.index('kind')
    total_kind_requests = 0
    kd_requests = 0
    want_onset = (onset_settings is not None
                  and float(loss.get('onset_weight', 0.)) > 0
                  and loss.get('onset_pos_weight') is None)
    positive = negative = None
    for _ids, _inputs, sequence in batches:
        fields = sequence.get('fields')
        valid = sequence.get('valid')
        if fields is not None and valid is not None:
            valid = valid.bool()
            total_kind_requests += int(((fields == kind_index) & valid).sum(-1).gt(0).sum())
        if sequence.get('allowed') is not None and valid is not None:
            keep = valid.bool() & (sequence['allowed'].sum(-1) > 1)
            kd_requests += int(keep.sum(-1).gt(0).sum())
        if want_onset and 'onset_targets' in sequence and 'onset_valid' in sequence:
            targets = sequence['onset_targets'].float()
            if targets.ndim == 2:
                targets = targets[..., None]
            weight = sequence['onset_valid'].bool().unsqueeze(-1).float()
            p = (targets*weight).sum((0, 1))
            n = ((1-targets)*weight).sum((0, 1))
            positive = p if positive is None else positive+p
            negative = n if negative is None else negative+n
    return dict(
        type_ce_group_requests=max(total_kind_requests, 1),
        onset_pos_weight=(onset_pos_weight_from_counts(positive, negative)
                          if want_onset and positive is not None else None),
        kd_group_requests=max(kd_requests, 1),
    )


def _weighted_task(logits, sequence, settings, token_weights, aux, *,
                   type_ce_group_requests=None, onset_pos_weight=None, group_size=4):
    kwargs = dict(settings)
    if type_ce_group_requests is not None:
        if 'type_ce_group_requests' in kwargs:
            raise ValueError('type_ce_group_requests is set in both settings and arguments')
        kwargs['type_ce_group_requests'] = type_ce_group_requests
        kwargs.setdefault('type_ce_group_size', group_size)
    if onset_pos_weight is not None:
        if 'onset_pos_weight' in kwargs:
            raise ValueError('onset_pos_weight is set in both settings and arguments')
        kwargs['onset_pos_weight'] = onset_pos_weight
    terms = objective_terms(logits, sequence, aux=aux, **kwargs)
    if token_weights is None:
        return terms['total']
    valid, targets = sequence['valid'], sequence['targets']
    legal = logits.float().masked_fill(~sequence['allowed'], -1e9)
    ce = F.cross_entropy(legal.flatten(0, 1), targets.flatten(), reduction='none').view_as(valid)
    # The count stays the normalizer so a weight raises that token's share of the objective.
    weighted = ce*token_weights.to(ce.device)[targets]
    count = valid.sum(-1)
    main = ((weighted*valid).sum(-1)/count.clamp_min(1)).sum()/(count > 0).sum().clamp_min(1)
    kind = valid & (sequence['fields'] == FIELDS.index('kind'))
    kind_count = kind.sum(-1)
    per_request_type_ce = (weighted*kind).sum(-1)/kind_count.clamp_min(1)
    if type_ce_group_requests is None:
        type_ce = per_request_type_ce.sum()/(kind_count > 0).sum().clamp_min(1)
    else:
        batch = max(1, int(valid.shape[0]))
        group_requests = (type_ce_group_requests.to(device=per_request_type_ce.device,
                                                     dtype=per_request_type_ce.dtype).clamp_min(1.)
                          if torch.is_tensor(type_ce_group_requests)
                          else max(1., float(type_ce_group_requests)))
        type_ce = per_request_type_ce.sum()*(group_size/batch)/group_requests
    type_weight = settings.get('type_weight', 0.)
    return terms['total']-terms['joint_ce']-type_weight*terms['type_ce']+main+type_weight*type_ce


def evolve_loss(logits, sequence, settings, *, aux=None, token_weights=None, teacher_logits=None, kd=None,
                group_size=4, type_ce_group_requests=None, onset_pos_weight=None, kd_group_requests=None):
    """Same four-request auxiliary normalization as exposure_group_loss, then (1-alpha) task + alpha KD."""
    batch = logits.shape[0]
    if batch % group_size and batch > group_size:
        raise ValueError('Physical batch must contain complete exposure groups')
    if batch <= group_size:
        task = _weighted_task(logits, sequence, settings, token_weights, aux,
                              type_ce_group_requests=type_ce_group_requests,
                              onset_pos_weight=onset_pos_weight, group_size=group_size)
        kd_term = (None if kd is None else distillation_loss(
            logits, teacher_logits, sequence, float(kd['temperature']),
            group_size=group_size, group_requests=kd_group_requests))
    else:
        if any(value is not None for value in (type_ce_group_requests, onset_pos_weight, kd_group_requests)):
            raise ValueError('Group context applies only to one incomplete exposure-group batch')
        def rows(mapping, start):
            return None if mapping is None else {k: v[start:start+group_size] for k, v in mapping.items()}
        task = sum(_weighted_task(logits[s:s+group_size], rows(sequence, s), settings, token_weights, rows(aux, s))
                   for s in range(0, batch, group_size))/(batch//group_size)
        kd_term = (None if kd is None else sum(
            distillation_loss(logits[s:s+group_size], teacher_logits[s:s+group_size],
                              rows(sequence, s), float(kd['temperature']), group_size=group_size)
            for s in range(0, batch, group_size))/(batch//group_size))
    if kd is None:
        return task
    alpha = float(kd['alpha'])
    return (1-alpha)*task+alpha*kd_term


@torch.no_grad()
def field_ce_sums(logits, sequence):
    """(sum, count) of CE per grammar field over valid decision tokens (forced tokens excluded), for logs."""
    allowed, valid, rows = sequence['allowed'], sequence['valid'], sequence['fields']
    legal = logits.float().masked_fill(~allowed, -1e9)
    ce = F.cross_entropy(legal.flatten(0, 1), sequence['targets'].flatten(), reduction='none').view_as(valid)
    keep = valid & (allowed.sum(-1) > 1)
    return (torch.bincount(rows[keep], weights=ce[keep], minlength=len(FIELDS)),
            torch.bincount(rows[keep], minlength=len(FIELDS)))
