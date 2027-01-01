"""Official held-out teacher-forced validation shared by training and scoring.

The training runner and the standalone checkpoint evaluator both call
``evaluate_validation`` so reported CE is produced by one implementation, not
two drifting scripts. This module is read-only with respect to model weights,
optimizer state, EMA state and checkpoints.
"""
import numpy as np
import torch

from beatfcn.model.full_event_model import event_loss
from beatfcn.train.density_curve import grid_density_curve
from beatfcn.train.exposure_loader import (is_default_vocabulary, make_vocabulary,
    onset_supervision, request_sequence)
from beatfcn.train.local_panel import collate
from beatfcn.train.local_request_panel import event_request
from beatfcn.train.training_objective import onset_presence_auc


def diagnostic_density_curves(events, request, *, cell_us=100_000, curve_cell_us=2_000_000,
                              scale=16.):
    """Specified baseline / zero / shuffled curves for validation control diagnostics.

    The unconditional validation request has no intensity tokens; comparing two
    absent curves only measures the mask (always zero). Build a real target-density
    baseline and mutate only the density column while keeping every cell valid.
    """
    from beatfcn.train.counterfactual_density import achieved_density_segments
    segments = achieved_density_segments(events, request.start_us, request.end_us,
                                         cell_us=curve_cell_us)
    baseline = grid_density_curve(segments, request.start_us, request.end_us,
                                  cell_us=cell_us, scale=scale)
    zero = grid_density_curve(
        [dict(start_us=int(request.start_us), end_us=int(request.end_us), density=0.)],
        request.start_us, request.end_us, cell_us=cell_us, scale=scale)
    shuffled_intensity = np.array(baseline['intensity'], copy=True)
    if shuffled_intensity.ndim == 2 and shuffled_intensity.shape[-1] == 3:
        shuffled_intensity[:, 0] = shuffled_intensity[::-1, 0]
    else:
        shuffled_intensity = shuffled_intensity[::-1]
    shuffled = dict(intensity=shuffled_intensity,
                    intensity_times=np.array(baseline['intensity_times'], copy=True),
                    intensity_valid=np.array(baseline['intensity_valid'], copy=True))
    return baseline, zero, shuffled


def make_validation_batch(panel, plan, device):
    """Build the exact validation input batch function used by the training runner."""
    vocab = make_vocabulary(plan.get('vocabulary'))
    onset_settings = None
    if plan['config'].get('onset_head'):
        onset_settings = dict(plan.get('onset_supervision') or {})

    def panel_row(index):
        row = panel.row(index)
        if is_default_vocabulary(vocab) and onset_settings is None:
            return row
        record = panel.records[index]
        request = event_request(record['request'])
        events = panel.targets(index)
        sequence = request_sequence(panel, index, request, vocab, events=events)
        if onset_settings is not None:
            sequence = dict(sequence, **onset_supervision(panel, record, request, events,
                row['inputs'], mel_bins=int(plan['config'].get('mel_bins', 0)),
                scope=onset_settings.get('scope', 'window')))
        return dict(row, sequence=sequence)

    def collate_cpu(indices):
        inputs, sequence = collate([panel_row(i) for i in indices],
            input_shapes=plan.get('input_shapes'),
            sequence_buckets=plan.get('sequence_buckets'))
        if device == 'cuda':
            inputs = {k: v.pin_memory() if torch.is_tensor(v) else v for k, v in inputs.items()}
            sequence = {k: v.pin_memory() if torch.is_tensor(v) else v for k, v in sequence.items()}
        return inputs, sequence

    def to_device(inputs, sequence):
        return ({k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
                 for k, v in inputs.items()},
                {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
                 for k, v in sequence.items()})

    def batch(indices):
        return to_device(*collate_cpu(indices))

    return batch


def validation_enrichment(panel, plan, root=None):
    """Deterministic plan condition inputs for held-out validation.

    Matches the training input contract for charter_timing/history_context/
    alternative_context without dropout draws; returns None when off.

    Validation deliberately evaluates the context-enabled branch: history and
    alternative contexts are drawn deterministically with ``applied=True`` and
    charter timing is always present (``dropped=False``). Training still applies
    the plan's stochastic p/dropout, so validation CE measures context-on
    behaviour rather than the training mixture.
    """
    config = plan.get('config') or {}
    timing = None
    if plan.get('charter_timing') and config.get('beat_features'):
        from beatfcn.train.charter_timing import ChartTimingTable, normalize_charter_timing
        timing = ChartTimingTable.from_settings(normalize_charter_timing(plan['charter_timing']), root=root)
    history = None
    if plan.get('history_context') is not None and plan.get('history_context') is not False:
        from beatfcn.train.history_context import normalize_history_context
        history = normalize_history_context(plan['history_context'])
    alternative = None
    siblings = None
    if plan.get('alternative_context') is not None and plan.get('alternative_context') is not False:
        from beatfcn.train.alternative_context import SiblingIndex, normalize_alternative_context
        alternative = normalize_alternative_context(plan['alternative_context'])
        siblings = SiblingIndex(panel, split='val')
    if timing is None and history is None and alternative is None:
        return None
    seed = int(plan.get('seed', 0))
    from beatfcn.train.counterfactual_exposure import phrase_condition_key
    charts = list(getattr(panel, 'charts', ()) or ())
    condition_keys = {}

    def condition_key(index):
        if index not in condition_keys:
            record = panel.records[index]
            chart_index = record.get('chart_index')
            chart = (charts[chart_index] if isinstance(chart_index, int)
                     and 0 <= chart_index < len(charts) else None)
            key = phrase_condition_key(record, chart)
            condition_keys[index] = index if key is None else int(key)
        return condition_keys[index]

    def enrich(index, row, inputs):
        record = panel.records[index]
        request = event_request(record['request'])
        mel_times = inputs.get('mel_times')
        batched = torch.is_tensor(mel_times) and mel_times.ndim == 2
        if batched and int(mel_times.shape[0]) != 1:
            raise ValueError('validation_enrichment expects a single-request batch')
        history_sources = ()
        if history is not None:
            from beatfcn.train.history_context import (chart_arrays, draw_history,
                history_sources as build_history)
            draw = draw_history(history, seed, condition_key(index), 0)
            draw['applied'] = True
            history_sources, _ = build_history(chart_arrays(panel, record['chart_index']), request,
                draw, history, chart_id=record.get('chart_id', str(record['chart_index'])),
                audio_sha256=record['audio_sha256'])
        alternative_sources = ()
        if alternative is not None:
            from beatfcn.train.alternative_context import alternative_source, draw_alternative
            draw = draw_alternative(alternative, seed, condition_key(index), 0)
            draw['applied'] = True
            source, _ = alternative_source(siblings, request, record, draw, alternative)
            alternative_sources = (source,) if source is not None else ()
        device = next((value.device for value in inputs.values() if torch.is_tensor(value)), None)
        if history_sources or alternative_sources:
            from beatfcn.train.alternative_context import reference_inputs_with_alternative
            max_rows = 4096 + (alternative['max_reference_rows'] if alternative is not None else 0)
            reference, _ = reference_inputs_with_alternative(request, record, history_sources,
                alternative_sources, max_rows=max_rows)
            for key, value in reference.items():
                if batched:
                    value = np.asarray(value)[None]
                if device is not None:
                    dtype = torch.bool if key.endswith('_valid') else torch.float32
                    value = torch.as_tensor(value, device=device, dtype=dtype)
                inputs[key] = value
        if timing is not None:
            from beatfcn.train.charter_timing import attach_window_beat
            mel_times_np = np.asarray(inputs['mel_times'].detach().cpu())
            mel_valid_np = (np.asarray(inputs['mel_valid'].detach().cpu())
                            if 'mel_valid' in inputs else None)
            if batched:
                cpu = {'mel_times': mel_times_np[0]}
                if mel_valid_np is not None:
                    cpu['mel_valid'] = mel_valid_np[0]
                attach_window_beat(cpu, timing, record.get('chart_id'),
                    request.start_us, dropped=False)
                value = torch.as_tensor(cpu['beat'][None], device=device, dtype=torch.float32)
            else:
                cpu = {'mel_times': mel_times_np}
                if mel_valid_np is not None:
                    cpu['mel_valid'] = mel_valid_np
                attach_window_beat(cpu, timing, record.get('chart_id'),
                    request.start_us, dropped=False)
                value = torch.as_tensor(cpu['beat'], device=device, dtype=torch.float32)
            inputs['beat'] = value
        return inputs
    return enrich


@torch.no_grad()
def evaluate_validation(model, panel, plan, *, device, batch, ema=None, root=None):
    """Return one training-report-compatible validation point.

    ``batch(indices)`` must return the same inputs/sequence tensors as training.
    ``plan['validation_indices']`` selects the held-out windows. The function
    only runs forward passes; it never touches gradients, optimizer state or
    EMA weights beyond the read-only swap used for the EMA score.
    """
    onset_settings = (dict(plan.get('onset_supervision') or {})
                      if plan['config'].get('onset_head') else None)
    enrich = validation_enrichment(panel, plan, root=root)

    def teacher_inputs(index):
        row = panel.records[index]
        if row['split'] != 'val' or np.asarray(row['controls'])[:, 2].any():
            raise ValueError('Diagnostic validation contains training or hidden condition input')
        inp, sequence = batch([index])
        if enrich is not None:
            inp = enrich(index, row, inp)
        if 'intensity' not in inp:
            req = event_request(row['request'])
            inp = dict(inp)
            curve = grid_density_curve([], req.start_us, req.end_us,
                cell_us=int(plan.get('counterfactual_cell_us', 100_000)), scale=16.)
            inp.update({key: torch.as_tensor(value)[None].to(device)
                        for key, value in curve.items()})
        return row, inp, sequence

    model.eval()
    values = []
    for index in plan['validation_indices']:
        row, inp, sequence = teacher_inputs(index)
        onset_auc = None
        if onset_settings is not None:
            logits, aux = model(inp, sequence, return_aux=True)
            onset_auc = onset_presence_auc(aux, sequence)
        else:
            logits = model(inp, sequence)
        loss = event_loss(logits, sequence)
        diagnostics = {} if onset_auc is None else dict(onset_auc=onset_auc)
        intensity = inp.get('intensity')
        if intensity is not None:
            request = event_request(row['request'])
            baseline_curve, zero_curve, shuffled_curve = diagnostic_density_curves(
                panel.targets(index), request,
                cell_us=int(plan.get('counterfactual_cell_us', 100_000)),
                curve_cell_us=int(plan.get('counterfactual_curve_cell_us', 2_000_000)),
                scale=16.)

            def with_curve(curve):
                data = dict(inp)
                for key, value in curve.items():
                    data[key] = torch.as_tensor(value)[None].to(device)
                return data

            baseline_loss = float(event_loss(model(with_curve(baseline_curve), sequence), sequence))
            zero_loss = float(event_loss(model(with_curve(zero_curve), sequence), sequence))
            shuffled_loss = float(event_loss(model(with_curve(shuffled_curve), sequence), sequence))
            diagnostics.update(curve_baseline_ce=baseline_loss,
                zero_curve_ce=zero_loss, shuffled_curve_ce=shuffled_loss,
                delta_zero=zero_loss-baseline_loss,
                delta_shuffled=shuffled_loss-baseline_loss)
        values.append(dict(index=index, mode=row['mode'], component=row['component'],
                           chart_id=row['chart_id'], request_ce=float(loss), **diagnostics))
    if ema is not None and plan.get('ema', {}).get('evaluate', True):
        # Same unconditional teacher-forced requests with the EMA weights.
        with ema.swapped():
            for value in values:
                _, inp, sequence = teacher_inputs(value['index'])
                value['ema_request_ce'] = float(event_loss(model(inp, sequence), sequence))
    control = {}
    for key in ('delta_zero', 'delta_shuffled'):
        present = [r[key] for r in values if key in r]
        if present:
            control[key] = float(np.mean(present))
    return dict(
        val=values,
        mode_val_ce={mode: float(np.mean([r['request_ce'] for r in values if r['mode'] == mode]))
                     for mode in ('phira', 'mania_4k') if any(r['mode'] == mode for r in values)},
        mode_ema_val_ce=({mode: float(np.mean([r['ema_request_ce'] for r in values
                                               if r['mode'] == mode]))
                          for mode in ('phira', 'mania_4k')
                          if any(r['mode'] == mode for r in values)}
                         if values and 'ema_request_ce' in values[0] else None),
        onset_auc=(float(np.mean([r['onset_auc'] for r in values
                                  if r.get('onset_auc') is not None]))
                   if any(r.get('onset_auc') is not None for r in values) else None),
        control_response=control or None,
        scope='teacher-forced midpoint requests; control response vs target-density '
              'baseline curve (zero/shuffled specified); not product generation')
