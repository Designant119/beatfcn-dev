"""Official held-out validation scoring for one saved training checkpoint.

This is an evaluation-only entry point: it loads the full checkpoint without
changing it and calls the same ``evaluate_validation`` implementation used by
``scripts.run_local_song_baseline``. No training, optimizer step or backward
pass runs. Use ``--validation-from-plan`` to score two checkpoints on the exact
same validation_indices list (the referenced plan must use the same tape).

Example:
  python -m scripts.evaluate_local_song_checkpoint \
    --plan plans/v1-a-stage2-plan.json \
    --checkpoint runs/v1-a-checkpoints/step-1920.pt \
    --validation-from-plan plans/v1-shared-validation-plan.json \
    --output runs/v1-a-official-validation.json --device cuda --overwrite
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from beatfcn.model import features as FE
from beatfcn.model.full_event_model import FullEventConfig, FullEventModel
from beatfcn.train.checkpoint_resume import file_sha
from beatfcn.train.ema import ParameterEMA
from beatfcn.train.exposure_loader import make_vocabulary
from beatfcn.train.heldout_evaluation import evaluate_validation, make_validation_batch
from beatfcn.train.training_panel import build_training_panel


def _resolved_plan_path(root, value):
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = root / path
    return path.resolve()


def _plan_tape_sha(root, plan):
    tape = plan.get('tape')
    if not tape:
        raise ValueError('Plan has no tape path')
    path = _resolved_plan_path(root, tape)
    if not path.is_file():
        raise FileNotFoundError('Plan tape is missing: ' + str(path))
    return file_sha(path)


def validate_checkpoint_halo(plan, saved):
    saved_halo = (saved.get('progress') or {}).get('halo_us')
    if FE.resolve_halo_us(saved_halo) != FE.resolve_halo_us(plan.get('halo_us')):
        raise ValueError('Checkpoint halo_us disagrees with the plan')


def validation_indices_for(plan, *, root, validation_from_plan=None):
    """Return the validation indices, optionally borrowed from another plan."""
    indices = plan.get('validation_indices')
    selection = plan.get('validation_selection')
    source = None
    if validation_from_plan is not None:
        reference_path = Path(validation_from_plan).expanduser().resolve()
        if not reference_path.is_file():
            raise FileNotFoundError('Validation reference plan is missing: ' + str(reference_path))
        reference = json.loads(reference_path.read_text(encoding='utf-8'))
        if _plan_tape_sha(root, reference) != _plan_tape_sha(root, plan):
            raise ValueError('Validation reference plan uses a different tape digest')
        indices = reference.get('validation_indices')
        selection = reference.get('validation_selection')
        source = dict(path=str(reference_path), sha256=file_sha(reference_path))
    if not isinstance(indices, list) or not indices:
        raise ValueError('Validation indices are missing or empty')
    if any(not isinstance(index, int) or isinstance(index, bool) for index in indices):
        raise ValueError('Validation indices must be integers')
    return list(indices), selection, source


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--plan', type=Path, required=True,
                        help='exact plan JSON that produced the checkpoint')
    parser.add_argument('--checkpoint', type=Path, required=True,
                        help='full step-*.pt checkpoint')
    parser.add_argument('--output', type=Path, required=True,
                        help='destination JSON for the official validation report')
    parser.add_argument('--validation-from-plan', type=Path, default=None,
                        help='optional plan whose validation_indices should be used; must share the tape')
    parser.add_argument('--root', type=Path, default=ROOT,
                        help='repository/data root (default: this checkout)')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args(argv)

    root = args.root.expanduser().resolve()
    plan_path = args.plan.expanduser().resolve()
    checkpoint_path = args.checkpoint.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    if not plan_path.is_file():
        raise FileNotFoundError('Plan is missing: ' + str(plan_path))
    if not checkpoint_path.is_file():
        raise FileNotFoundError('Checkpoint is missing: ' + str(checkpoint_path))
    if checkpoint_path.name.startswith('light-'):
        raise ValueError('Official evaluation needs a full checkpoint, not a light checkpoint')
    if output_path.exists() and not args.overwrite:
        raise FileExistsError('Output exists; pass --overwrite to replace: ' + str(output_path))

    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    plan_sha = file_sha(plan_path)
    checkpoint_sha = file_sha(checkpoint_path)
    saved = torch.load(checkpoint_path, map_location='cpu', weights_only=False, mmap=True)
    if not isinstance(saved, dict) or not saved.get('model'):
        raise ValueError('Checkpoint has no full model state')
    if saved.get('plan_sha256') != plan_sha:
        raise ValueError('Checkpoint was not produced by the exact --plan file')
    validate_checkpoint_halo(plan, saved)
    config = FullEventConfig(**plan['config'])
    from beatfcn.train.checkpoint_resume import config_matches
    if not config_matches(saved.get('config'), asdict(config)):
        raise ValueError('Checkpoint model config disagrees with plan')
    vocab = make_vocabulary(plan.get('vocabulary'))
    from beatfcn.train.exposure_loader import checkpoint_vocabulary_matches
    if not checkpoint_vocabulary_matches(saved, vocab):
        raise ValueError('Checkpoint vocabulary disagrees with plan')
    accum = int(plan.get('accum_steps', 1))
    updates = int(saved['updates'])
    if updates % accum:
        raise ValueError('Checkpoint is not a complete optimizer boundary')

    indices, selection, validation_source = validation_indices_for(plan,
        root=root, validation_from_plan=args.validation_from_plan)
    evaluation_plan = dict(plan, validation_indices=indices, validation_selection=selection)
    panel = build_training_panel(root, plan)
    for index in indices:
        if not 0 <= index < len(panel.records):
            raise ValueError('Validation index out of range: %r' % (index,))
        if panel.records[index].get('split') != 'val':
            raise ValueError('Validation index is not a held-out validation window: %r' % (index,))

    model = FullEventModel(config, vocab).to(args.device)
    model.load_state_dict(saved['model'], strict=True)
    ema = None
    if plan.get('ema'):
        if not saved.get('ema'):
            raise ValueError('Plan enables EMA but checkpoint lacks EMA state')
        ema = ParameterEMA(model, float(plan['ema'].get('decay', .999)))
        ema.load_state_dict(saved['ema'], model)
    progress = saved.get('progress') or {}
    valid_tokens = int(progress.get('valid_tokens', 0))
    requests = int(progress.get('requests', 0))
    del saved
    model.eval()

    batch = make_validation_batch(panel, plan, args.device)
    started = time.monotonic()
    point = evaluate_validation(model, panel, evaluation_plan,
        device=args.device, batch=batch, ema=ema, root=root)
    elapsed = time.monotonic() - started
    point = dict(step=updates, valid_tokens=valid_tokens, requests=requests, **point)
    report = dict(
        id=plan.get('id'),
        schema='official-heldout-validation-v1',
        evaluator='beatfcn.train.heldout_evaluation.evaluate_validation',
        plan=dict(path=str(plan_path), sha256=plan_sha),
        checkpoint=dict(path=str(checkpoint_path), sha256=checkpoint_sha,
                        updates=updates, optimizer_updates=updates // accum),
        validation=dict(indices=indices, selection=selection, source=validation_source),
        curve=[point],
        evaluation_s=elapsed,
        complete=True,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + '.tmp')
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                         encoding='utf-8')
    temporary.replace(output_path)
    print(json.dumps(dict(phase='official_validation_complete', output=str(output_path),
        checkpoint_updates=updates, optimizer_updates=updates // accum,
        validation_count=len(indices), mode_val_ce=point.get('mode_val_ce'),
        mode_ema_val_ce=point.get('mode_ema_val_ce')), ensure_ascii=False))
    return report


if __name__ == '__main__':
    main()
