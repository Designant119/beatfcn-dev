"""Export a deployable model file from a training checkpoint.

Keeps only what inference needs: config, vocabulary, the chosen weights (EMA by
default) and provenance (source checkpoint SHA, plan SHA, update count). No
optimizer state. Verifies the export loads into FullEventModel and reproduces
the source weights exactly.

  .venv/bin/python -m scripts.export_final_model --checkpoint step-X.pt --plan plan.json \
      --out final/beatfcn-final.pt [--weights ema]
"""
import argparse
import hashlib
import json
import os
from pathlib import Path


def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 24), b''):
            digest.update(block)
    return digest.hexdigest()


def validate_plan_binding(saved, plan, plan_sha, *, allow_legacy_plan_window=False):
    """Reject exporting a checkpoint with a plan that did not produce it.

    ``beatfcn.evolve-checkpoint.v1`` files have no plan_sha256/progress and surgery
    may change the model config, so their vocabulary layout and saved
    window/halo/base-plan metadata (when present) are checked against the plan;
    legacy metadata-less evolve files keep the vocabulary-only check with a warning.
    """
    import warnings
    from beatfcn.model.full_event_codec import EventVocabulary
    from beatfcn.train.checkpoint_resume import (config_matches, evolve_checkpoint_has_metadata,
        validate_evolve_checkpoint_metadata)

    evolved = saved.get('schema') == 'beatfcn.evolve-checkpoint.v1'
    if not evolved:
        if saved.get('plan_sha256') != plan_sha:
            raise SystemExit('Checkpoint was not produced by the exact --plan file')
        if not config_matches(saved.get('config'), plan.get('config')):
            raise SystemExit('Checkpoint model config disagrees with the plan')
    from beatfcn.train.exposure_loader import checkpoint_vocabulary_matches
    if not checkpoint_vocabulary_matches(saved, plan.get('vocabulary')):
        raise SystemExit('Checkpoint vocabulary disagrees with the plan')
    if evolved:
        if evolve_checkpoint_has_metadata(saved):
            try:
                validate_evolve_checkpoint_metadata(saved, plan, plan_sha, allow_base_override=True)
            except ValueError as exc:
                raise SystemExit(str(exc)) from None
        else:
            if not allow_legacy_plan_window:
                raise SystemExit(
                    'Legacy evolve checkpoint has no window_mode/halo_us/base_plan_sha256 '
                    'metadata; cannot verify --plan against it. Use a checkpoint with metadata '
                    'or pass --allow-legacy-plan-window to explicitly adopt --plan window/halo values')
            warnings.warn('Legacy evolve checkpoint has no window_mode/halo_us/'
                          'base_plan_sha256 metadata; adopting --plan window/halo values '
                          'because --allow-legacy-plan-window was passed',
                          RuntimeWarning, stacklevel=2)
        if saved.get('halo_us') is not None:
            return int(saved['halo_us'])
    halo_us = 4_000_000 if plan.get('halo_us') is None else int(plan['halo_us'])
    if not evolved:
        saved_halo = (saved.get('progress') or {}).get('halo_us')
        saved_halo = 4_000_000 if saved_halo is None else int(saved_halo)
        if saved_halo != halo_us:
            raise SystemExit('Checkpoint halo_us disagrees with the plan')
    return halo_us


def main():
    import torch
    from beatfcn.model.full_event_codec import EventVocabulary
    from beatfcn.model.full_event_model import FullEventConfig, FullEventModel
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--weights', choices=('ema', 'raw'), default='ema')
    p.add_argument('--allow-legacy-plan-window', action='store_true',
                   help='explicitly adopt --plan window_mode/halo_us for an old evolve checkpoint '
                        'that lacks window/halo metadata (default: reject)')
    p.add_argument('--trained-core-us', type=int, default=0,
                   help='core length (us) these weights were trained on; written to provenance '
                        'so a decoder never widens a short-window model')
    a = p.parse_args()
    saved = torch.load(a.checkpoint, map_location='cpu', weights_only=False, mmap=True)
    from beatfcn.train.exposure_loader import checkpoint_weights
    try:
        state = checkpoint_weights(saved, a.weights)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    config, vocabulary = saved['config'], saved.get('vocabulary', {})
    model = FullEventModel(FullEventConfig(**config), EventVocabulary(**vocabulary))
    model.load_state_dict(state, strict=True)
    plan = json.loads(a.plan.read_text())
    plan_sha = sha(a.plan)
    halo_us = validate_plan_binding(saved, plan, plan_sha,
                                    allow_legacy_plan_window=a.allow_legacy_plan_window)
    base_plan_halo_us = 4_000_000 if plan.get('halo_us') is None else int(plan['halo_us'])
    halo_us_overridden = int(halo_us) != base_plan_halo_us
    window_mode = saved.get('window_mode') or ('request' if plan.get('request_window') else 'legacy')
    accum = int(plan.get('accum_steps', 1))
    if saved.get('schema') == 'beatfcn.evolve-checkpoint.v1':
        optimizer_updates = int(saved.get('updates', 0))
        exposure_steps = optimizer_updates * accum
    else:
        exposure_steps = saved.get('updates')
        optimizer_updates = saved.get('updates', 0) // accum

    def tape_longest_us():
        """Longest request in the plan's training tape, or 0 when it is unreadable."""
        tape = plan.get('tape')
        if not tape:
            return 0
        path = Path(tape)
        if not path.is_absolute():
            path = a.plan.parent/path
        if not path.is_file():
            return 0
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            return 0
        best = int(data.get('longest_request_us') or 0)
        for chart in data.get('charts', []):
            for q in chart.get('requests', []):
                r = q.get('request') or {}
                best = max(best, int(r.get('end_us', 0))-int(r.get('start_us', 0)))
        return best

    export = dict(
        schema='beatfcn.final-model.v1', config=config, vocabulary=vocabulary,
        weights=a.weights, model={k: v.detach().clone() for k, v in model.state_dict().items()},
        parameters=sum(t.numel() for t in model.parameters()),
        provenance=dict(source_checkpoint=str(a.checkpoint), source_sha256=sha(a.checkpoint),
                        plan=str(a.plan), plan_sha256=plan_sha, plan_id=plan.get('id'),
                        exposure_steps=exposure_steps,
                        optimizer_updates=optimizer_updates,
                        ema=dict(decay=saved['ema'].get('decay'), updates=saved['ema'].get('updates'))
                        if saved.get('ema') else None,
                        tape=plan.get('tape'), mel_normalization=plan.get('mel_normalization'),
                        window_mode=window_mode,
                        halo_us=halo_us,
                        # The plan file is the base plan; record its halo and
                        # whether the checkpoint's validated effective halo is
                        # a spec override, so decoders can use the base plan
                        # while still rejecting a modified plan file by SHA.
                        base_plan_halo_us=base_plan_halo_us,
                        halo_us_overridden=halo_us_overridden,
                        halo_us_source='spec_override' if halo_us_overridden else 'plan',
                        # The core length the weights actually saw. Without it a decoder cannot
                        # tell an 8 s checkpoint from one trained on whole phrases, and widening
                        # blindly turns a short-window model into a near-empty chart.
                        trained_core_us=int(a.trained_core_us or tape_longest_us()
                                            or plan.get('core_us')
                                            or os.environ.get('BEATFCN_CORE_US') or 8_000_000)))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = a.out.with_suffix('.tmp')
    torch.save(export, temporary)
    temporary.replace(a.out)
    check = torch.load(a.out, map_location='cpu', weights_only=False)
    reloaded = FullEventModel(FullEventConfig(**check['config']), EventVocabulary(**check['vocabulary']))
    reloaded.load_state_dict(check['model'], strict=True)
    exact = all(torch.equal(reloaded.state_dict()[k], state[k].to(reloaded.state_dict()[k].dtype)) for k in state)
    if not exact:
        raise SystemExit('Exported weights do not reproduce the source state')
    print(json.dumps(dict(out=str(a.out), sha256=sha(a.out), bytes=a.out.stat().st_size,
                          parameters=export['parameters'], weights=a.weights,
                          optimizer_updates=export['provenance']['optimizer_updates']), indent=1))


if __name__ == '__main__':
    main()
