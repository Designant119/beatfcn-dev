"""Generate reference / shuffled / zero intensity arms from one checkpoint.

No training.  Used for control-response evaluation: the same checkpoint and the
same songs, only the intensity condition changes.
"""
import argparse
import json
from pathlib import Path

import torch

from beatfcn.model.full_event_model import FullEventConfig, FullEventModel
from beatfcn.model.local_song_rollout import generate_complete_songs
from beatfcn.train.intensity_curve import audio_intensity_curve

ROOT = Path(__file__).resolve().parents[1]


def build_model(plan, saved, *, plan_sha256=None):
    from dataclasses import asdict
    from beatfcn.model import features as FE
    from beatfcn.train.checkpoint_resume import config_matches
    from beatfcn.train.exposure_loader import checkpoint_vocabulary_matches, make_vocabulary
    if plan_sha256 is not None and saved.get('plan_sha256') != plan_sha256:
        raise ValueError('Checkpoint was not produced by the exact plan')
    config = FullEventConfig(**plan['config'])
    if not config_matches(saved.get('config'), plan.get('config')):
        raise ValueError('Checkpoint model config disagrees with the plan')
    vocab = make_vocabulary(plan.get('vocabulary'))
    if not checkpoint_vocabulary_matches(saved, vocab):
        raise ValueError('Checkpoint vocabulary disagrees with the plan')
    saved_halo = (saved.get('progress') or {}).get('halo_us')
    if FE.resolve_halo_us(saved_halo) != FE.resolve_halo_us(plan.get('halo_us')):
        raise ValueError('Checkpoint halo_us disagrees with the plan')
    model = FullEventModel(config, vocab)
    model.load_state_dict(saved['model'])
    return model


def build_panel(plan, root=ROOT):
    """Build the same versioned panel the training/evaluation runner uses.

    In particular, train-only mel normalization and the plan data contract must
    not be skipped here: the control arms have to see the exact input layout of
    the checkpoint being scored.
    """
    from beatfcn.train.training_panel import build_training_panel
    return build_training_panel(root, plan)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--arms', default='reference,shuffle,zero')
    parser.add_argument('--limit', type=int, default=20)
    parser.add_argument('--device', default=None)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    device = args.device or ('cuda' if torch.cuda.is_available() else
        'mps' if torch.backends.mps.is_available() else 'cpu')
    panel = build_panel(plan, ROOT)
    records = json.loads((ROOT / plan['evaluation20']).read_text())['records'][:args.limit]
    songs = [dict(chart_id=row['chart_id'], audio_sha256=row['audio_sha256'],
                  mode=row['mode'],
                  duration_us=panel.features.records[row['audio_sha256']]['duration_us'])
             for row in records]
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    from beatfcn.train.checkpoint_resume import file_sha
    model = build_model(plan, saved, plan_sha256=file_sha(args.plan))
    model.to(device).eval()
    settings = plan.get('reference_intensity') or plan.get('intensity') or {}
    cell_us = int(settings.get('cell_us', 500_000))
    scale = float(settings.get('scale', 16.0))
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for arm in args.arms.split(','):
        arm = arm.strip()
        if arm not in ('reference', 'shuffle', 'zero'):
            raise ValueError('Unknown arm: ' + arm)
        arm_dir = args.out / arm
        arm_dir.mkdir(parents=True, exist_ok=True)
        def progress(song):
            path = arm_dir / (song['chart_id'].replace(':', '-') + '.json')
            path.write_text(json.dumps(song, ensure_ascii=False, indent=1) + '\n')
        provider = lambda audio, start, end: audio_intensity_curve(
            panel.features, audio, start, end, cell_us=cell_us, scale=scale, mode=arm)
        generated = generate_complete_songs(model, panel.features, songs, device=device,
            batch_size=plan['generation_batch_size'], token_cap=plan['generation_token_cap'],
            max_wall_s=plan['max_generation_wall_s'], history_reference=False,
            on_progress=progress, input_shapes=plan.get('input_shapes'),
            intensity_provider=provider)
        summary[arm] = dict(complete=generated['complete'], wall_s=generated['wall_s'],
            songs=[dict(chart_id=s['chart_id'], complete=s['complete'],
                        failure=s['failure'], events=len(s['events']),
                        cores=len(s['cores'])) for s in generated['songs']])
        (args.out / f'{arm}-summary.json').write_text(
            json.dumps(summary[arm], ensure_ascii=False, indent=1) + '\n')
        print(json.dumps(summary[arm], ensure_ascii=False), flush=True)
    (args.out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1) + '\n')


if __name__ == '__main__':
    main()
