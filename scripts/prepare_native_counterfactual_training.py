"""Freeze a native-tape counterfactual-density plan; variants are built in the loader.

Exposure (counterfactual-exposure-v2, see beatfcn/train/counterfactual_exposure.py):
per-epoch seeded permutation of all train requests; each (request, epoch) draws
a treatment from --treatment-mix (default native 50%, x0.5/x1.5/x2.0 15% each,
x0 5%) as a stratified per-request deck, and frozen condition dropout. Every
sample is conditioned on its own actual target (2 s achieved-density curve +
recomputed window controls), with dropout so the unconditional mode is trained.

Budget: --optimizer-updates is the intended number of optimizer updates; the
exposure holds exactly updates*accum_steps steps, so the cosine learning-rate
schedule (computed by the runner over optimizer updates) actually decays
within the run. The old fixed 300000-step exposure (18750 updates at
accum 16) kept the LR near its peak for the ~2000 updates a run really lasts.
"""
import argparse
import copy
import hashlib
import json
import re
from pathlib import Path

from beatfcn.data_prep.tape import resolve_features_dir, resolve_tape
from beatfcn.train.checkpoint_resume import validate_stage_parent
from beatfcn.train.counterfactual_exposure import (DEFAULT_CONDITION_DROPOUT,
    DEFAULT_CURVE_CELL_US, DEFAULT_TREATMENT_MIX, FORMAT as EXPOSURE_FORMAT,
    build_exposure, exposure_summary, normalize_dropout, normalize_mix, phrase_key_map,
    select_validation)
from beatfcn.train.training_panel import build_training_panel

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT/'reports/data-contract-v2-final'
CONDITION_SOURCE = ('own actual (edited) target: 2 s achieved-density curve + '
                    'recomputed 8x6 controls')
CODE = ('scripts/run_local_song_baseline.py', 'scripts/prepare_native_counterfactual_training.py',
        'beatfcn/train/checkpoint_resume.py',
        'beatfcn/train/exposure_loader.py', 'beatfcn/train/counterfactual_density.py',
        'beatfcn/train/counterfactual_exposure.py', 'beatfcn/train/ema.py',
        'beatfcn/train/heldout_evaluation.py', 'beatfcn/train/local_request_panel.py',
        'beatfcn/train/training_panel.py', 'beatfcn/train/mert_panel.py',
        'beatfcn/train/mert_features.py', 'beatfcn/train/worker_cache.py',
        'beatfcn/train/mel_normalization.py',
        'beatfcn/train/local_panel.py', 'beatfcn/train/density_curve.py',
        'beatfcn/train/event_conditions.py', 'beatfcn/events/controls.py',
        'beatfcn/train/training_objective.py', 'beatfcn/model/full_event_codec.py',
        'beatfcn/model/full_event_model.py', 'beatfcn/model/features.py')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def key(path):
    """Repo-relative key when the file lives under ROOT, else the absolute path."""
    path = Path(path)
    path = path if path.is_absolute() else (ROOT/path)
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def parse_json(value, default):
    return copy.deepcopy(default) if value is None else json.loads(value)


def resolve_checkpoint_cadence(updates, requested=None):
    """Full-checkpoint cadence in optimizer updates for this stage.

    Default is 500 updates, capped at half the stage so a stage always gets an
    intermediate full checkpoint (e.g. 480 updates -> every 240). An explicit
    cadence larger than or equal to the stage would only ever fire on the final
    update, which the runner already saves separately, so reject it instead of
    pretending mid-stage recovery exists.
    """
    updates = int(updates)
    if requested is None:
        return min(500, max(1, updates // 2))
    cadence = int(requested)
    if cadence < 0:
        raise ValueError('checkpoint_every_updates must be nonnegative')
    if cadence > 0 and cadence >= updates:
        raise ValueError(f'checkpoint_every_updates={cadence} must be smaller than optimizer updates={updates} '
                         'so the stage writes an intermediate full checkpoint')
    return cadence


def budget(args):
    """Exposure steps for the intended number of optimizer updates."""
    accum = int(args.accum_steps)
    if accum < 1:
        raise ValueError('accum_steps must be positive')
    if args.optimizer_updates is not None:
        if args.steps is not None:
            raise ValueError('Give --optimizer-updates or legacy --steps, not both')
        updates = int(args.optimizer_updates)
    elif args.steps is not None:
        if args.steps % accum:
            raise ValueError('Legacy --steps must be a multiple of accum_steps')
        updates = args.steps // accum
    else:
        raise ValueError('Declare the intended budget with --optimizer-updates')
    if updates < 2:
        raise ValueError('At least two optimizer updates are required')
    return updates, updates * accum


BENCHMARK_CODE = ('beatfcn/train/periodic_requirements.py', 'beatfcn/train/learning_evaluation.py',
                  'beatfcn/train/audio_dependence.py', 'beatfcn/train/requirement_diagnostics.py',
                  'beatfcn/model/full_event_generate.py')
BENCHMARK_READOUTS = [dict(name='sample_t1', temperature=1., top_p=None, seeds=[0, 1, 2, 3]),
                      dict(name='greedy')]


def benchmark_settings(args, tape, *, ema):
    """plan['benchmark_v2'] (periodic_requirements.PERIODIC_PLAN_KEYS) or None.

    Defaults: every 250 optimizer updates; teacher audio-dependence screen +
    4-seed T=1 per-row sampling + greedy; EMA weights when EMA is on. The
    frozen panels must belong to the same tape (tape_sha256), else no screen
    is planned (an explicit --benchmark-dir that does not match is an error).
    """
    if not args.benchmark_every_updates:
        return None, 'disabled (--benchmark-every-updates 0)'
    explicit = args.benchmark_dir is not None
    directory = Path(args.benchmark_dir) if explicit else Path('reports/benchmark-v2')/Path(tape).parent.name
    teacher, generation = directory/'teacher-panel.json', directory/'generation-panel.json'
    absolute = lambda p: p if p.is_absolute() else ROOT/p
    problem = None
    if not (absolute(teacher).is_file() and absolute(generation).is_file()):
        problem = f'no frozen benchmark panels in {directory} (scripts/freeze_benchmark_v2.py)'
    else:
        tape_sha = digest(absolute(Path(tape)))
        for path in (teacher, generation):
            if json.loads(absolute(path).read_text()).get('tape_sha256') != tape_sha:
                problem = f'{path} was frozen from a different tape'
    if problem:
        if explicit:
            raise ValueError(problem)
        return None, problem
    return dict(every_optimizer_updates=int(args.benchmark_every_updates),
        max_wall_s=float(args.benchmark_max_wall_s), minimum_wall_s=60., teacher_fraction=.35,
        teacher_protocol=key(teacher), teacher_protocol_sha256=digest(absolute(teacher)),
        generation_protocol=key(generation), generation_protocol_sha256=digest(absolute(generation)),
        history_dir=f'reports/benchmark-v2/runs/{args.name}',
        latest_output=f'reports/benchmark-v2/runs/{args.name}/latest.json',
        readouts=copy.deepcopy(BENCHMARK_READOUTS), token_budget_factor=2., max_batch_rows=32,
        teacher_batch_size=8, base_seed=20261101, weights='ema' if ema else 'raw'), None


def every(updates, accum):
    """Exposure-step cadence for a cadence in optimizer updates (0 disables)."""
    return int(updates) * accum if updates else 0


def resolve_halo_range(base, halo_us, halo_min_us=None, halo_max_us=None):
    """Resolve optional training halo range without overriding base-plan settings."""
    from beatfcn.train.exposure_loader import normalize_halo_range
    base_range = normalize_halo_range(base.get('halo_range_us'))
    if halo_min_us is None and halo_max_us is None:
        return base_range
    fallback = base_range or (1_000_000, 12_000_000)
    resolved = normalize_halo_range([
        int(halo_min_us if halo_min_us is not None else fallback[0]),
        int(halo_max_us if halo_max_us is not None else fallback[1])])
    if resolved == (int(halo_us), int(halo_us)):
        return None
    return resolved


MODE_SLOTS = ('phira', 'mania_4k')


def mode_ratio_weights(records, train, ratio='3:1'):
    """把 phira:mania_4k 的槽位配比（默认 3:1）换算成 build_exposure 的 mode_weights。

    训练一步固定 4 个请求槽位。直接按数据集里的请求数均匀抽，比例由语料大小决定；
    这里按期望占比反推每首歌的重复权重，让 4 个槽位长期维持 3:1。
    """
    parts = str(ratio).replace(' ', '').split(':')
    if len(parts) != 2:
        raise ValueError('mode ratio must look like "3:1" (phira:mania_4k)')
    try:
        wanted = {mode: int(part) for mode, part in zip(MODE_SLOTS, parts)}
    except ValueError:
        raise ValueError('mode ratio counts must be integers')
    counts = {}
    for index in train:
        mode = records[index]['mode']
        if mode not in MODE_SLOTS:
            raise ValueError(f'Unknown training mode {mode!r}; expected one of {MODE_SLOTS}')
        counts[mode] = counts.get(mode, 0) + 1
    if any(value < 0 for value in wanted.values()):
        raise ValueError('mode ratio counts must be nonnegative')
    missing = [mode for mode in MODE_SLOTS if wanted[mode] > 0 and mode not in counts]
    if missing:
        raise ValueError(f'train pool lacks {missing}, required by explicit mode ratio {ratio!r}; '
                         'refusing to silently degenerate the production mix. '
                         'For a Phira-only corpus pass --mode-ratio 1:0 (or recipe mode_ratio "1:0").')
    total = sum(wanted[mode] for mode in counts)
    if total <= 0:
        raise ValueError('mode ratio gives no slots to the modes present in the train pool')
    n_total = sum(counts.values())
    return {mode: wanted[mode] / total * n_total / counts[mode] for mode in sorted(counts)}


def verify_feature_admission(features_root, audios):
    """Reopen every tape song's feature folder with the full extract contract.

    A receipt alone is not evidence: the receipt closure, file hashes, shapes,
    dtypes, finiteness and physical clocks are all checked before admitting
    a production plan. Returns a list of {audio_sha256, error}.
    """
    import os
    from concurrent.futures import ThreadPoolExecutor
    from beatfcn.audio.mert2 import REVISION
    from beatfcn.data_prep.contract import verify_feature_folder
    root = Path(features_root)
    root = root if root.is_absolute() else ROOT / root

    def check(audio):
        folder = root / audio
        try:
            receipt = json.loads((folder / 'receipt.json').read_text())
            decoded = receipt.get('decoded_samples')
            if type(decoded) is not int or decoded <= 0:
                raise ValueError('receipt lacks positive decoded_samples')
            backend = str((receipt.get('draft_song') or {}).get('extractor', {}).get('backend')
                          or receipt.get('backend') or '')
            if backend.startswith('injected'):
                raise ValueError('receipt was written by an injected test extractor: ' + backend)
            verify_feature_folder(folder,
                dict(audio_sha256=audio, expected_mel_frames=4 * (decoded // 960)), REVISION)
            return audio, None
        except Exception as exc:
            return audio, f'{type(exc).__name__}: {exc}'

    workers = min(16, max(1, os.cpu_count() or 4))
    failures = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for checked, (audio, error) in enumerate(pool.map(check, audios), 1):
            if error:
                failures.append(dict(audio_sha256=audio, error=error))
            if checked % 500 == 0 or checked == len(audios):
                print(json.dumps(dict(phase='feature_admission', checked=checked,
                    songs=len(audios), failed=len(failures))), flush=True)
    return failures


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--tape', required=True)
    parser.add_argument('--mert-features', required=True)
    parser.add_argument('--mel-stats', default=None,
                        help='train-only mel statistics JSON (default: none, no mel normalization)')
    parser.add_argument('--scale-config', required=True)
    parser.add_argument('--name', default='600m-native-cf')
    parser.add_argument('--optimizer-updates', type=int, default=None,
                        help='intended optimizer updates for this run (sets steps and the LR schedule)')
    parser.add_argument('--steps', type=int, default=None,
                        help='legacy: exposure steps (must equal intended updates * accum)')
    parser.add_argument('--accum-steps', type=int, default=4)
    parser.add_argument('--mode-ratio', default='3:1',
                        help='training slot ratio phira:mania_4k (default 3:1)')
    parser.add_argument('--physical-microbatch', type=int, default=None,
                        help='default: 8 under the h100-v1 efficiency profile, else 4')
    parser.add_argument('--autocast', default='bf16', choices=('bf16', 'fp16'),
                        help='mixed-precision dtype for the forward pass: bf16 (default; Ampere+) or fp16 (V100/T4, comes with GradScaler)')
    parser.add_argument('--song-chunk', type=int, default=None,
                        help='adjacent same-song windows per epoch (default: physical microbatch under h100-v1)')
    parser.add_argument('--unconditional-native', action=argparse.BooleanOptionalAction, default=True,
                        help='samples with all conditions dropped always use the native human target '
                             '(default on; pass --no-unconditional-native for the historical mixed-target behaviour)')
    parser.add_argument('--init-weights', default=None, help="file with a 'model' state dict to start from (fresh optimizer)")
    parser.add_argument('--stage-from-plan', default=None,
                        help='parent stage plan JSON for a dataset-switching continuation')
    parser.add_argument('--stage-from-checkpoint', default=None,
                        help='full step-*.pt checkpoint from the parent stage')
    parser.add_argument('--efficiency-profile', default='h100-v1', choices=('h100-v1', 'none'),
                        help='h100-v1 keeps the measured 600M-run throughput settings')
    parser.add_argument('--warmup-updates', type=int, default=None,
                        help='default 5%% of updates, capped at 500')
    parser.add_argument('--learning-rate', type=float, default=1e-4)
    parser.add_argument('--minimum-lr', type=float, default=1e-5)
    parser.add_argument('--first-token-weight', type=float, default=1.)
    parser.add_argument('--ema-decay', type=float, default=.999, help='0 disables EMA')
    parser.add_argument('--treatment-mix', default=None, help='JSON list of {name,multiplier,probability}')
    parser.add_argument('--condition-dropout', default=None,
                        help='JSON {all_probability,curve_probability,control_probability}')
    parser.add_argument('--curve-cell-us', type=int, default=DEFAULT_CURVE_CELL_US)
    parser.add_argument('--validation-count', type=int, default=200)
    parser.add_argument('--validation-from-plan', default=None,
                        help='reuse exact validation_indices from another plan on the same tape '
                             '(use this to lock one shared A/B validation panel)')
    parser.add_argument('--cpu-threads', type=int, default=None,
                        help='torch CPU threads stored in the plan (default: base plan value or 4)')
    parser.add_argument('--vocabulary', default=None, help='JSON EventVocabulary flags')
    parser.add_argument('--window-mode', choices=('legacy', 'request'), default='request',
                        help='request (default): slice each request by its own [start,end]+halo; '
                             'legacy: one global CORE_US from the tape longest request')
    parser.add_argument('--halo-us', type=int, default=None,
                        help='fixed/nominal audio context on each side in microseconds (inference, validation, '
                             'and default: base plan halo_us or 4,000,000 = 4 s); multiple of 40 ms')
    parser.add_argument('--halo-min-us', type=int, default=None,
                        help='minimum per-request training halo (default: base plan range, else fixed nominal halo)')
    parser.add_argument('--halo-max-us', type=int, default=None,
                        help='maximum per-request training halo (default: base plan range, else fixed nominal halo; '
                             'set min < max to enable random per-request halo)')
    parser.add_argument('--config-overrides', default=None, help='JSON merged into the scale config')
    parser.add_argument('--loss-overrides', default=None, help='JSON merged into the loss settings')
    parser.add_argument('--onset-scope', default='window', choices=('window', 'core'))
    parser.add_argument('--eval-every-updates', type=int, default=250)
    parser.add_argument('--checkpoint-every-updates', type=int, default=None,
                        help='full checkpoint cadence in optimizer updates; default min(500, updates//2), must be < updates')
    parser.add_argument('--light-checkpoint-every-updates', type=int, default=250)
    parser.add_argument('--max-train-wall-s', type=int, default=12000)
    parser.add_argument('--benchmark-every-updates', type=int, default=250,
                        help='periodic benchmark v2 cadence in optimizer updates (0 disables)')
    parser.add_argument('--benchmark-dir', default=None,
                        help='frozen benchmark v2 panels (default reports/benchmark-v2/<tape dir name>)')
    parser.add_argument('--benchmark-max-wall-s', type=float, default=600.)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--exposure', required=True)
    parser.add_argument('--plan-output', required=True)
    parser.add_argument('--base-plan', default=None)
    parser.add_argument('--health', default=None, help='health admission JSON with passed=true (default: base plan)')
    parser.add_argument('--features', default=None, help='feature admission JSON (default: base plan)')
    args = parser.parse_args(argv)
    def resolve_repo_path(value):
        path = Path(value).expanduser()
        return path if path.is_absolute() else (ROOT / path)

    plan_output_path = resolve_repo_path(args.plan_output)
    exposure_output_path = resolve_repo_path(args.exposure)
    stage_args = (args.stage_from_plan is not None, args.stage_from_checkpoint is not None)
    if any(stage_args) and not all(stage_args):
        parser.error('--stage-from-plan and --stage-from-checkpoint must be given together')
    if all(stage_args) and args.init_weights:
        parser.error('--init-weights cannot be combined with --stage-from-plan/--stage-from-checkpoint')
    stage_parent = stage_parent_path = stage_checkpoint_path = stage_from = None
    if all(stage_args):
        def resolve_stage_input(value):
            path = Path(value).expanduser()
            return path.resolve() if path.is_absolute() else (ROOT / path).resolve()
        stage_parent_path = resolve_stage_input(args.stage_from_plan)
        stage_checkpoint_path = resolve_stage_input(args.stage_from_checkpoint)
        if not stage_parent_path.is_file():
            raise FileNotFoundError(f'stage parent plan missing: {stage_parent_path}')
        if not stage_checkpoint_path.is_file():
            raise FileNotFoundError(f'stage checkpoint missing: {stage_checkpoint_path}')
        if stage_checkpoint_path.name.startswith('light-'):
            raise ValueError('--stage-from-checkpoint needs a full optimizer checkpoint, not a light checkpoint')
        stage_parent = json.loads(stage_parent_path.read_text())
        if not isinstance(stage_parent, dict):
            raise ValueError('stage parent plan must be a JSON object')
        stage_from = dict(
            checkpoint=key(stage_checkpoint_path),
            parent_plan=key(stage_parent_path),
            sha256=digest(stage_checkpoint_path),
            parent_plan_sha256=digest(stage_parent_path))
        match = re.search(r'(?:^|/)step-(\d+)\.pt$', stage_checkpoint_path.name)
        if match:
            stage_from['updates'] = int(match.group(1))
    mert_arg = Path(args.mert_features).expanduser()
    if not mert_arg.is_absolute():
        mert_arg = ROOT / mert_arg
    resolved_mert = resolve_features_dir(mert_arg)
    given = mert_arg.resolve() if mert_arg.exists() else mert_arg
    if str(resolved_mert) != str(given):
        print(json.dumps(dict(phase='mert_features_resolved', given=str(mert_arg),
                              using=str(resolved_mert))), flush=True)
    args.mert_features = str(resolved_mert)
    tape_arg = Path(args.tape)
    if not tape_arg.is_absolute():
        tape_arg = ROOT / tape_arg
    tape_path = resolve_tape(tape_arg)
    updates, steps = budget(args)
    checkpoint_every_updates = resolve_checkpoint_cadence(updates, args.checkpoint_every_updates)
    accum = int(args.accum_steps)
    warmup = (min(500, max(1, round(.05 * updates))) if args.warmup_updates is None
              else int(args.warmup_updates))
    if not 0 <= warmup < updates:
        raise ValueError('Warmup must be shorter than the run')
    mix = normalize_mix(parse_json(args.treatment_mix, DEFAULT_TREATMENT_MIX))
    dropout = normalize_dropout(parse_json(args.condition_dropout, DEFAULT_CONDITION_DROPOUT))
    vocabulary = parse_json(args.vocabulary, {})
    if args.base_plan:
        base_path = resolve_repo_path(args.base_plan)
    elif (REPORT/'probe-plan.json').is_file():
        base_path = REPORT/'probe-plan.json'
    elif (ROOT/'plans/base-plan-round5.json').is_file():
        base_path = ROOT/'plans/base-plan-round5.json'
    else:
        raise FileNotFoundError('no --base-plan given and neither reports/data-contract-v2-final/probe-plan.json '
                                'nor plans/base-plan-round5.json exists')
    base = copy.deepcopy(json.loads(base_path.read_text()))
    if args.vocabulary is None:
        # Honor the base plan's vocabulary layout when no explicit override was
        # passed; coercing to {} silently disables relative_blocks/tail_query.
        vocabulary = copy.deepcopy(base.get('vocabulary') or {})
    from beatfcn.model import features as FE
    halo_value = args.halo_us if args.halo_us is not None else base.get('halo_us')
    halo_us = FE.resolve_halo_us(halo_value)
    FE.set_halo_us(halo_us)  # validate before any panel/tape work
    halo_range_us = resolve_halo_range(base, halo_us, args.halo_min_us, args.halo_max_us)
    halo_range_value = None if halo_range_us is None else list(halo_range_us)
    scale = json.loads(resolve_repo_path(args.scale_config).read_text())
    config = dict(scale['config'], **parse_json(args.config_overrides, {}))
    loss = dict(type_weight=.1, z_weight=1e-4,
                # 5.0 made the first token dominate: 84% of updates were clipped.
                first_token_weight=float(args.first_token_weight))
    if config.get('onset_head'):
        loss['onset_weight'] = .1
    loss.update(parse_json(args.loss_overrides, {}))
    plan = copy.deepcopy(base)
    for stale_key in ('initialize_from', 'resume_checkpoint', 'init_weights', 'stage_from'):
        plan.pop(stale_key, None)
    seed = int(plan.get('seed', 0) if args.seed is None else args.seed)
    plan.update(id=args.name, tape=str(tape_path), mert_features=key(resolved_mert),
        steps=steps, optimizer_updates=updates, seed=seed, device='cuda', autocast=args.autocast,
        config=config, vocabulary=vocabulary,
        physical_microbatch_requests=int(args.physical_microbatch if args.physical_microbatch is not None
                                         else (8 if args.efficiency_profile == 'h100-v1' else 4)),
        accum_steps=accum,
        learning_rate=float(args.learning_rate), optimizer=dict(weight_decay=.1, betas=[.9, .95]),
        learning_rate_schedule=dict(warmup_updates=warmup, minimum_lr=float(args.minimum_lr),
                                    total_updates=updates),
        loss=loss,
        counterfactual_rates=sorted({item['multiplier'] for item in mix if item['multiplier']}),
        counterfactual_cell_us=100_000, counterfactual_curve_cell_us=int(args.curve_cell_us),
        counterfactual_relative=True, request_window=(args.window_mode == 'request'),
        halo_us=halo_us, halo_range_us=halo_range_value,
        multiprocess_loader=True, loader_workers=12, loader_prefetch=4,
        mel_normalization=(dict(path=key(resolve_repo_path(args.mel_stats)),
                                 sha256=digest(resolve_repo_path(args.mel_stats)))
                           if args.mel_stats else 'none'),
        skip_initial_eval=True, skip_generation=True,
        checkpoint_every=every(checkpoint_every_updates, accum), checkpoint_keep=3,
        light_checkpoint_every=every(args.light_checkpoint_every_updates, accum),
        light_checkpoint_keep=2,
        # Legacy ``checkpoints`` also triggered full checkpoint saves; new plans
        # separate heavy checkpoint cadence from evaluation cadence.
        checkpoints=(list(range(every(checkpoint_every_updates, accum), steps+1,
                                every(checkpoint_every_updates, accum)))
                     if checkpoint_every_updates else []),
        eval_checkpoints=(list(range(every(args.eval_every_updates, accum), steps+1,
                                     every(args.eval_every_updates, accum)))
                          if args.eval_every_updates else []),
        max_train_wall_s=int(args.max_train_wall_s),
        output=f'reports/data-contract-v2-final/{args.name}-training.json',
        checkpoint_dir=f'inputs/{args.name}/checkpoints',
        generation_output=f'reports/{args.name}-generation.json',
        generation_dir=f'artifacts/{args.name}-generation',
        note='native tape; counterfactual variants + own-target conditions built in loader')
    # Store the planned input-condition contract now so a stage mismatch fails
    # before tape/feature admission; the full summary replaces this later.
    plan['counterfactual'] = dict(
        format=EXPOSURE_FORMAT, treatment_mix=mix, condition_dropout=dropout,
        condition_source=CONDITION_SOURCE, curve_cell_us=int(args.curve_cell_us),
        render_cell_us=100_000, unconditional_native=bool(args.unconditional_native))
    if stage_parent is not None:
        if args.name == stage_parent.get('id'):
            raise ValueError('Stage plan needs a new --name; parent id is '+str(args.name))
        for field in ('output', 'checkpoint_dir'):
            if plan.get(field) == stage_parent.get(field):
                raise ValueError('Stage plan needs a separate '+field+'; refusing to overwrite the parent stage')
    if args.init_weights:
        plan['init_weights'] = args.init_weights
    if stage_from is not None:
        plan['stage_from'] = stage_from
    if args.health:
        plan['health'] = key(resolve_repo_path(args.health))
    if args.efficiency_profile == 'h100-v1':
        # Measured on the 600M run (reports/600m-util-resume-20261101/plan-util70.json,
        # EXPERIMENT_LOG 2026-11-01): grouped microbatch 8 at effective 64, bounded
        # grouped tokens, default allocator. Compiled loss was retired with the P1
        # line (beatfcn/train/compiled_training.py is gone), so never emit compile_loss
        # here: the training runner refuses it before the first update.
        plan.update(grouped_max_tokens=1280, cuda_allocator_config='',
                    empty_cache_every=0, profile_first_micro=False,
                    prefetch_workers=1, prefetch_lookahead=2,
                    resource_guard=dict(minimum_util=70.0),
                    efficiency_profile='h100-v1',
                    yield_control_file=f'/tmp/{args.name}-yield')
        for stale_key in ('compile_loss', 'compile_trace_dir'):
            plan.pop(stale_key, None)
    else:
        for stale_key in ('compile_loss', 'grouped_max_tokens', 'efficiency_profile'):
            plan.pop(stale_key, None)
        plan.pop('compile_trace_dir', None)
    if args.ema_decay:
        plan['ema'] = dict(decay=float(args.ema_decay), evaluate=True)
    else:
        plan.pop('ema', None)
    if config.get('onset_head'):
        plan['onset_supervision'] = dict(scope=args.onset_scope)
    else:
        plan.pop('onset_supervision', None)
    for stale in ('intensity', 'reference_intensity', 'input_shapes', 'sequence_buckets',
                  'cuda_graph', 'learning_eval', 'requirement_eval'):
        plan.pop(stale, None)
    if stage_parent is not None:
        validate_stage_parent(plan, stage_parent)
    bench, bench_reason = benchmark_settings(args, str(tape_path), ema=bool(args.ema_decay))
    plan.pop('benchmark_v2', None); plan.pop('benchmark_v2_disabled_reason', None)
    if bench is not None:
        plan['benchmark_v2'] = bench
    else:
        plan['benchmark_v2_disabled_reason'] = bench_reason
    panel = build_training_panel(ROOT, plan)
    train = [index for index, row in enumerate(panel.records) if row['split'] == 'train']
    if not train:
        raise ValueError('No train records')
    if args.validation_from_plan:
        reference_path = resolve_repo_path(args.validation_from_plan)
        if not reference_path.is_file():
            raise FileNotFoundError('Validation reference plan missing: ' + str(reference_path))
        reference = json.loads(reference_path.read_text(encoding='utf-8'))
        reference_tape = resolve_repo_path(reference.get('tape') or '')
        if not reference.get('tape') or not reference_tape.is_file():
            raise FileNotFoundError('Validation reference plan tape missing')
        if digest(reference_tape) != digest(tape_path):
            raise ValueError('--validation-from-plan uses a different tape; '
                             'a shared validation panel requires identical tape bytes')
        validation = reference.get('validation_indices')
        if (not isinstance(validation, list) or not validation
                or any(not isinstance(i, int) or isinstance(i, bool) for i in validation)):
            raise ValueError('Validation reference plan has no valid validation_indices list')
        if any(not 0 <= i < len(panel.records) or panel.records[i].get('split') != 'val'
               for i in validation):
            raise ValueError('Validation reference indices do not name held-out validation windows '
                             'in this tape')
        validation = list(validation)
        validation_summary = copy.deepcopy(reference.get('validation_selection') or {})
        validation_summary.update(count=len(validation),
            reused_from=dict(plan=key(reference_path), sha256=digest(reference_path)))
    else:
        validation, validation_summary = select_validation(panel.records,
            count=int(args.validation_count), seed=seed)
    plan['validation_indices'] = validation
    plan['validation_selection'] = validation_summary
    # The base plan's probe indices belong to another tape; probe this one.
    plan['tensor_probe_indices'] = [train[0], validation[0]]
    # Fail fast on a missing 3:1 mode before spending minutes verifying features.
    weights = mode_ratio_weights(panel.records, train, args.mode_ratio)
    if args.cpu_threads is not None:
        plan['cpu_threads'] = int(args.cpu_threads)
    elif not plan.get('cpu_threads'):
        plan['cpu_threads'] = 4
    # The old cloud-era health/feature admission JSONs have no producer in the
    # local pipeline; check the current tape here and write the results next to
    # the plan so the training entry point has real, fresh admissions to read.
    plan_dir = plan_output_path.parent
    plan_dir.mkdir(parents=True, exist_ok=True)
    if not args.health:
        import torch
        from beatfcn.train.local_panel import collate
        from beatfcn.train.local_request_panel import event_request
        from beatfcn.train.exposure_loader import make_vocabulary, is_default_vocabulary, request_sequence
        vocab = make_vocabulary(plan.get('vocabulary'))
        probe_rows = []
        for index in plan['tensor_probe_indices']:
            row = panel.row(index)
            if not is_default_vocabulary(vocab):
                record = panel.records[index]
                request = event_request(record['request'])
                events = panel.targets(index)
                row = dict(row, sequence=request_sequence(panel, index, request, vocab, events=events))
            probe_rows.append(row)
        probe_inputs, probe_sequence = collate(probe_rows)
        tensors = {section: {name: dict(shape=list(value.shape), dtype=str(value.dtype))
                             for name, value in values.items()}
                   for section, values in (('inputs', probe_inputs), ('sequence', probe_sequence))}
        finite = {section: {name: bool((not torch.is_floating_point(value))
                    or bool(torch.isfinite(value).all())) for name, value in values.items()}
                  for section, values in (('inputs', probe_inputs), ('sequence', probe_sequence))}
        passed = all(all(checks.values()) for checks in finite.values())
        health_path = plan_dir / f'{args.name}-health.json'
        health_path.write_text(json.dumps(dict(passed=passed, finite=finite, tensors=tensors,
            indices=list(plan['tensor_probe_indices']),
            scope='native tape probe rows checked while freezing the plan'),
            ensure_ascii=False, indent=1)+'\n')
        if not passed:
            raise ValueError('Health admission failed on probe rows; see '+str(health_path))
        plan['health'] = key(health_path)
    # Full file-level verification always runs, even if an old --features admission
    # was supplied; a legacy JSON only proved "receipt exists", not file integrity.
    feature_path = plan_dir / f'{args.name}-features.json'
    songs = sorted({row['audio_sha256'] for row in panel.records})
    feature_errors = verify_feature_admission(args.mert_features, songs)
    missing_audio = sorted(set(getattr(panel, 'missing_audio', set())))
    failed_audio = {item['audio_sha256'] for item in feature_errors}
    for audio in missing_audio:
        if audio not in failed_audio:
            feature_errors.append(dict(audio_sha256=audio, error='missing MERT receipt'))
            failed_audio.add(audio)
    feature_ok = not feature_errors
    feature_path.write_text(json.dumps(dict(complete=feature_ok, songs=len(songs),
        records=len(panel.records), verified_songs=len(songs) - len(failed_audio),
        error_count=len(feature_errors), missing_audio=len(missing_audio),
        errors=feature_errors[:50],
        scope='every tape song verified: receipt closure, file sha256, shapes, dtypes, finite clocks'),
        ensure_ascii=False, indent=1)+'\n')
    if not feature_ok:
        raise ValueError(f'{len(feature_errors)} feature folders failed admission; '
                         f'first={feature_errors[0]}; see {feature_path}')
    if args.features:
        supplied_path = Path(args.features)
        supplied_path = supplied_path if supplied_path.is_absolute() else ROOT / supplied_path
        supplied = json.loads(supplied_path.read_text())
        if not (supplied.get('complete') is True and supplied.get('errors') == []
                and supplied.get('error_count', 0) == 0
                and supplied.get('songs') == len(songs)
                and supplied.get('verified_songs') == len(songs)):
            raise ValueError('--features admission is legacy or incomplete; drop --features '
                             'and let prepare regenerate the verified admission file')
    # Always point at the fresh, fully hash-verified admission next to this plan;
    # a supplied legacy path may live outside the repo / not exist on PAI.
    plan['features'] = key(feature_path)
    pool = hashlib.sha256(json.dumps(panel.records, sort_keys=True,
        separators=(',', ':')).encode()).hexdigest()
    song_chunk = int(args.song_chunk if args.song_chunk is not None
                     else (plan['physical_microbatch_requests'] if args.efficiency_profile == 'h100-v1' else 1))
    exposure = build_exposure(train, steps=steps, seed=seed, mix=mix, dropout=dropout,
                              pool_identity=pool, song_of={i: panel.records[i]['audio_sha256'] for i in train},
                              song_chunk=song_chunk, unconditional_native=args.unconditional_native,
                              mode_weights=weights, mode_of={i: panel.records[i]['mode'] for i in train},
                              phrase_of=phrase_key_map(panel.records, train,
                                                       getattr(panel, 'charts', ())))
    plan['mode_weights'] = exposure['mode_weights']
    plan['exposure_song_chunk'] = song_chunk
    summary = exposure_summary(exposure)
    exposure_path = exposure_output_path
    exposure_path.parent.mkdir(parents=True, exist_ok=True)
    exposure_path.write_text(json.dumps(exposure, ensure_ascii=False, separators=(',', ':'))+'\n')
    plan['exposure'] = key(exposure_path)
    plan['counterfactual'] = dict(format=exposure['format'], treatment_mix=mix,
        treatment_assignment=exposure['treatment_assignment'], condition_dropout=dropout,
        condition_source=CONDITION_SOURCE,
        curve_cell_us=int(args.curve_cell_us), render_cell_us=100_000,
        unconditional_native=bool(exposure['unconditional_native']),
        train_requests=len(train), epochs=exposure['epochs'], complete_epochs=exposure['complete_epochs'],
        realized=summary)
    plan['budget_note'] = (f'{updates} optimizer updates x accum {accum} = {steps} exposure steps; '
                           'cosine LR over optimizer updates; first_token_weight=1 (5 clipped 84% of updates)')
    inputs = [Path(tape_path), exposure_path,
              resolve_repo_path(plan['health']), feature_path]
    if args.mel_stats:
        inputs.append(resolve_repo_path(args.mel_stats))
    inputs = [path if path.is_absolute() else ROOT/path for path in inputs]
    preflight = REPORT/'preflight.json'
    if preflight.is_file():
        inputs.append(preflight)
    deduplicated = []
    seen_inputs = set()
    for path in inputs:
        resolved_input = path.resolve()
        if resolved_input not in seen_inputs:
            seen_inputs.add(resolved_input)
            deduplicated.append(resolved_input)
    plan['inputs_sha256'] = {key(path): digest(path) for path in deduplicated}
    code = set(plan.get('code_sha256', {})) | set(CODE) | (set(BENCHMARK_CODE) if bench else set())
    plan['code_sha256'] = {path: digest(ROOT/path) for path in sorted(code) if (ROOT/path).is_file()}
    target = plan_output_path
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary_target = target.with_name(target.name + '.tmp')
    temporary_target.write_text(json.dumps(plan, ensure_ascii=False, indent=1)+'\n')
    temporary_target.replace(target)
    print(json.dumps(dict(plan=str(target), optimizer_updates=updates, steps=steps,
        records=len(panel.records), train=len(train), validation=len(validation),
        epochs=exposure['epochs'], pool=pool[:12], realized=summary,
        benchmark_v2=bool(bench), benchmark_v2_disabled_reason=bench_reason,
        stage_from=stage_from is not None), ensure_ascii=False))
    return plan


if __name__ == '__main__':
    main()
