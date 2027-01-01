"""Frozen local learning exposure followed by twenty actual whole-song outputs."""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import collections
import json
import os
from pathlib import Path
import platform
import shutil
import time
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from beatfcn.model.full_event_model import FullEventConfig, FullEventModel, event_loss
from beatfcn.model.full_event_codec import FIELDS
from beatfcn.data_prep.gpu_util import read_gpu_usage
from beatfcn.model.local_song_rollout import generate_complete_songs
from beatfcn.train.local_audio_audit import tensor_health
from beatfcn.train.local_request_panel import LocalRequestPanel, event_request
from beatfcn.train.density_curve import grid_density_curve
from beatfcn.train.local_panel import collate
from beatfcn.train.training_objective import (training_loss, exposure_group_loss, update_learning_rate,
    gradient_norms, onset_pos_weight_from_counts)
from beatfcn.train.exposure_loader import (make_vocabulary, is_default_vocabulary, request_sequence, onset_supervision,
    plan_loader_settings)
from beatfcn.train.counterfactual_exposure import FORMAT as COUNTERFACTUAL_FORMAT
from beatfcn.train.ema import ParameterEMA
from beatfcn.train.heldout_evaluation import diagnostic_density_curves, evaluate_validation
from scripts.run_local_event_experiment import memory, sync

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def microbatch_group_context(prepared, plan, onset_settings):
    """Normalization context for a microbatch smaller than its 4-request group.

    The runner processes all microbatches of one 4-request exposure group in
    one update iteration; the group's active-kind request count and onset
    positive/negative mass are computed here once and passed to each micro
    loss so sparse auxiliary terms stay independent of physical microbatch
    size.
    """
    loss = plan.get('loss') or {}
    if not loss:
        return None, None
    kind_index = FIELDS.index('kind')
    total_kind_requests = 0
    want_onset = (onset_settings is not None and float(loss.get('onset_weight', 0.)) > 0
                  and loss.get('onset_pos_weight') is None)
    positive = negative = None
    for ids, cpu_inputs, cpu_sequence in prepared:
        fields = cpu_sequence.get('fields') if cpu_sequence is not None else None
        if fields is not None:
            valid = cpu_sequence['valid'].bool()
            total_kind_requests += int(((fields == kind_index) & valid).sum(-1).gt(0).sum())
        if want_onset and 'onset_targets' in cpu_sequence and 'onset_valid' in cpu_sequence:
            targets = cpu_sequence['onset_targets'].float()
            if targets.ndim == 2:
                targets = targets[..., None]
            weight = cpu_sequence['onset_valid'].bool().unsqueeze(-1).float()
            p = (targets * weight).sum((0, 1))
            n = ((1 - targets) * weight).sum((0, 1))
            positive = p if positive is None else positive + p
            negative = n if negative is None else negative + n
    pos_weight = (onset_pos_weight_from_counts(positive, negative)
                  if want_onset and positive is not None else None)
    return max(total_kind_requests, 1), pos_weight


def set_optimizer_learning_rate(optimizer, learning_rate):
    """Apply the plan's base LR after loading a parent optimizer state."""
    for group in optimizer.param_groups:
        group['lr'] = float(learning_rate)


def canonical_state_dict(state):
    """Strip torch.compile's OptimizedModule '_orig_mod.' key prefix."""
    prefix = '_orig_mod.'
    return {key[len(prefix):] if key.startswith(prefix) else key: value
            for key, value in state.items()}


def load_model_state(model, state, strict=True):
    """Load a checkpoint into the model (underlying module when compiled)."""
    target = getattr(model, '_orig_mod', model)
    target.load_state_dict(canonical_state_dict(state), strict=strict)


def portable_path(path):
    """Repo-relative when inside the checkout, absolute otherwise.

    Production plans write checkpoints/reports to /data/... outside the repo;
    calling Path.relative_to(ROOT) there crashes right after saving the file.
    """
    path = Path(path)
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def existing_checkpoint_matches(path, updates, plan_sha256):
    """True only for a readable dict checkpoint of exactly this step and plan."""
    try:
        saved = torch.load(path, map_location='cpu', weights_only=False)
        return (isinstance(saved, dict) and saved.get('updates') == updates
                and saved.get('plan_sha256') == plan_sha256)
    except Exception:
        return False


def validate_weights_vocabulary(saved, vocab):
    """Reject warm-start weights written under another token vocabulary.

    Token-layout flags do not change the vocabulary size, so strict state_dict
    loading would succeed while reusing blocks/tail query embeddings learned
    with different meanings. A legacy checkpoint without the field means the
    historical default layout.
    """
    if make_vocabulary(saved.get('vocabulary')) != vocab:
        raise ValueError('Initial weights vocabulary disagrees with the plan')


def checkpoint_number(path):
    """Numeric step for pruning, so step-10000 sorts after step-9000."""
    try:
        return int(Path(path).stem.rsplit('-', 1)[1])
    except (ValueError, IndexError):
        return -1


MIN_FULL_CHECKPOINT_KEEP = 3


def retained_checkpoint_count(plan):
    """Keep enough full checkpoints to roll back after a late collapse.

    ``0``/missing retains the historical keep-all behavior. Any positive plan
    value gets a floor of three so an older plan saying ``1`` cannot overwrite
    the last healthy weights before anyone notices the run going bad.
    """
    keep = int(plan.get('checkpoint_keep', 0))
    return max(keep, MIN_FULL_CHECKPOINT_KEEP) if keep > 0 else 0


def record_optimizer_update_health(report, step, finite):
    """Make AMP-skipped optimizer steps visible instead of only counting them."""
    report['last_optimizer_update_skipped'] = not finite
    if finite:
        report['consecutive_skipped_optimizer_updates'] = 0
        return
    report['skipped_optimizer_updates'] = report.get('skipped_optimizer_updates', 0) + 1
    report['consecutive_skipped_optimizer_updates'] = (
        report.get('consecutive_skipped_optimizer_updates', 0) + 1)
    steps = report.setdefault('skipped_optimizer_update_steps', [])
    steps.append(int(step))
    del steps[:-50]


def archive_checkpoint(source, plan, plan_sha256, step, *, checkpoint_sha256=None):
    """Keep one permanent archive of the latest full checkpoint for this run.

    The archive lives in a separate ``archive/`` directory so regular checkpoint
    pruning can never delete the last recoverable weights. A hardlink avoids
    duplicating gigabytes on the same filesystem; cross-device fallback copies.
    """
    source = Path(source)
    if plan.get('checkpoint_archive_dir'):
        folder = Path(plan['checkpoint_archive_dir'])
        if not folder.is_absolute():
            folder = ROOT / folder
    else:
        folder = source.parent / 'archive'
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f'step-{int(step):04d}.pt'
    temporary = folder / (target.name + '.partial')
    temporary.unlink(missing_ok=True)
    try:
        os.link(source, temporary)
    except OSError:
        shutil.copy2(source, temporary)
    temporary.replace(target)
    for old in folder.glob('step-*.pt'):
        if old.name != target.name:
            old.unlink(missing_ok=True)
    digest = checkpoint_sha256 or sha(target)
    write_json(folder / 'archive.json', dict(
        plan_id=plan.get('id'), plan_sha256=plan_sha256, step=int(step),
        source=portable_path(source), archived=portable_path(target),
        sha256=digest, archived_at_unix=time.time()))
    return target


def resume_loader_start(report):
    """Exposure position of the last full checkpoint named by a report.

    A report can be newer than its checkpoint pointer: held-out evaluation and
    periodic benchmark saves advance ``updates`` without writing a full
    checkpoint. The dataset must resume from the checkpoint itself, never from
    the ahead report counter, or the first exposure step fails continuity.
    """
    pointer = report.get('checkpoint')
    if pointer:
        step = checkpoint_number(Path(pointer))
        if step >= 0:
            return step
    return int(report.get('updates', 0))


def restore_resume_report(report, saved, *, checkpoint, checkpoint_sha):
    """Match a resumed report to the exact state stored inside its checkpoint.

    Normal checkpoints already agree (same updates). A crash after an
    evaluation/benchmark report was saved but before the next full checkpoint
    leaves the report ahead of its checkpoint; roll back to the checkpoint's
    own progress snapshot so the repeated steps and evaluation are exact
    instead of crashing at startup.
    """
    saved_updates = saved.get('updates')
    report_updates = report.get('updates')
    if saved_updates == report_updates:
        return report
    progress = saved.get('progress')
    if (not isinstance(saved_updates, int) or isinstance(saved_updates, bool)
            or not isinstance(report_updates, int) or isinstance(report_updates, bool)
            or not 0 < saved_updates < report_updates
            or not isinstance(progress, dict)
            or progress.get('updates') != saved_updates
            or progress.get('plan_sha256') != report.get('plan_sha256')):
        raise ValueError('Checkpoint and report update counts differ')
    restored = dict(progress)
    restored['resume_rollback'] = dict(
        report_updates=report_updates, checkpoint_updates=saved_updates)
    restored['checkpoint'] = checkpoint
    restored['checkpoint_sha256'] = checkpoint_sha
    return restored


def checkpoint_due(plan, step, stepped=True):
    """Whether this exposure step should write a full checkpoint.

    New plans separate ``checkpoints`` (full saves) from ``eval_checkpoints``.
    Legacy plans had no ``eval_checkpoints`` and used ``checkpoints`` for both,
    so keep that behavior only when the new key is absent.
    """
    if not stepped:
        return False
    every = int(plan.get('checkpoint_every', 25))
    if every and step % every == 0:
        return True
    return 'eval_checkpoints' not in plan and step in (plan.get('checkpoints') or [])


def evaluation_due(plan, step):
    steps = plan['eval_checkpoints'] if 'eval_checkpoints' in plan else plan.get('checkpoints', [])
    return step in steps


def finite_or_none(value):
    """Report floats must be JSON-safe: GradScaler keeps training alive through an
    inf/nan loss, but allow_nan=False would crash save() on the raw value."""
    value = float(value)
    return value if np.isfinite(value) else None


def weighted_mean(entries):
    """Request-weighted mean of (value, weight) pairs; None when empty."""
    total = sum(weight for _, weight in entries)
    return sum(value*weight for value, weight in entries)/total if total else None


def _graph_batch_signature(inputs, sequence):
    """Same key as GraphStep.signature: every input/sequence tensor shape and dtype."""
    return (tuple(sorted((key, tuple(value.shape), str(value.dtype))
                         for key, value in inputs.items())),
            tuple(sorted((key, tuple(value.shape), str(value.dtype))
                         for key, value in sequence.items())))


def graph_signature_plan(exposure, panel, microbatch, exposure_stride, sequence_buckets,
                         grouped_max_tokens, *, dataset=None):
    """Map every (batch_rows, sequence_length) the loader will produce to a source.

    With a real ``dataset`` the shapes come from the actual loader items, so
    counterfactual target edits, sequence buckets and context inputs are all
    reflected.  The panel.records estimate remains only for legacy callers
    without a dataset (native targets and no context).
    """
    if dataset is not None:
        needed = {}
        for index in range(len(dataset)):
            for ids, _, sequence in dataset[index]['batches']:
                needed.setdefault((len(ids), int(sequence['targets'].shape[1])), ('item', index))
        return needed
    buckets = list(sequence_buckets or ())

    def seq_length(raw):
        if buckets:
            return next((value for value in buckets if value >= raw), None)
        return ((raw + 127)//128)*128

    def step_length(update):
        return seq_length(max(panel.records[i]['tokens'] for i in update['indices']))

    needed = {}
    if microbatch <= 4:
        for index, update in enumerate(exposure['steps']):
            for offset in range(0, 4, microbatch):
                ids = update['indices'][offset:offset+microbatch]
                if not ids:
                    continue
                length = seq_length(max(panel.records[i]['tokens'] for i in ids))
                if length is not None:
                    needed.setdefault((len(ids), length), ('step', index))
    else:
        for start in range(0, len(exposure['steps']), exposure_stride):
            group = exposure['steps'][start:start+exposure_stride]
            if len(group) != exposure_stride:
                continue
            lengths = [step_length(update) for update in group]
            if any(length is None for length in lengths):
                continue
            if grouped_max_tokens and max(lengths) > grouped_max_tokens:
                for step_index, length in zip(range(start, start+exposure_stride), lengths):
                    needed.setdefault((4, length), ('step', step_index))
            else:
                merged = ((max(lengths) + 127)//128)*128
                needed.setdefault((4*exposure_stride, merged), ('group', start))
    return needed


def precapture_graph(graph_step, exposure, panel, plan, microbatch, exposure_stride,
                     prepare_step, to_device, onset_settings, *, dataset=None):
    """Capture every microbatch/grouped signature the training loop can need.

    When the production loader is available its dataset is scanned directly:
    counterfactual edits change target token lengths/buckets and context inputs
    (charter_timing/history/alternative) change input keys/shapes, so native
    panel records or ``prepare_step`` cannot predict the real signatures.
    """
    if dataset is not None:
        captured = set()
        captured_buckets = set()
        for index in range(len(dataset)):
            prepared = dataset[index]['batches']
            group_type_requests = None
            if microbatch < 4:
                group_type_requests, _ = microbatch_group_context(prepared, plan, onset_settings)
            if group_type_requests is not None:
                graph_step.set_type_group(group_type_requests)
            for ids, cpu_inputs, cpu_sequence in prepared:
                key = _graph_batch_signature(cpu_inputs, cpu_sequence)
                if key in captured:
                    continue
                captured.add(key)
                captured_buckets.add(int(cpu_sequence['targets'].shape[1]))
                inp, sequence = to_device(cpu_inputs, cpu_sequence)
                graph_step.capture(inp, sequence)
                del inp, sequence
        return sorted(captured_buckets)
    needed = graph_signature_plan(exposure, panel, microbatch, exposure_stride,
                                  plan.get('sequence_buckets'), plan.get('grouped_max_tokens'))
    descriptors = sorted(set(needed.values()), key=lambda item: (item[0], item[1]))
    captured = set()
    for kind, index in descriptors:
        if kind == 'step':
            prepared = prepare_step(exposure['steps'][index])
        else:
            base_batches = []
            for step in exposure['steps'][index:index+exposure_stride]:
                base_batches.extend(prepare_step(step))
            rows = []
            for ids, cpu_inputs, cpu_sequence in base_batches:
                for row in range(len(ids)):
                    rows.append({section: {key: value[row].numpy() for key, value in tensors.items()}
                                 for section, tensors in [('inputs', cpu_inputs),
                                                          ('sequence', cpu_sequence)]})
            inputs, sequence = collate(rows)
            ids = [i for batch in base_batches for i in batch[0]]
            prepared = [(ids, inputs, sequence)]
        group_type_requests = None
        if microbatch < 4:
            group_type_requests, _ = microbatch_group_context(prepared, plan, onset_settings)
        if group_type_requests is not None:
            graph_step.set_type_group(group_type_requests)
        for ids, cpu_inputs, cpu_sequence in prepared:
            inp, sequence = to_device(cpu_inputs, cpu_sequence)
            captured.add(int(sequence['targets'].shape[1]))
            graph_step.capture(inp, sequence)
            del inp, sequence
    return sorted(captured)


def run(plan_path, resume=False, yield_after=None):
    plan = json.loads(plan_path.read_text())
    continuation_modes = [key for key in ('resume_checkpoint', 'initialize_from', 'stage_from')
                          if plan.get(key)]
    if len(continuation_modes) > 1:
        raise ValueError('Plan mixes incompatible continuation modes: '+', '.join(continuation_modes))
    if plan.get('stage_from') and plan.get('init_weights'):
        raise ValueError('Plan cannot combine stage_from with init_weights')
    output = ROOT/plan['output']
    if output.exists() and not resume:
        raise FileExistsError('Existing run requires inspected terminal state and explicit --resume')
    prior_report = None
    if plan.get('stage_from') and resume and output.exists():
        prior_report = json.loads(output.read_text())
    has_stage_progress = bool(prior_report and prior_report.get('checkpoint')
                              and int(prior_report.get('updates', 0)) > 0)
    # Without a stage-2 checkpoint there is nothing to resume inside this stage:
    # --resume restarts the current stage from the parent stage's checkpoint.
    fresh_stage_start = bool(plan.get('stage_from') and not (resume and has_stage_progress))
    for path, expected in plan['inputs_sha256'].items():
        if sha(ROOT/path) != expected:
            raise ValueError('Frozen baseline input changed: '+path)
    for path, expected in plan['code_sha256'].items():
        if sha(ROOT/path) != expected:
            raise ValueError('Frozen implementation changed: '+path)
    health = json.loads((ROOT/plan['health']).read_text())
    if not health['passed'] or not json.loads((ROOT/plan['features']).read_text())['complete']:
        raise ValueError('Real implementation health and full feature admission are required')
    torch.set_num_threads(int(plan.get('cpu_threads', 4)))
    torch.manual_seed(plan['seed'])
    from beatfcn.model import features as FE
    FE.set_halo_us(FE.resolve_halo_us(plan.get('halo_us')))
    from beatfcn.train.training_panel import build_training_panel
    panel = build_training_panel(ROOT, plan)
    exposure = json.loads((ROOT/plan['exposure']).read_text())
    if plan.get('exposure_slice'):
        exposure = dict(exposure)
        exposure['steps'] = exposure['steps'][:int(plan['exposure_slice'])]
    pool_id = hashlib.sha256(json.dumps(panel.records, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if pool_id != exposure['pool_identity'] or len(exposure['steps']) != plan['steps']:
        raise ValueError('Frozen request exposure differs from the dataset')
    counterfactual = exposure.get('format') == COUNTERFACTUAL_FORMAT
    if counterfactual and not plan.get('multiprocess_loader'):
        raise ValueError('Counterfactual exposure is only built by the exposure loader; set multiprocess_loader')
    vocab = make_vocabulary(plan.get('vocabulary'))
    onset_settings = None
    if plan['config'].get('onset_head'):
        onset_settings = dict(plan.get('onset_supervision') or {})
        if not plan.get('loss') or not plan['loss'].get('onset_weight'):
            raise ValueError('onset_head needs loss.onset_weight > 0, else the head is untrained')
        if plan.get('cuda_graph'):
            raise ValueError('onset_head auxiliary loss is not wired into CUDA Graph capture')
    microbatch = plan.get('physical_microbatch_requests', 2)
    if microbatch not in (1, 2, 3, 4, 8, 16) or any(len(step['indices']) != 4 for step in exposure['steps']):
        raise ValueError('Expected four effective requests and physical microbatch 1, 2, 3, 4, 8, or 16')
    if microbatch > 4 and not plan.get('multiprocess_loader'):
        raise ValueError('Grouped physical microbatches require the exposure loader')
    exposure_stride = max(1, microbatch//4)
    if int(plan.get('accum_steps', 1)) % exposure_stride:
        raise ValueError('Physical microbatch must divide the effective request batch')
    # Startup identity verification is once per file, not inside the optimizer loop.
    identities = {}
    if not plan.get('mert_features'):
        identities = {ROOT/p: h for p, h in
                      ((p, h) for r in panel.features.records.values() for p, h in r['sha256'].items())}
    for chart in panel.charts:
        for value_key, sha_key in (('target_path', 'target_sha256'),
                                   ('token_path', 'token_sha256')):
            value = chart.get(value_key)
            if value is None:
                continue
            identities[panel.asset_path(value)] = chart[sha_key]
    for path, expected in identities.items():
        if sha(path) != expected:
            raise ValueError('Prepared cache changed: '+str(path))
    continuation = None
    if resume and plan.get('resume_checkpoint'):
        raise ValueError('Choose same-plan resume or execution-repair continuation')
    loader = None
    loader_iter = None
    loader_settings = plan_loader_settings(plan)
    if loader_settings['onset'] != onset_settings:
        raise ValueError('Loader onset settings disagree with the runner')
    if plan.get('multiprocess_loader'):
        # Worker processes must fork before CUDA; local CPU/MPS probes may use
        # the same dataset in-process (loader_workers=0).
        if plan.get('device') != 'cuda' and int(plan.get('loader_workers', 12)):
            raise ValueError('multiprocess_loader workers require an explicit cuda device; use loader_workers=0 locally')
        from beatfcn.train.exposure_loader import build_exposure_loader
        loader_start = 0
        if resume and not fresh_stage_start:
            loader_start = resume_loader_start(prior_report or json.loads(output.read_text()))
        elif plan.get('resume_checkpoint'):
            loader_start = int(plan['resume_checkpoint']['updates'])
        elif plan.get('initialize_from'):
            proof_path = ROOT/plan['initialize_from']['driver_probe']
            loader_start = int(json.loads(proof_path.read_text())['updates'])
        # Start workers before any CUDA context exists in this process.
        loader = build_exposure_loader(panel, exposure,
            microbatch=microbatch, input_shapes=plan.get('input_shapes'),
            sequence_buckets=plan.get('sequence_buckets'),
            num_workers=int(plan.get('loader_workers', 12)),
            prefetch_factor=int(plan.get('loader_prefetch', 2)),
            start_update=loader_start,
            seed=plan['seed'],
            multiprocessing_context=plan.get('loader_context'),
            pin_memory=plan.get('device') == 'cuda', persistent_workers=True,
            **loader_settings)
        loader_iter = iter(loader)
    device = plan.get('device') or ('cuda' if torch.cuda.is_available()
        else 'mps' if torch.backends.mps.is_available() else 'cpu')
    if device == 'mps' and os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', '0') != '0':
        raise ValueError('Native MPS required')
    if device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA requested but unavailable')
    if device == 'mps':
        torch.mps.manual_seed(plan['seed'])
        torch.mps.set_per_process_memory_fraction(.6)
    if plan.get('resume_checkpoint'):
        from beatfcn.train.checkpoint_resume import load_resume
        continuation = load_resume(ROOT, plan)
    stage_state = None
    if plan.get('stage_from') and fresh_stage_start:
        from beatfcn.train.checkpoint_resume import load_stage
        stage_state = load_stage(ROOT, plan)
    model = FullEventModel(FullEventConfig(**plan['config']), vocab).to(device)
    autocast_dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16}.get(plan.get('autocast'))
    if autocast_dtype == torch.bfloat16 and torch.device(device).type == 'cuda':
        from beatfcn.train.amp import gpu_supports_bf16
        if not gpu_supports_bf16(device):
            raise ValueError('Plan requests bf16 autocast but this GPU has no native bf16 '
                '(compute capability < 8.0, e.g. V100/T4); rebuild with --autocast fp16 '
                'or set "autocast": "fp16" in the recipe.')
    scaler = (torch.amp.GradScaler('cuda')
              if autocast_dtype == torch.float16 and torch.device(device).type == 'cuda' else None)
    if scaler is not None:
        # The graph scales its loss with a static device scalar, so GradScaler's
        # lazy _scale initialization must happen before the first unscale_.
        scaler.scale(torch.ones((), device=device))
    if plan.get('compile') and device == 'cuda' and plan.get('cuda_graph'):
        raise ValueError('torch.compile and manual CUDA graph capture are mutually exclusive')
    if plan.get('compile') and device == 'cuda':
        model = torch.compile(model)
    base_model = getattr(model, '_orig_mod', model)
    opt_settings = plan.get('optimizer', {})
    decay, no_decay = [], []
    for name, parameter in base_model.named_parameters():
        (decay if parameter.ndim >= 2 and 'input_scale' not in name else no_decay).append(parameter)
    optimizer = torch.optim.AdamW([
        dict(params=decay, weight_decay=float(opt_settings.get('weight_decay', 0.))),
        dict(params=no_decay, weight_decay=0.)], lr=plan['learning_rate'],
        betas=tuple(opt_settings.get('betas', (.9, .999))))
    if plan['data_contract_version'] == 1:
        optimizer = torch.optim.AdamW(base_model.parameters(), lr=plan['learning_rate'], weight_decay=0.)
    # Optional EMA of the weights (created after every weight load below); when
    # absent the optimizer path is untouched.
    ema = None
    ema_state, ema_strict = None, False
    graph_step = None
    if plan.get('cuda_graph') and device == 'cuda':
        from beatfcn.train.cuda_graph import GraphStep
        graph_step = GraphStep(model, optimizer, autocast_dtype=autocast_dtype,
            warmup=int(plan.get('cuda_graph_warmup', 3)), loss_settings=plan.get('loss'),
            type_ce_group=microbatch < 4 and bool(plan.get('loss')))
    accum_steps = int(plan.get('accum_steps', 1))
    if accum_steps < 1 or len(exposure['steps']) % accum_steps:
        raise ValueError('Training exposure must end at a complete optimizer update')
    # The cosine schedule runs over OPTIMIZER updates (exposure steps / accum).
    # An explicit total_updates must agree with the frozen exposure, so a plan
    # whose exposure is far longer than the real budget cannot silently keep
    # the learning rate near its peak for the whole run.
    schedule_settings = dict(plan.get('learning_rate_schedule') or {})
    schedule_total = len(exposure['steps'])//accum_steps
    if 'total_updates' in schedule_settings:
        if int(schedule_settings.pop('total_updates')) != schedule_total:
            raise ValueError('learning_rate_schedule.total_updates disagrees with exposure steps / accum_steps')
    gpu_samples = []
    loss_window = []
    gpu_stop = threading.Event()

    def gpu_sampler():
        while not gpu_stop.is_set():
            try:
                sample = read_gpu_usage()
                if sample is not None:
                    util, mem = sample
                    gpu_samples.append((time.monotonic(), util, mem))
            except Exception:
                pass
            gpu_stop.wait(2.0)
    report = dict(id=plan['id'], plan_sha256=sha(plan_path), complete=False, updates=0,
        optimizer_updates=0, curve=[],
        generation=[], new_cloud_spend_usd=0, quality_winner=None, quality_passed=False,
        parameters=sum(p.numel() for p in base_model.parameters()), valid_tokens=0, requests=0,
        physical_microbatch_requests=microbatch, effective_batch_requests=4*accum_steps,
        train_s=0., preparation_s=0., evaluation_s=0., gpu_work_s=0., song_exposure={}, mode_exposure={},
        software=dict(python=platform.python_version(), torch=torch.__version__,
                      cuda=torch.version.cuda,
                      gpu=(torch.cuda.get_device_name(0) if device == 'cuda' else device),
                      capability=(torch.cuda.get_device_capability(0) if device == 'cuda' else None)),
        window_mode='request' if plan.get('request_window') else 'legacy',
        halo_us=int(FE.HALO_US),
        halo_range_us=plan.get('halo_range_us'),
        tensor_stats=[], checkpoint=None, source_sha256=plan['code_sha256'],
        scope='100-song baseline; unknown reference, Phira 75%, full-song output at 1000 updates',
        remaining_quality_gates=['20-song review', 'all applicable conditions', 'authorized human reference continuation',
                                 'multiple checkpoints and convergence', 'second converged candidate'])
    if continuation is not None:
        load_model_state(model, continuation['model'], strict=True)
        optimizer.load_state_dict(continuation['optimizer'])
        ema_state, ema_strict = continuation.get('ema'), True
        if scaler is not None:
            if continuation.get('scaler') is None:
                raise ValueError('Continuation lacks GradScaler state')
            scaler.load_state_dict(continuation['scaler'])
        torch.set_rng_state(continuation['cpu_rng'])
        if device == 'cuda':
            torch.cuda.set_rng_state_all(continuation['cuda_rng'])
        elif device == 'mps' and continuation.get('mps_rng') is not None:
            torch.mps.set_rng_state(continuation['mps_rng'])
        for key in ('updates', 'optimizer_updates', 'requests', 'valid_tokens',
                    'song_exposure', 'mode_exposure', 'curve', 'tensor_stats'):
            if key in continuation['progress']:
                report[key] = continuation['progress'][key]
        report['checkpoint'] = plan['resume_checkpoint']['path']
        report['checkpoint_sha256'] = plan['resume_checkpoint']['sha256']
        slot_steps = [float(state['step']) for state in optimizer.state.values() if 'step' in state]
        report['continuation'] = dict(source=plan['resume_checkpoint'],
            optimizer_slots=len(slot_steps), optimizer_step_min=min(slot_steps),
            optimizer_step_max=max(slot_steps), first_next_exposure=report['updates']+1)
        print(json.dumps(dict(phase='checkpoint_restored', **report['continuation'])), flush=True)
        del continuation
    if stage_state is not None:
        load_model_state(model, stage_state['model'], strict=True)
        optimizer.load_state_dict(stage_state['optimizer'])
        set_optimizer_learning_rate(optimizer, plan['learning_rate'])
        if plan.get('ema'):
            if not stage_state.get('ema'):
                raise ValueError('Stage plan enables EMA but source checkpoint has no EMA state')
            ema_state, ema_strict = stage_state['ema'], True
        if scaler is not None:
            if stage_state.get('scaler') is None:
                raise ValueError('Stage continuation lacks GradScaler state')
            scaler.load_state_dict(stage_state['scaler'])
        torch.set_rng_state(stage_state['cpu_rng'])
        if device == 'cuda':
            if stage_state.get('cuda_rng') is None:
                raise ValueError('Stage checkpoint lacks CUDA RNG state')
            torch.cuda.set_rng_state_all(stage_state['cuda_rng'])
        elif device == 'mps' and stage_state.get('mps_rng') is not None:
            torch.mps.set_rng_state(stage_state['mps_rng'])
        slot_steps = [float(state['step']) for state in optimizer.state.values() if 'step' in state]
        progress = stage_state.get('progress') or {}
        carried = ['model', 'optimizer'] + (['ema'] if plan.get('ema') else [])
        carried += (['scaler'] if scaler is not None else []) + ['rng']
        report['stage_from'] = dict(
            source=plan['stage_from'], parent_updates=stage_state['updates'],
            parent_optimizer_updates=progress.get('optimizer_updates'),
            first_exposure_step=1, carried=carried,
            reset=['updates', 'optimizer_updates', 'requests', 'valid_tokens', 'curve',
                   'tensor_stats', 'learning_rate_schedule', 'validation_panel', 'exposure'],
            optimizer_slots=len(slot_steps),
            optimizer_step_min=min(slot_steps) if slot_steps else None,
            optimizer_step_max=max(slot_steps) if slot_steps else None)
        if resume and prior_report is not None:
            report['stage_restart'] = dict(previous_phase=prior_report.get('phase'),
                previous_updates=prior_report.get('updates'),
                previous_error=prior_report.get('error'))
        print(json.dumps(dict(phase='stage_checkpoint_restored', **report['stage_from']),
                         ensure_ascii=False), flush=True)
        del stage_state
    initial = plan.get('initialize_from')
    if initial and not resume:
        saved = torch.load(ROOT/initial['checkpoint'], map_location='cpu', weights_only=False)
        prior = json.loads((ROOT/initial['report']).read_text())
        proof = json.loads((ROOT/initial['driver_probe']).read_text())
        prior_plan = json.loads((ROOT/initial['plan']).read_text())
        if (not proof['passed'] or saved['updates'] != proof['updates']
                or proof['checkpoint_sha256'] != sha(ROOT/initial['checkpoint'])
                or saved['plan_sha256'] != sha(ROOT/initial['plan'])
                or prior_plan['config'] != plan['config']
                or prior_plan['inputs_sha256'] != {k: plan['inputs_sha256'][k] for k in prior_plan['inputs_sha256']}):
            raise ValueError('Initial state does not match the verified driver probe and data contract')
        validate_weights_vocabulary(saved, vocab)
        load_model_state(model, saved['model']); optimizer.load_state_dict(saved['optimizer'])
        set_optimizer_learning_rate(optimizer, plan['learning_rate'])
        ema_state, ema_strict = saved.get('ema'), False
        torch.set_rng_state(saved['cpu_rng'])
        if device == 'mps' and saved.get('mps_rng') is not None:
            torch.mps.set_rng_state(saved['mps_rng'])
        elif device == 'cuda' and saved.get('cuda_rng') is not None:
            torch.cuda.set_rng_state_all(saved['cuda_rng'])
        report.update(updates=saved['updates'], optimizer_updates=saved['updates']//accum_steps,
            checkpoint=initial['checkpoint'],
            checkpoint_sha256=proof['checkpoint_sha256'],
            curve=[point for point in prior['curve'] if point['step'] <= saved['updates']],
            tensor_stats=prior['tensor_stats'], initialized_from=initial,
            train_s=proof['train_s'], preparation_s=proof['preparation_s'], evaluation_s=proof['evaluation_s'],
            latest_train_ce=proof['latest_train_ce'], gradient_norm=proof['gradient_norm'])
        report['timing_scope'] = proof.get('timing_scope', 'Verified driver and subsequent run time')
        for update in exposure['steps'][:saved['updates']]:
            for index in update['indices']:
                row = panel.records[index]
                report['requests'] += 1; report['valid_tokens'] += row['tokens']
                for field, key in [('song_exposure', row['component']), ('mode_exposure', row['mode'])]:
                    report[field][key] = report[field].get(key, 0)+1
        del saved
    if resume and not fresh_stage_start:
        report = json.loads(output.read_text())
        if report['plan_sha256'] != sha(plan_path) or report.get('complete'):
            raise ValueError('Run is complete or has another identity')
        if report.get('error'):
            # A transient crash/OOM after a completed optimizer checkpoint must
            # not force editing the report JSON by hand. Only resume when there
            # is an actual full checkpoint to roll back to; the pointer hash and
            # update-boundary checks below still run before any state is loaded.
            if not report.get('checkpoint') or int(report.get('updates', 0)) <= 0:
                raise ValueError('Failed run has no complete checkpoint to resume from')
            report['previous_error'] = report.pop('error')
            report['resumed_after_error_at_unix'] = time.time()
        if not report.get('checkpoint') or int(report.get('updates', 0)) <= 0:
            raise ValueError('Run has no complete checkpoint to resume from')
        checkpoint = ROOT/report['checkpoint']
        if sha(checkpoint) != report['checkpoint_sha256']:
            raise ValueError('Resume checkpoint changed')
        checkpoint_pointer = report['checkpoint']
        checkpoint_sha = report['checkpoint_sha256']
        previous_error = report.get('previous_error')
        resumed_after_error = report.get('resumed_after_error_at_unix')
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if saved.get('plan_sha256') != report['plan_sha256']:
            raise ValueError('Checkpoint belongs to another plan')
        report = restore_resume_report(report, saved,
            checkpoint=checkpoint_pointer, checkpoint_sha=checkpoint_sha)
        if previous_error is not None:
            report['previous_error'] = previous_error
        if resumed_after_error is not None:
            report['resumed_after_error_at_unix'] = resumed_after_error
        load_model_state(model, saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        ema_state, ema_strict = saved.get('ema'), True
        if saved['updates'] % accum_steps:
            raise ValueError('Checkpoint contains an incomplete gradient accumulation; cannot resume')
        if scaler is not None:
            if saved.get('scaler') is None:
                raise ValueError('FP16 checkpoint lacks GradScaler state')
            scaler.load_state_dict(saved['scaler'])
        torch.set_rng_state(saved['cpu_rng'])
        if device == 'mps' and saved.get('mps_rng') is not None:
            torch.mps.set_rng_state(saved['mps_rng'])
        if device == 'cuda' and saved.get('cuda_rng') is not None:
            torch.cuda.set_rng_state_all(saved['cuda_rng'])
        del saved
    init_weights = plan.get('init_weights')
    if init_weights and not resume:
        saved = torch.load(ROOT/init_weights, map_location='cpu', weights_only=False)
        current = base_model.state_dict()
        incoming = canonical_state_dict(saved['model'])
        if set(incoming) != set(current):
            raise ValueError('init_weights does not match the model parameter names')
        validate_weights_vocabulary(saved, vocab)
        load_model_state(model, {key: value.to(current[key].dtype)
                                 for key, value in incoming.items()})
        report['initialized_weights'] = dict(path=init_weights,
            source_updates=saved.get('updates'))
        del saved
    if plan.get('ema'):
        ema = ParameterEMA(base_model, float(plan['ema'].get('decay', .999)))
        if ema_state is not None:
            ema.load_state_dict(ema_state, base_model)
        elif ema_strict and report['optimizer_updates']:
            raise ValueError('Plan enables EMA but the resumed checkpoint has no EMA state')
        report['ema'] = dict(decay=ema.decay, bias_corrected=True, restored_updates=ema.updates)
    del ema_state
    GPU_NAME = torch.cuda.get_device_name(0) if device == 'cuda' else device
    started = time.monotonic()
    print(json.dumps(dict(phase='boot', revision=sha(Path(__file__)),
        gpu=GPU_NAME, micro=microbatch, accum=accum_steps,
        relative=bool(plan.get('counterfactual_relative'))), ensure_ascii=False), flush=True)
    if plan.get('mert_prefetch') and plan.get('mert_features'):
        # Warm the OS page cache for every song touched by the frozen exposure.
        # The window reads then become memory reads instead of Volume round trips.
        prefetch_tick = time.monotonic()
        seen = set()
        files = []
        for update in exposure['steps']:
            for index in update['indices']:
                audio = panel.records[index]['audio_sha256']
                if audio in seen:
                    continue
                seen.add(audio)
                features_value = Path(plan['mert_features'])
                features_root = features_value if features_value.is_absolute() else ROOT / features_value
                folder = features_root / audio
                for name in ('L12.npy', 'L23.npy', 'mel10_complete.npy', 'times_s.npy'):
                    path = folder / name
                    if path.is_file():
                        files.append(path)
        total_bytes = sum(path.stat().st_size for path in files)
        cap = float(plan.get('mert_prefetch_max_gb', 10.)) * 2**30
        if total_bytes <= cap:
            for path in files:
                with path.open('rb') as stream:
                    while stream.read(8*2**20):
                        pass
            report['mert_prefetch_s'] = time.monotonic() - prefetch_tick
            report['mert_prefetch_bytes'] = total_bytes
            report['mert_prefetch_songs'] = len(seen)
        else:
            report['mert_prefetch_skipped_bytes'] = total_bytes

    def panel_row(index, controls=None):
        row = panel.row(index, controls=controls)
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

    def collate_cpu(indices, *, controls=None):
        inputs, sequence = collate([panel_row(i, None if controls is None else controls[j])
            for j, i in enumerate(indices)], input_shapes=plan.get('input_shapes'),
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

    def batch(indices, *, controls=None):
        return to_device(*collate_cpu(indices, controls=controls))

    def save(phase):
        if graph_step is not None:
            report['cuda_graph'] = graph_step.summary()
        if gpu_samples:
            utils = [u for _, u, _ in gpu_samples if u is not None]
            mems = [m for _, _, m in gpu_samples if m is not None]
            if utils:
                report['gpu_util_mean_percent'] = round(sum(utils)/len(utils), 2)
                report['gpu_util_max_percent'] = max(utils)
            if mems:
                report['gpu_memory_max_mib'] = max(mems)
        report.update(phase=phase, attempt_wall_s=time.monotonic()-started, memory=memory(device),
                      observed_at_unix=time.time())
        write_json(output, report)
        print(json.dumps(dict(phase=phase, step=report['updates'], elapsed=report['attempt_wall_s'])), flush=True)

    def checkpoint():
        if report['updates'] % accum_steps:
            raise ValueError('Checkpoint requires a complete optimizer update')
        path = ROOT/plan['checkpoint_dir']/f"step-{report['updates']:04d}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            # Crash between writing the checkpoint and save('training') leaves a
            # valid file on disk while the report still points at the previous
            # step. Reuse it only when it is exactly this step/plan.
            if not existing_checkpoint_matches(path, report['updates'], report['plan_sha256']):
                raise FileExistsError('Existing checkpoint cannot be verified for this step/plan; inspect rather than overwrite')
            path.with_suffix('.partial').unlink(missing_ok=True)
            report.update(checkpoint=portable_path(path), checkpoint_sha256=sha(path))
        else:
            temporary = path.with_suffix('.partial')
            torch.save(dict(model={k: v.detach().cpu() for k, v in canonical_state_dict(
                    model.state_dict()).items()},
                optimizer=optimizer.state_dict(), config=asdict(base_model.c), vocabulary=asdict(vocab),
                ema=ema.state_dict(base_model) if ema is not None else None, updates=report['updates'],
                progress=report.copy(),
                scaler=scaler.state_dict() if scaler is not None else None,
                plan_sha256=report['plan_sha256'], cpu_rng=torch.get_rng_state(),
                mps_rng=torch.mps.get_rng_state() if device == 'mps' else None,
                cuda_rng=torch.cuda.get_rng_state_all() if device == 'cuda' else None), temporary)
            temporary.replace(path)
            report.update(checkpoint=portable_path(path), checkpoint_sha256=sha(path))
        archived = archive_checkpoint(path, plan, report['plan_sha256'], report['updates'],
                                      checkpoint_sha256=report['checkpoint_sha256'])
        report.update(archived_checkpoint=portable_path(archived),
                      archived_checkpoint_sha256=report['checkpoint_sha256'])
        # Persist the new checkpoint pointer before pruning the previous one,
        # otherwise a crash between prune and the caller's save leaves the
        # report pointing at a deleted file.
        save('checkpoint')
        keep = retained_checkpoint_count(plan)
        if keep > 0:
            saved_files = sorted(path.parent.glob('step-*.pt'),
                                 key=lambda item: (checkpoint_number(item), item.name))
            for old in saved_files[:-keep]:
                if old != path:
                    old.unlink(missing_ok=True)

    def light_checkpoint():
        path = ROOT/plan['checkpoint_dir']/f"light-step-{report['updates']:04d}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            return
        temporary = path.with_suffix('.partial')
        light_ema = None
        if ema is not None:
            light_ema = dict(decay=ema.decay, updates=ema.updates, bias_corrected=True,
                model={k: v.half() for k, v in ema.model_state_dict(base_model).items()})
        torch.save(dict(model={k: v.detach().cpu().half() for k, v in canonical_state_dict(
                model.state_dict()).items()},
            config=asdict(base_model.c), vocabulary=asdict(vocab), ema=light_ema, updates=report['updates'],
            plan_sha256=report['plan_sha256']), temporary)
        temporary.replace(path)
        report['light_checkpoint'] = portable_path(path)
        keep = int(plan.get('light_checkpoint_keep', 2))
        saved = sorted(path.parent.glob('light-step-*.pt'),
                       key=lambda item: (checkpoint_number(item), item.name))
        for old in saved[:-keep]:
            if old != path:
                old.unlink(missing_ok=True)

    def evaluate():
        tick = time.monotonic()
        point = evaluate_validation(model, panel, plan, device=device, batch=batch, ema=ema, root=ROOT)
        sync(device)
        report['evaluation_s'] += time.monotonic()-tick
        report['curve'].append(dict(step=report['updates'], valid_tokens=report['valid_tokens'],
            requests=report['requests'], **point))
        model.train()
        save('heldout_teacher_diagnostic')

    last_evaluated_step = None
    try:
        if fresh_stage_start:
            save('actual_tensor_preflight')
            for index in plan['tensor_probe_indices']:
                row = panel_row(index)
                report['tensor_stats'].append(dict(index=index,
                    tensors={section: {k: tensor_health(v) for k, v in values.items()} for section, values in row.items()}))
            if not plan.get('skip_initial_eval'):
                evaluate()
            save('stage_transition_initialized')
        elif not resume and not initial and not plan.get('resume_checkpoint'):
            save('actual_tensor_preflight')
            for index in plan['tensor_probe_indices']:
                row = panel_row(index)
                report['tensor_stats'].append(dict(index=index,
                    tensors={section: {k: tensor_health(v) for k, v in values.items()} for section, values in row.items()}))
            if not plan.get('skip_initial_eval'):
                evaluate()
        elif initial and not resume:
            save('initialized_from_verified_driver_checkpoint')
        if plan.get('learning_eval') and not plan.get('requirement_eval'):
            from beatfcn.train.learning_evaluation import run_checkpoint_screen
            from beatfcn.train.deadlines import preparation_deadline
            with preparation_deadline(plan['learning_eval']['max_wall_s']+30, label='Held-out evaluation'):
                report['learning_evaluation'] = run_checkpoint_screen(model, panel, plan, root=ROOT, device=device)
            save('learning_evaluation_ready')
        if plan.get('requirement_eval') and plan['requirement_eval'].get('evaluate_at_start', True):
            from beatfcn.train.periodic_requirements import evaluate_training_checkpoint
            if report['updates'] and report.get('checkpoint_sha256'):
                tick_eval = time.monotonic()
                report.setdefault('requirement_evaluations', []).append(evaluate_training_checkpoint(
                    model, panel, plan, report, root=ROOT, device=device,
                    remaining_wall_s=plan['max_train_wall_s']-(time.monotonic()-started)))
                report['evaluation_s'] += time.monotonic()-tick_eval
                save('requirement_startup_evaluation_ready')
        model.train()
        lookahead = int(plan.get('prefetch_lookahead', 6))
        prefetch_pool = None
        if loader_iter is None:
            prefetch_pool = ThreadPoolExecutor(max_workers=int(plan.get('prefetch_workers', 2)),
                thread_name_prefix='panel-prep')

        def prepare_step(update):
            prepared = []
            for offset in range(0, 4, microbatch):
                ids = update['indices'][offset:offset+microbatch]
                controls = []
                for index, specified in zip(ids, update['specified_condition_fields'][offset:offset+microbatch]):
                    row = panel.records[index]
                    if row['split'] != 'train':
                        raise ValueError('Training exposure touches validation')
                    control = np.asarray(row['controls'], np.float32).copy()
                    hide = [i for i in range(len(control)) if i not in specified]
                    control[hide, :3] = 0
                    controls.append(control)
                inp, sequence = collate_cpu(ids, controls=controls)
                prepared.append((ids, inp, sequence))
            return prepared

        def objective(inp, sequence, *, type_ce_group_requests=None, onset_pos_weight=None):
            if onset_settings is not None:
                logits, aux = model(inp, sequence, return_aux=True)
                return exposure_group_loss(logits, sequence, plan.get('loss'), aux=aux,
                    type_ce_group_requests=type_ce_group_requests,
                    onset_pos_weight=onset_pos_weight)
            return exposure_group_loss(model(inp, sequence), sequence, plan.get('loss'),
                type_ce_group_requests=type_ce_group_requests,
                onset_pos_weight=onset_pos_weight)

        def forward_loss(inp, sequence, **context):
            if autocast_dtype is not None and torch.device(device).type == 'cuda':
                with torch.autocast('cuda', dtype=autocast_dtype):
                    return objective(inp, sequence, **context)
            return objective(inp, sequence, **context)

        if plan.get('compile_loss'):
            if device != 'cuda' or graph_step is not None or plan.get('compile'):
                raise ValueError('Compiled loss requires CUDA without another graph/compile wrapper')
            try:
                from beatfcn.train.compiled_training import prepare_compiled_loss
            except ModuleNotFoundError:
                raise SystemExit('compile_loss needs beatfcn/train/compiled_training.py (retired with the P1 line); drop it from the plan')
            if loader is None:
                raise ValueError('Compiled loss preflight requires the production dataset')
            warm_item = loader.dataset[0]
            if warm_item['step'] != report['updates']+exposure_stride:
                raise ValueError('Cold preparation and resume exposure position disagree')
            warm_batches = warm_item['batches']
            if not warm_batches:
                raise ValueError('Compiled loss preflight requires a nonempty real batch')
            warm_inputs, warm_sequence = to_device(warm_batches[0][1], warm_batches[0][2])
            memory_callback = None
            if plan.get('memory_probe'):
                try:
                    from beatfcn.train.compiled_training import probe_training_memory
                except ModuleNotFoundError:
                    raise SystemExit('memory_probe needs beatfcn/train/compiled_training.py (retired with the P1 line)')
                memory_settings = plan['memory_probe']
                memory_path = ROOT/memory_settings['path']
                if sha(memory_path) != memory_settings['sha256']:
                    raise ValueError('Memory probe identity changed')
                memory_protocol = json.loads(memory_path.read_text())
                if (memory_protocol['tape_sha256'] != plan['inputs_sha256'][plan['tape']]
                        or memory_protocol['exposure_sha256'] != plan['inputs_sha256'][plan['exposure']]):
                    raise ValueError('Memory probe data identity changed')
                probe_dataset = build_exposure_loader(panel, exposure, microbatch=microbatch,
                    num_workers=0, pin_memory=False, start_update=0, **loader_settings).dataset
                memory_callback = lambda fn: probe_training_memory(fn, model, optimizer,
                    probe_dataset, memory_protocol, ROOT/plan['resume_checkpoint']['path'], device)
            forward_loss, report['compile_preflight'] = prepare_compiled_loss(
                forward_loss, model, optimizer, warm_inputs, warm_sequence,
                output=ROOT/plan['compile_trace_dir'],
                options=plan['compile_loss'].get('options', {}),
                mode=plan['compile_loss'].get('mode', 'full'), memory_probe=memory_callback)
            del warm_inputs, warm_sequence, warm_batches
            save('compiled_training_ready')
        contrast_settings = plan.get('condition_contrast')
        if contrast_settings and graph_step is not None:
            raise ValueError('condition_contrast is not supported with CUDA Graph capture')
        if graph_step is not None:
            # Capture every sequence bucket before any prefetch thread exists.
            # This keeps cudaHostAlloc/pin_memory out of capture, and removes
            # warmup/capture stalls from the measured training window.
            capture_tick = time.monotonic()
            graph_step.set_scale(scaler.get_scale() if scaler is not None else 1.)
            captured_buckets = precapture_graph(
                graph_step, exposure, panel, plan, microbatch, exposure_stride,
                prepare_step, to_device, onset_settings,
                dataset=getattr(loader, 'dataset', None))
            optimizer.zero_grad(set_to_none=False)
            sync(device)
            report['graph_precapture_s'] = time.monotonic()-capture_tick
            report['graph_precapture_buckets'] = captured_buckets
            report['cuda_graph'] = graph_step.summary()
        if device == 'cuda':
            threading.Thread(target=gpu_sampler, daemon=True).start()
        pending = collections.deque() if loader_iter is None else None
        next_to_prepare = report['updates'] if loader_iter is None else None
        accum_count = 0
        profile_next_micro = bool(plan.get('profile_first_micro'))
        resources = None
        resource_started = time.monotonic()
        if device == 'cuda' and plan.get('resource_guard'):
            from beatfcn.train.training_resources import TrainingResources
            resources = TrainingResources(plan['resource_guard'].get('minimum_util', 85.))
        try:
            for update_index in range(report['updates'], len(exposure['steps']), exposure_stride):
                update = exposure['steps'][update_index]
                if time.monotonic()-started > plan['max_train_wall_s'] and accum_count == 0:
                    if not report['checkpoint'] or not report['checkpoint'].endswith(f"{report['updates']:04d}.pt"):
                        checkpoint()
                    save('bounded_training_yield')
                    return
                if loader_iter is not None:
                    tick_wait = time.monotonic()
                    item = next(loader_iter)
                    report['preparation_s'] += time.monotonic()-tick_wait
                    prepared = item['batches']
                    update = dict(indices=item['indices'], effective_update=item['step'])
                else:
                    while len(pending) < lookahead and next_to_prepare < len(exposure['steps']):
                        pending.append(prefetch_pool.submit(prepare_step, exposure['steps'][next_to_prepare]))
                        next_to_prepare += 1
                    tick_wait = time.monotonic()
                    prepared = pending.popleft().result()
                    report['preparation_s'] += time.monotonic()-tick_wait
                step = update['effective_update']
                if step != report['updates']+exposure_stride:
                    raise ValueError('Exposure updates are discontinuous')
                group_type_requests = group_onset_pos_weight = None
                if microbatch < 4:
                    group_type_requests, group_onset_pos_weight = microbatch_group_context(
                        prepared, plan, onset_settings)
                if accum_count == 0:
                    if schedule_settings:
                        report['learning_rate'] = update_learning_rate(optimizer,
                            report['optimizer_updates'], schedule_total,
                            base_lr=plan['learning_rate'], **schedule_settings)
                        report['learning_rate_schedule_total_updates'] = schedule_total
                    optimizer.zero_grad(set_to_none=graph_step is None)
                    if graph_step is not None:
                        graph_step.set_scale(scaler.get_scale() if scaler is not None else 1.)
                    loss_sum_gpu = torch.zeros((), device=device)
                    unscaled_sum_gpu = torch.zeros((), device=device)
                    unscaled_requests = 0
                    replay_events = []
                step_tokens = 0
                step_frames = 0
                step_tok_ce = 0.
                step_tok_ce_requests = 0
                step_tok_ce_weight = 0
                now_loss_entries = []
                batch_composition = []
                for ids, cpu_inputs, cpu_sequence in prepared:
                    tick = time.monotonic()
                    if step == 1:
                        try:
                            print(json.dumps(dict(phase='shapes',
                                inputs={key: list(value.shape)
                                        for key, value in cpu_inputs.items()
                                        if hasattr(value, 'shape')},
                                sequence={key: list(value.shape)
                                          for key, value in cpu_sequence.items()
                                          if hasattr(value, 'shape')}),
                                ensure_ascii=False), flush=True)
                        except (AttributeError, TypeError):
                            pass
                    inp, sequence = to_device(cpu_inputs, cpu_sequence)
                    batch_composition.append(dict(
                        modes=[panel.records[i]['mode'] for i in ids],
                        valid_lengths=cpu_sequence['valid'].sum(-1).tolist(),
                        padded_tokens=int(cpu_sequence['targets'].shape[1])))
                    report['preparation_s'] += time.monotonic()-tick
                    tick = time.monotonic()
                    weight = len(ids)/4/accum_steps
                    scale = scaler.get_scale() if scaler is not None else 1.
                    graph_loss = None
                    loss = None
                    if device == 'cuda':
                        event_start = torch.cuda.Event(enable_timing=True)
                        event_end = torch.cuda.Event(enable_timing=True)
                        event_start.record()
                    if graph_step is not None:
                        graph_step.set_scale(scale)
                        if group_type_requests is not None:
                            graph_step.set_type_group(group_type_requests)
                        graph_loss = graph_step.run(inp, sequence, weight,
                            allow_capture=False)
                        if graph_loss is not None:
                            loss_sum_gpu.add_(graph_loss.detach() / scale)
                    micro_profiler = None
                    if graph_loss is None and profile_next_micro:
                        micro_profiler = torch.profiler.profile(activities=[
                            torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA])
                        micro_profiler.start()
                    if graph_loss is None:
                        main_loss = forward_loss(inp, sequence,
                            type_ce_group_requests=group_type_requests,
                            onset_pos_weight=group_onset_pos_weight)
                        if contrast_settings:
                            intensity = inp.get('intensity')
                            if intensity is None:
                                raise ValueError('condition_contrast requires an intensity input')
                            shuffled = intensity.clone()
                            if intensity.shape[-1] == 3:
                                shuffled[:, :, 0] = intensity[:, :, 0].flip(1)
                            else:
                                shuffled = intensity.flip(1)
                            contrast_inp = dict(inp)
                            contrast_inp['intensity'] = shuffled
                            shuffled_loss = forward_loss(contrast_inp, sequence,
                                type_ce_group_requests=group_type_requests,
                                onset_pos_weight=group_onset_pos_weight)
                            margin = float(contrast_settings.get('margin', 0.))
                            contrast = torch.relu(margin + main_loss - shuffled_loss)
                            main_loss = main_loss + float(contrast_settings.get('weight', 1.))*contrast
                        loss = main_loss * weight
                        if scaler is not None:
                            scaler.scale(loss).backward()
                        else:
                            loss.backward()
                        loss_sum_gpu.add_(loss.detach())
                    if micro_profiler is not None:
                        micro_profiler.stop()
                        operators = [event.key for event in micro_profiler.key_averages()
                                     if 'attention' in event.key]
                        report['attention_operators'] = operators
                        print(json.dumps(dict(phase='attention_kernel_probe', operators=operators)), flush=True)
                        if not any('_efficient_attention' in op or '_flash_attention' in op
                                   for op in operators):
                            raise RuntimeError('Expected fused attention kernels were not selected')
                        profile_next_micro = False
                    if device == 'cuda':
                        event_end.record()
                        replay_events.append((event_start, event_end))
                    micro = (graph_loss.detach()/scale) if graph_loss is not None else loss
                    if micro is not None and weight:
                        main_loss_value = micro.detach()/float(weight)
                        micro_loss = float(main_loss_value)
                        if micro_loss == micro_loss and abs(micro_loss) != float('inf'):
                            loss_window.append((micro_loss, len(ids)))
                            del loss_window[:-25]
                            now_loss_entries.append((micro_loss, len(ids)))
                            unscaled_sum_gpu.add_(main_loss_value * len(ids))
                            unscaled_requests += len(ids)
                            try:
                                micro_tokens = int(sequence['valid'].sum())
                            except (KeyError, TypeError):
                                micro_tokens = 0
                            if micro_tokens:
                                step_tok_ce += micro_loss*len(ids)
                                step_tok_ce_requests += len(ids)
                                step_tok_ce_weight += micro_tokens
                    report['train_s'] += time.monotonic()-tick
                    # Actual (possibly edited) target tokens, not the native tape count.
                    step_tokens += int(cpu_sequence['valid'].sum())
                    try:
                        first = next(iter(cpu_inputs.values()))
                        if hasattr(first, 'ndim') and first.ndim >= 2:
                            step_frames = max(step_frames, int(first.shape[1]))
                    except (StopIteration, AttributeError, TypeError):
                        pass
                    del inp, sequence, loss, graph_loss
                tick = time.monotonic()
                accum_count += exposure_stride
                stepped = accum_count >= accum_steps
                if stepped:
                    if scaler is not None:
                        scaler.unscale_(optimizer)
                    if plan.get('gradient_diagnostics'):
                        report['per_layer_preclip_norm'] = {
                            key: finite_or_none(value) for key, value in gradient_norms(model).items()}
                    # With a GradScaler a non-finite gradient is normal (its step is
                    # skipped and the scale shrinks); raising here would crash the
                    # run instead of letting AMP recover. Without a scaler (fp32/bf16)
                    # keep the hard error.
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.,
                        error_if_nonfinite=scaler is None)
                    finite = bool(torch.isfinite(norm))
                    if scaler is not None:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    if ema is not None and finite:
                        ema.update()
                    record_optimizer_update_health(report, step, finite)
                    accum_count = 0
                    report['optimizer_updates'] = report.get('optimizer_updates', 0)+1
                    report['latest_train_objective'] = finite_or_none(loss_sum_gpu)
                    report['latest_train_ce'] = finite_or_none(loss_sum_gpu) if not plan.get('loss') else None
                    report['latest_train_ce_unscaled'] = (
                        finite_or_none(float(unscaled_sum_gpu)/unscaled_requests)
                        if not plan.get('loss') and unscaled_requests else None)
                    if (device == 'cuda' and plan.get('empty_cache_every', 5)
                            and step % int(plan.get('empty_cache_every', 5)) == 0):
                        # Reserved memory crept across changing sequence shapes
                        # until an 80 GB card ran out; release cached blocks.
                        torch.cuda.empty_cache()
                    if device == 'cuda' and replay_events:
                        report['gpu_work_s'] = report.get('gpu_work_s', 0.) + sum(
                            start.elapsed_time(end) / 1000. for start, end in replay_events)
                        replay_events.clear()
                else:
                    norm = None
                report['train_s'] += time.monotonic()-tick
                update_fields = dict(updates=step,
                    valid_tokens=report['valid_tokens']+step_tokens, requests=report['requests']+4*exposure_stride)
                if norm is not None:
                    update_fields['gradient_norm'] = finite_or_none(norm)
                report.update(update_fields)
                for index in update['indices']:
                    row = panel.records[index]
                    for field, key in [('song_exposure', row['component']), ('mode_exposure', row['mode'])]:
                        report[field][key] = report[field].get(key, 0)+1
                if stepped and resources is not None:
                    try:
                        report['resource_guard'] = resources.observe(
                            elapsed_s=time.monotonic()-resource_started,
                            data_wait_s=report['preparation_s'])
                    except RuntimeError:
                        checkpoint()
                        save('resource_guard_stopped')
                        raise
                control_file = plan.get('yield_control_file')
                if stepped and control_file and (ROOT/control_file).is_file():
                    checkpoint()
                    save('operator_checkpoint_yield')
                    return
                light_every = int(plan.get('light_checkpoint_every', 0))
                if stepped and light_every and step % light_every == 0:
                    light_checkpoint()
                log_every = int(plan.get('log_every', 1))
                if log_every and step % log_every == 0:
                    sample = gpu_samples[-1] if gpu_samples else (0, None, None)
                    print(json.dumps(dict(phase='train', step=step,
                        updates=report.get('optimizer_updates'),
                        tok_ce=(round(step_tok_ce/step_tok_ce_requests, 5)
                                if step_tok_ce_requests else None),
                        loss_scope='composite objective; tok_ce is legacy naming, not pure CE',
                        composition=batch_composition,
                        source_exposures=[dict(step=source['effective_update'],rates=source.get('rates'))
                            for source in exposure['steps'][step-exposure_stride:step]],
                        tokens=step_tok_ce_weight,
                        loss=(round(weighted_mean(loss_window), 5) if loss_window else None),
                        loss_now=(round(weighted_mean(now_loss_entries), 5) if now_loss_entries else None),
                        objective=report.get('latest_train_objective'),
                        ce=report.get('latest_train_ce_unscaled'),
                        grad=report.get('gradient_norm'),
                        lr=report.get('learning_rate'),
                        gpu=GPU_NAME,
                        gpu_util=sample[1], gpu_mem_mib=sample[2],
                        gpu_util_interval=report.get('resource_guard', {}).get('util_mean'),
                        gpu_util_rolling=report.get('resource_guard', {}).get('util_rolling_mean'),
                        mem_alloc_mib=(round(torch.cuda.memory_allocated()/2**20)
                                       if device == 'cuda' else None),
                        mem_peak_mib=(round(torch.cuda.max_memory_allocated()/2**20)
                                      if device == 'cuda' else None),
                        frames=(step_frames or None),
                        elapsed=round(time.monotonic()-started, 2),
                        prep_s=round(report.get('preparation_s', 0.), 3),
                        train_s=round(report.get('train_s', 0.), 3)), ensure_ascii=False), flush=True)
                    if device == 'cuda':
                        torch.cuda.reset_peak_memory_stats()
                if checkpoint_due(plan, step, stepped):
                    checkpoint()
                    save('training')
                if evaluation_due(plan, step):
                    evaluate()
                    last_evaluated_step = step
                if stepped and plan.get('requirement_eval'):
                    from beatfcn.train.periodic_requirements import requirement_due, evaluate_training_checkpoint
                    if requirement_due(report['optimizer_updates'], plan['requirement_eval']):
                        if not report.get('checkpoint') or not report['checkpoint'].endswith(f'step-{step:04d}.pt'):
                            checkpoint()
                        tick_eval = time.monotonic()
                        report.setdefault('requirement_evaluations', []).append(evaluate_training_checkpoint(
                            model, panel, plan, report, root=ROOT, device=device,
                            remaining_wall_s=plan['max_train_wall_s']-(time.monotonic()-started)))
                        report['evaluation_s'] += time.monotonic()-tick_eval
                        save('periodic_requirement_evaluation_ready')
                if stepped and plan.get('benchmark_v2'):
                    # After any due checkpoint save; EMA weights when EMA is on.
                    # Bounded by benchmark_v2.max_wall_s; failures are recorded
                    # in the entry and never stop training.
                    from beatfcn.train.periodic_requirements import periodic_benchmark_step
                    bench_entry = periodic_benchmark_step(model, panel, plan, report, root=ROOT,
                                                          device=device, ema=ema)
                    if bench_entry is not None:
                        report['evaluation_s'] += bench_entry['elapsed_s']
                        save('periodic_benchmark_v2_ready')
                        model.train()
                if yield_after is not None and step >= yield_after and stepped:
                    if not report['checkpoint'] or not report['checkpoint'].endswith(f"{step:04d}.pt"):
                        checkpoint()
                    save('explicit_driver_probe_yield')
                    return
        finally:
            if prefetch_pool is not None:
                prefetch_pool.shutdown(wait=False)
            if loader is not None:
                del loader_iter
                del loader
            gpu_stop.set()
            if resources is not None:
                resources.close()
        final_step = report['updates']
        if final_step:
            # The recipe's last eval/checkpoint cadence may land before the final
            # optimizer update (e.g. 9600 steps with checkpoints up to 9000).
            # Persist and evaluate the actual final model before marking complete.
            final_name = f'step-{final_step:04d}.pt'
            if not report.get('checkpoint') or not report['checkpoint'].endswith(final_name):
                checkpoint()
                save('training')
            already_evaluated = any(point.get('step') == final_step
                                    for point in report.get('curve', []))
            if last_evaluated_step != final_step and not already_evaluated:
                evaluate()
        model.eval()
        if plan.get('skip_generation'):
            del optimizer
            report.update(complete=True, phase='complete_training_only',
                latest_train_ce=report.get('latest_train_ce'))
            save('complete_training_only')
            return
        del optimizer
        save('whole_song_generation')
        evaluation = json.loads((ROOT/plan['evaluation20']).read_text())['records']
        if len(evaluation) != 20 or len({r['component'] for r in evaluation}) != 20:
            raise ValueError('Twenty independent evaluation songs required')
        songs = [dict(chart_id=r['chart_id'], audio_sha256=r['audio_sha256'], mode=r['mode'],
                      duration_us=panel.features.records[r['audio_sha256']]['duration_us']) for r in evaluation]
        target = ROOT/plan['generation_output']
        gen = dict(id=plan['id']+'-whole-song-1000', complete=False, checkpoint=report['checkpoint'],
            checkpoint_sha256=report['checkpoint_sha256'], evaluation20=plan['evaluation20'],
            plan_sha256=report['plan_sha256'], song_files={}, song_progress={}, expected_songs=20,
            optimizer_updates=report['optimizer_updates'])

        def progress(song):
            path = ROOT/plan['generation_dir']/(song['chart_id'].replace(':', '-')+'.json')
            write_json(path, song)
            gen['song_files'][song['chart_id']] = portable_path(path)
            gen['song_progress'][song['chart_id']] = dict(complete=song['complete'], failure=song['failure'],
                generated_notes=len(song['events']), completed_until_us=song['next_start_us'], duration_us=song['duration_us'])
            gen['completed_songs'] = sum(s['complete'] for s in gen['song_progress'].values())
            gen['last_progress_at_unix'] = time.time()
            write_json(target, gen)

        intensity_provider = None
        if plan['config'].get('intensity_dim'):
            settings = plan.get('reference_intensity') or plan.get('intensity') or {}
            if plan['data_contract_version'] == 2:
                # Training renders every curve (and the unconditional request)
                # on the counterfactual_cell_us grid (100 ms); generation must
                # see the same grid, not requested_density_curve's 500 ms /
                # one-token-per-segment layout.
                curves = plan.get('generation_density_curves', {})
                render_cell = int(plan.get('counterfactual_cell_us', 100_000))
                intensity_provider = lambda audio, start, end: grid_density_curve(
                    curves.get(audio, []), start, end, cell_us=render_cell, scale=settings.get('scale', 16.))
            else:
                from beatfcn.train.intensity_curve import audio_intensity_curve
                intensity_provider = lambda audio, start, end: audio_intensity_curve(
                    panel.features, audio, start, end, cell_us=settings.get('cell_us', 500_000),
                    scale=settings.get('scale', 16.), mode=plan['generation_intensity'])
        timing_provider = None
        if plan.get('charter_timing') and plan['config'].get('beat_features'):
            from beatfcn.train.charter_timing import ChartTimingTable, normalize_charter_timing
            timing_table = ChartTimingTable.from_settings(
                normalize_charter_timing(plan['charter_timing']), root=ROOT)
            timing_provider = lambda state, request: timing_table.segments(state['chart_id'])
        alternative_provider = None
        if plan.get('alternative_context') is not None and plan.get('alternative_context') is not False:
            from beatfcn.train.alternative_context import (normalize_alternative_context,
                sibling_provider)
            from beatfcn.train.history_context import chart_arrays
            alt_settings = normalize_alternative_context(plan['alternative_context'])
            charts = getattr(panel, 'charts', ()) or ()
            by_song = {}
            for chart_index, chart in enumerate(charts):
                by_song.setdefault((chart['audio_sha256'], chart['mode'], chart.get('split')), []).append(
                    (chart_index, chart))
            chart_by_id = {chart['chart_id']: (chart_index, chart)
                           for chart_index, chart in enumerate(charts)}
            sibling_map = {}
            for record in evaluation:
                target_ref = chart_by_id.get(record['chart_id'])
                target_split = target_ref[1].get('split') if target_ref else record.get('split')
                candidates = [item for item in by_song.get(
                    (record['audio_sha256'], record['mode'], target_split), ())
                    if item[1]['chart_id'] != record['chart_id']]
                if not candidates:
                    continue
                sibling_index, sibling_chart = sorted(
                    candidates, key=lambda item: item[1]['chart_id'])[0]
                sibling_map[record['chart_id']] = (
                    sibling_chart['chart_id'], chart_arrays(panel, sibling_index))
            if sibling_map:
                alternative_provider = sibling_provider(sibling_map, pad_s=alt_settings['pad_s'])
        history_reference = (plan.get('history_context') is not None
                             and plan.get('history_context') is not False)
        generated = generate_complete_songs(model, panel.features, songs, device=device,
            batch_size=plan['generation_batch_size'], token_cap=plan['generation_token_cap'],
            max_wall_s=plan['max_generation_wall_s'], history_reference=history_reference, on_progress=progress,
            input_shapes=plan.get('input_shapes'), intensity_provider=intensity_provider,
            timing_provider=timing_provider, alternative_provider=alternative_provider)
        gen.update(complete=generated['complete'], wall_s=generated['wall_s'],
            completed_songs=sum(s['complete'] for s in generated['songs']),
            failures={s['chart_id']: s['failure'] for s in generated['songs'] if s['failure']},
            history_reference=bool(generated.get('history_reference', history_reference)),
            history_reference_requested=bool(history_reference),
            human_review_complete=False)
        write_json(target, gen)
        report['generation'].append(dict(step=report['updates'], report=plan['generation_output'],
            complete_songs=gen['completed_songs'], expected_songs=20, human_review_complete=False))
        report['complete'] = True
        save('awaiting_twenty_song_review')
    except Exception as exc:
        report.update(error=f'{type(exc).__name__}: {exc}', complete=False)
        save('failed')
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--yield-after', type=int)
    args = parser.parse_args()
    if args.yield_after is not None and args.yield_after < 1:
        parser.error('--yield-after must be positive')
    run(args.plan, args.resume, args.yield_after)
