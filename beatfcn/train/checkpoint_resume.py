"""Validate exact training-state continuation across execution-only repairs."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import warnings

import torch

from beatfcn.model.full_event_model import FullEventConfig

ROOT = Path(__file__).resolve().parents[2]

DEFAULT_PHYSICAL_MICROBATCH = 2
SUPPORTED_PHYSICAL_MICROBATCHES = (1, 2, 3, 4, 8, 16)

SCIENTIFIC_FIELDS = (
    'data_contract_version', 'seed', 'config', 'tape', 'mert_features', 'features',
    'exposure', 'steps', 'accum_steps', 'autocast',
    'learning_rate', 'optimizer', 'learning_rate_schedule', 'loss',
    'mel_normalization', 'inputs_sha256', 'counterfactual_rates',
    'counterfactual_cell_us', 'counterfactual_relative',
    # Recipe v2: codec/vocabulary, EMA definition, counterfactual treatment
    # mix + condition dropout + curve grid, onset supervision, LR budget.
    'vocabulary', 'ema', 'counterfactual', 'counterfactual_curve_cell_us',
    'onset_supervision', 'optimizer_updates', 'request_window', 'halo_us', 'halo_range_us',
)
# Absent and the default value mean the same recipe for these fields.
_DEFAULT_EQUIVALENT = dict(vocabulary={}, onset_supervision=None, ema=None,
                           request_window=False, halo_us=4_000_000)

# A stage transition may change data, exposure order, validation panel, budget
# and LR schedule, but it carries model + optimizer + EMA state forward. These
# model/objective/input-representation contracts must therefore stay identical.
STAGE_LOCKED_FIELDS = (
    'data_contract_version', 'config', 'autocast', 'optimizer', 'loss',
    'mel_normalization', 'counterfactual_rates', 'counterfactual_cell_us',
    'counterfactual_relative', 'counterfactual', 'counterfactual_curve_cell_us',
    'vocabulary', 'ema', 'onset_supervision', 'request_window', 'halo_us', 'halo_range_us',
)
_STAGE_COUNTERFACTUAL_FIELDS = (
    'format', 'treatment_mix', 'condition_dropout', 'condition_source',
    'curve_cell_us', 'render_cell_us', 'unconditional_native',
)


def normalized_config(config):
    """Full config dict with later-added defaults filled in (old checkpoints lack them)."""
    return asdict(FullEventConfig(**(config or {})))


def config_matches(saved_config, plan_config):
    """Compare normalized configs; an unloadable saved config is simply a mismatch."""
    if not isinstance(saved_config, dict):
        return False
    plan = normalized_config(plan_config)
    try:
        saved = normalized_config(saved_config)
    except (TypeError, ValueError):
        return False
    return saved == plan


def _scientific(plan, field):
    value = plan.get(field)
    if field == 'config':
        return normalized_config(value)
    if field == 'vocabulary':
        from beatfcn.train.exposure_loader import make_vocabulary
        return asdict(make_vocabulary(value or None))
    if field == 'halo_us':
        return _DEFAULT_EQUIVALENT[field] if value is None else int(value)
    if field == 'halo_range_us':
        return None if value is None else [int(x) for x in value]
    if field in _DEFAULT_EQUIVALENT and not value:
        return _DEFAULT_EQUIVALENT[field]
    return value


def _stage_value(plan, field):
    if field == 'config':
        return normalized_config(plan.get('config'))
    if field == 'ema':
        ema = plan.get('ema')
        return None if not ema else float(ema.get('decay', .999))
    if field == 'optimizer':
        options = plan.get('optimizer') or {}
        return dict(
            weight_decay=float(options.get('weight_decay', 0.)),
            betas=[float(value) for value in options.get('betas', (.9, .999))])
    if field == 'loss':
        return plan.get('loss') or {}
    if field == 'counterfactual':
        contract = plan.get('counterfactual') or {}
        return {key: contract.get(key) for key in _STAGE_COUNTERFACTUAL_FIELDS}
    return _scientific(plan, field)


def validate_stage_parent(plan, parent):
    """Check the contracts a dataset-switching continuation cannot change."""
    for field in STAGE_LOCKED_FIELDS:
        if _stage_value(plan, field) != _stage_value(parent, field):
            raise ValueError('Stage changes locked field: '+field)
    dropout = float(normalized_config(plan.get('config')).get('dropout', 0.))
    if dropout > 0:
        physical_microbatch = plan.get('physical_microbatch_requests', DEFAULT_PHYSICAL_MICROBATCH)
        parent_microbatch = parent.get('physical_microbatch_requests', DEFAULT_PHYSICAL_MICROBATCH)
        if physical_microbatch not in SUPPORTED_PHYSICAL_MICROBATCHES:
            raise ValueError('Unsupported physical microbatch')
        if int(physical_microbatch) != int(parent_microbatch):
            raise ValueError(
                'Stage changes physical_microbatch_requests with dropout>0; dropout RNG '
                'consumption depends on the physical microbatch, so exact continuation is only '
                'allowed across 1/2/3/4/8/16 when dropout=0')


_EVOLVE_METADATA_FIELDS = (
    'window_mode', 'halo_us', 'base_plan_sha256', 'halo_range_us', 'song_style',
    'base_plan_halo_us', 'base_plan_halo_range_us', 'base_plan_song_style')
_EVOLVE_NEW_METADATA_FIELDS = (
    'halo_range_us', 'song_style', 'base_plan_halo_us',
    'base_plan_halo_range_us', 'base_plan_song_style')
_EVOLVE_BASE_PLAN_FIELDS = (
    'base_plan_halo_us', 'base_plan_halo_range_us', 'base_plan_song_style')


def evolve_checkpoint_has_metadata(saved):
    """True when an evolve checkpoint records any window/halo/base-plan contract field."""
    return any(field in saved for field in _EVOLVE_METADATA_FIELDS)


def _song_style_value(value):
    """Effective song-style probability of a plan/checkpoint setting (None = off)."""
    if not value:
        return None
    if isinstance(value, dict):
        return float(value.get('p', 0))
    return float(value)


def _halo_us_value(value):
    return 4_000_000 if value is None else int(value)


def validate_evolve_checkpoint_metadata(saved, plan, plan_sha, *, allow_base_override=False):
    """Check an evolve checkpoint's saved window/halo/base-plan against the plan.

    Resume calls this with the effective recipe and ``allow_base_override=False``:
    the saved effective fields must equal the recipe exactly, so removing or
    reverting a spec override is rejected.  Export/benchmark/eval pass
    ``allow_base_override=True``: the saved base_plan_sha256 pins the exact base
    plan file, so saved effective overrides may differ from the base plan's
    values.  Only old-schema checkpoints that lack every later metadata field
    (halo_range_us/song_style/base_plan_*) take the legacy path; they are
    accepted with a warning when base_plan_sha256 pins the plan.  Any checkpoint
    that has any new metadata field but is missing a valid effective field is
    rejected instead of being treated as legacy.
    """
    if saved.get('window_mode') is not None:
        expected = 'request' if bool(plan.get('request_window')) else 'legacy'
        if saved['window_mode'] != expected:
            raise ValueError('Checkpoint window_mode disagrees with the plan')
    if saved.get('base_plan_sha256') is not None:
        if saved['base_plan_sha256'] != plan_sha:
            raise ValueError('Checkpoint base_plan_sha256 disagrees with the --plan file')
    from beatfcn.train.exposure_loader import normalize_halo_range
    base_matches = (saved.get('base_plan_sha256') is not None
                    and saved['base_plan_sha256'] == plan_sha)
    base_fields = [field for field in _EVOLVE_BASE_PLAN_FIELDS if field in saved]
    if base_fields and len(base_fields) != len(_EVOLVE_BASE_PLAN_FIELDS):
        missing = [field for field in _EVOLVE_BASE_PLAN_FIELDS if field not in saved]
        raise ValueError(
            'Evolve checkpoint has incomplete base-plan metadata (missing '
            + '/'.join(missing) + '); refusing to treat it as legacy')
    has_new_metadata = any(field in saved for field in _EVOLVE_NEW_METADATA_FIELDS)
    if saved.get('halo_us') is None:
        raise ValueError(
            'Evolve checkpoint lacks valid halo_us metadata; refusing to skip halo validation')
    if has_new_metadata:
        missing = [field for field in ('halo_range_us', 'song_style') if field not in saved]
        if missing:
            raise ValueError(
                'Evolve checkpoint has incomplete metadata (missing '
                + '/'.join(missing) + '); refusing to treat it as legacy')
    legacy_fields = []
    plan_halo = _halo_us_value(plan.get('halo_us'))
    if _halo_us_value(saved['halo_us']) != plan_halo:
        if allow_base_override and base_matches:
            if 'base_plan_halo_us' in saved:
                if _halo_us_value(saved.get('base_plan_halo_us')) != plan_halo:
                    raise ValueError('Checkpoint halo_us disagrees with the plan')
            else:
                # Legacy checkpoint predating base_plan_halo_us: the plan
                # file is pinned by base_plan_sha256, so the saved effective
                # halo is a spec override of that exact base plan.
                warnings.warn(
                    'Legacy evolve checkpoint lacks base_plan_halo_us metadata; '
                    'adopting its saved effective halo_us because base_plan_sha256 matches',
                    RuntimeWarning, stacklevel=2)
        else:
            raise ValueError('Checkpoint halo_us disagrees with the plan')
    plan_range = normalize_halo_range(plan.get('halo_range_us'))
    saved_range = normalize_halo_range(saved.get('halo_range_us'))
    if 'halo_range_us' not in saved:
        if not base_matches:
            raise ValueError('Checkpoint halo_range_us disagrees with the plan')
        legacy_fields.append('halo_range_us')
    elif saved_range != plan_range:
        if allow_base_override and base_matches:
            if 'base_plan_halo_range_us' in saved:
                base_range = normalize_halo_range(saved.get('base_plan_halo_range_us'))
                if base_range != plan_range:
                    raise ValueError('Checkpoint halo_range_us disagrees with the plan')
            else:
                raise ValueError('Checkpoint halo_range_us disagrees with the plan')
        else:
            raise ValueError('Checkpoint halo_range_us disagrees with the plan')
    plan_style = _song_style_value(plan.get('song_style'))
    saved_style = _song_style_value(saved.get('song_style'))
    if 'song_style' not in saved:
        if not base_matches:
            raise ValueError('Checkpoint song_style disagrees with the plan')
        legacy_fields.append('song_style')
    elif saved_style != plan_style:
        if allow_base_override and base_matches:
            if 'base_plan_song_style' in saved:
                base_style = _song_style_value(saved.get('base_plan_song_style'))
                if base_style != plan_style:
                    raise ValueError('Checkpoint song_style disagrees with the plan')
            else:
                raise ValueError('Checkpoint song_style disagrees with the plan')
        else:
            raise ValueError('Checkpoint song_style disagrees with the plan')
    if legacy_fields:
        warnings.warn(
            'Legacy evolve checkpoint lacks ' + '/'.join(legacy_fields) +
            ' metadata; base_plan_sha256 matches so the effective recipe values are adopted '
            '(cannot verify whether old overrides were removed)',
            RuntimeWarning, stacklevel=2)


def checkpoint_effective_halo(saved, plan):
    """The halo the checkpoint actually trained with (after validating its metadata)."""
    if saved.get('schema') == 'beatfcn.evolve-checkpoint.v1' and saved.get('halo_us') is not None:
        return int(saved['halo_us'])
    return _halo_us_value(plan.get('halo_us'))


def validate_evolve_microbatch(saved, recipe, *, allow_legacy_plan_window=False):
    """Guard exact continuation when an evolve checkpoint resumes with dropout>0.

    New checkpoints record the effective physical_microbatch_requests and
    normalized dropout.  Old checkpoints without the microbatch field are
    never silently accepted when dropout>0: they require
    ``allow_legacy_plan_window=True`` (and still warn); with dropout=0 a
    missing field only warns because physical microbatch sizes are equivalent.
    """
    physical_microbatch = recipe.get('physical_microbatch_requests', 4)
    if physical_microbatch not in SUPPORTED_PHYSICAL_MICROBATCHES:
        raise ValueError('Unsupported physical microbatch')
    physical_microbatch = int(physical_microbatch)
    dropout = float(normalized_config(recipe.get('config')).get('dropout', 0.))
    saved_dropout = saved.get('dropout')
    if saved_dropout is not None and abs(float(saved_dropout) - dropout) > 1e-12:
        raise ValueError('Checkpoint dropout metadata disagrees with the recipe config')
    saved_microbatch = saved.get('physical_microbatch_requests')
    if saved_microbatch is None:
        if dropout > 0:
            if not allow_legacy_plan_window:
                raise ValueError(
                    'Legacy evolve checkpoint lacks physical_microbatch_requests metadata; '
                    'with dropout>0 exact continuation cannot be verified. Re-save with the '
                    'current schema or pass --allow-legacy-plan-window to explicitly adopt the '
                    'spec physical_microbatch_requests')
            warnings.warn(
                'Legacy evolve checkpoint lacks physical_microbatch_requests metadata; '
                'dropout>0 continuation may differ; adopting the spec '
                'physical_microbatch_requests because --allow-legacy-plan-window was passed',
                RuntimeWarning, stacklevel=2)
        else:
            warnings.warn(
                'Legacy evolve checkpoint lacks physical_microbatch_requests metadata; '
                'dropout=0 so physical microbatch changes are equivalent',
                RuntimeWarning, stacklevel=2)
        return physical_microbatch
    saved_microbatch = int(saved_microbatch)
    if saved_microbatch not in SUPPORTED_PHYSICAL_MICROBATCHES:
        raise ValueError('Unsupported physical microbatch')
    if dropout > 0 and saved_microbatch != physical_microbatch:
        raise ValueError(
            'Resume changes physical_microbatch_requests with dropout>0; dropout RNG '
            'consumption depends on the physical microbatch, so exact continuation is only '
            'allowed across 1/2/3/4/8/16 when dropout=0')
    return physical_microbatch


def validate_checkpoint_plan(saved, plan, plan_sha, *, allow_legacy_plan_window=False):
    """Reject evaluating a checkpoint with a plan that did not produce it.

    Standard training checkpoints bind the exact plan SHA, model config, token
    vocabulary and evaluated halo. Evolve checkpoints have no plan SHA/progress
    and surgery may change the model config, so their vocabulary layout is
    checked, and when they carry window_mode/halo_us/base_plan_sha256 metadata
    those must agree with the plan (and the plan SHA for base_plan_sha256).
    Legacy evolve files with no metadata require an explicit opt-in
    (``allow_legacy_plan_window=True``), which warns that --plan window/halo
    values are adopted.
    """
    from dataclasses import asdict
    from beatfcn.model.full_event_model import FullEventConfig
    from beatfcn.train.exposure_loader import checkpoint_vocabulary_matches

    evolved = saved.get('schema') == 'beatfcn.evolve-checkpoint.v1'
    if not evolved:
        if saved.get('plan_sha256') != plan_sha:
            raise ValueError('Checkpoint was not produced by the exact --plan file')
        if not config_matches(saved.get('config'), plan.get('config')):
            raise ValueError('Checkpoint model config disagrees with the plan')
    if not checkpoint_vocabulary_matches(saved, plan.get('vocabulary')):
        raise ValueError('Checkpoint vocabulary disagrees with the plan')
    if not evolved:
        halo_us = 4_000_000 if plan.get('halo_us') is None else int(plan['halo_us'])
        saved_halo = (saved.get('progress') or {}).get('halo_us')
        saved_halo = 4_000_000 if saved_halo is None else int(saved_halo)
        if saved_halo != halo_us:
            raise ValueError('Checkpoint halo_us disagrees with the plan')
    elif evolve_checkpoint_has_metadata(saved):
        validate_evolve_checkpoint_metadata(saved, plan, plan_sha, allow_base_override=True)
    else:
        if not allow_legacy_plan_window:
            raise ValueError(
                'Legacy evolve checkpoint has no window_mode/halo_us/base_plan_sha256 '
                'metadata; cannot verify --plan against it. Use a checkpoint with metadata '
                'or pass --allow-legacy-plan-window to explicitly adopt --plan window/halo values')
        warnings.warn('Legacy evolve checkpoint has no window_mode/halo_us/'
                      'base_plan_sha256 metadata; adopting --plan window/halo values '
                      'because --allow-legacy-plan-window was passed',
                      RuntimeWarning, stacklevel=2)


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def plan_tape_path(root, plan):
    tape = plan.get('tape')
    if not tape:
        raise ValueError('Plan has no tape')
    path = Path(tape)
    return path if path.is_absolute() else Path(root)/path


def _plan_input_keys(root, path, original):
    """All plausible inputs_sha256 key spellings for one plan input path."""
    keys = []

    def add(value):
        if value and value not in keys:
            keys.append(value)

    candidates = [Path(path)]
    if not Path(original).is_absolute():
        candidates += [Path(root)/original, ROOT/original]
    for candidate in candidates:
        add(str(candidate))
        resolved = candidate.resolve()
        add(str(resolved))
        for base in (Path(root), ROOT):
            try:
                add(str(resolved.relative_to(Path(base).resolve())))
            except (ValueError, OSError):
                pass
    return keys


def plan_tape_expected_sha(root, plan):
    """Recorded digest for plan['tape'], accepting relative/absolute key spellings."""
    tape = plan.get('tape')
    if not tape:
        return None
    path = plan_tape_path(root, plan)
    inputs = plan.get('inputs_sha256') or {}
    for key in _plan_input_keys(root, path, tape):
        if key in inputs and inputs[key]:
            return inputs[key]
    return None


def plan_tape_digest(root, plan):
    """Verify plan['tape'] on disk against its recorded inputs_sha256 digest.

    Legacy plans written before inputs_sha256 was recorded are still bound to
    the actual tape file on disk: when the digest is absent the file must exist
    and its actual SHA-256 is returned so protocols can be checked against it.
    """
    tape = plan.get('tape')
    if not tape:
        raise ValueError('Plan has no tape')
    expected = plan_tape_expected_sha(root, plan)
    path = plan_tape_path(root, plan)
    if not path.is_file():
        if not expected:
            raise ValueError('Plan has no inputs_sha256 digest for its tape and '
                             'the tape file is missing')
        raise ValueError('Plan tape file is missing')
    actual = file_sha(path)
    if expected and actual != expected:
        raise ValueError('Plan tape digest disagrees with inputs_sha256')
    return actual


def validate_resume(plan, parent, saved, *, parent_sha, checkpoint_sha):
    source = plan['resume_checkpoint']
    if source['sha256'] != checkpoint_sha or source['parent_plan_sha256'] != parent_sha:
        raise ValueError('Resume checkpoint or parent plan identity mismatch')
    if saved['plan_sha256'] != parent_sha:
        raise ValueError('Checkpoint does not belong to the parent plan')
    for field in SCIENTIFIC_FIELDS:
        if _scientific(plan, field) != _scientific(parent, field):
            raise ValueError('Resume changes scientific field: '+field)
    if not config_matches(saved.get('config'), plan.get('config')):
        raise ValueError('Checkpoint model configuration mismatch')
    from beatfcn.train.exposure_loader import checkpoint_vocabulary_matches
    if not checkpoint_vocabulary_matches(saved, plan.get('vocabulary')):
        raise ValueError('Checkpoint vocabulary mismatch')
    if plan.get('ema') and not saved.get('ema'):
        raise ValueError('Plan enables EMA but the checkpoint has no EMA state')
    physical_microbatch = plan.get('physical_microbatch_requests', DEFAULT_PHYSICAL_MICROBATCH)
    if physical_microbatch not in SUPPORTED_PHYSICAL_MICROBATCHES:
        raise ValueError('Unsupported physical microbatch')
    parent_microbatch = parent.get('physical_microbatch_requests', DEFAULT_PHYSICAL_MICROBATCH)
    dropout = float(normalized_config(plan.get('config')).get('dropout', 0.))
    if dropout > 0 and int(physical_microbatch) != int(parent_microbatch):
        raise ValueError(
            'Resume changes physical_microbatch_requests with dropout>0; dropout RNG '
            'consumption depends on the physical microbatch, so exact continuation is only '
            'allowed across 1/2/3/4/8/16 when dropout=0')
    progress = saved.get('progress')
    if not isinstance(progress, dict):
        raise ValueError('Resume checkpoint lacks progress state')
    step = saved['updates']
    accum = int(plan.get('accum_steps', 1))
    if (not isinstance(step, int) or step < 0 or step % accum
            or step >= plan['steps'] or source.get('updates', step) != step
            or progress.get('updates') != step
            or progress.get('optimizer_updates') != step//accum):
        raise ValueError('Resume requires an exact complete optimizer boundary')
    if int(progress.get('halo_us', 4_000_000)) != int(_scientific(plan, 'halo_us')):
        raise ValueError('Resume checkpoint halo_us disagrees with the plan')
    if not saved.get('optimizer') or 'cpu_rng' not in saved:
        raise ValueError('Resume requires optimizer and RNG state, not weights only')
    if isinstance(plan.get('device'), str) and plan['device'].split(':')[0] == 'cuda' and saved.get('cuda_rng') is None:
        raise ValueError('Resume checkpoint lacks CUDA RNG state')
    return step


def load_resume(root, plan):
    source = plan['resume_checkpoint']
    parent_path = root/source['parent_plan']
    checkpoint_path = root/source['path']
    parent_sha = file_sha(parent_path)
    checkpoint_sha = file_sha(checkpoint_path)
    # Identity first: never unpickle a path before its sha256 matches the plan. weights_only=False
    # is required for the optimizer/RNG payload, so an unchecked load would execute arbitrary
    # pickle content exactly in the case this validation exists to catch.
    if source['sha256'] != checkpoint_sha:
        raise ValueError('Resume checkpoint identity mismatch')
    parent = json.loads(parent_path.read_text())
    saved = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    validate_resume(plan, parent, saved, parent_sha=parent_sha, checkpoint_sha=checkpoint_sha)
    return saved


def validate_stage(plan, parent, saved, *, parent_sha, checkpoint_sha):
    """Validate a full checkpoint carried into a new-data stage.

    Returns the parent's final exposure step. Step counters, LR schedule and
    validation/exposure panel belong to the new stage; model, optimizer, EMA,
    GradScaler and RNG states are carried forward.
    """
    source = plan.get('stage_from')
    if not isinstance(source, dict):
        raise ValueError('Plan lacks a stage_from source')
    for key in ('checkpoint', 'parent_plan', 'sha256', 'parent_plan_sha256'):
        if not source.get(key):
            raise ValueError('stage_from lacks '+key)
    if source['sha256'] != checkpoint_sha or source['parent_plan_sha256'] != parent_sha:
        raise ValueError('Stage checkpoint or parent plan identity mismatch')
    validate_stage_parent(plan, parent)
    if not isinstance(saved, dict) or not saved.get('model'):
        raise ValueError('Stage source must be a full checkpoint with model weights')
    if saved.get('plan_sha256') != parent_sha:
        raise ValueError('Stage checkpoint does not belong to the parent plan')
    if not config_matches(saved.get('config'), plan.get('config')):
        raise ValueError('Stage checkpoint model configuration mismatch')
    from beatfcn.train.exposure_loader import checkpoint_vocabulary_matches
    if not checkpoint_vocabulary_matches(saved, plan.get('vocabulary')):
        raise ValueError('Stage checkpoint vocabulary mismatch')
    if plan.get('ema') and not saved.get('ema'):
        raise ValueError('Stage plan enables EMA but checkpoint has no EMA state')
    step = saved.get('updates')
    accum = int(parent.get('accum_steps', 1))
    progress = saved.get('progress')
    if (not isinstance(step, int) or step <= 0 or step % accum
            or not isinstance(progress, dict)
            or progress.get('updates') != step
            or progress.get('optimizer_updates') != step//accum
            or (source.get('updates') is not None and source.get('updates') != step)):
        raise ValueError('Stage source requires a positive complete optimizer boundary')
    if int(progress.get('halo_us', 4_000_000)) != int(_scientific(plan, 'halo_us')):
        raise ValueError('Stage checkpoint halo_us disagrees with the plan')
    if not saved.get('optimizer') or 'cpu_rng' not in saved:
        raise ValueError('Stage source requires optimizer and RNG state, not weights only')
    device = plan.get('device')
    is_cuda = isinstance(device, str) and device.split(':')[0] == 'cuda'
    if is_cuda and saved.get('cuda_rng') is None:
        raise ValueError('Stage checkpoint lacks CUDA RNG state')
    if is_cuda and plan.get('autocast') == 'fp16' and saved.get('scaler') is None:
        raise ValueError('Stage checkpoint lacks GradScaler state')
    return step


def load_stage(root, plan):
    """Load and validate the full checkpoint named by ``plan['stage_from']``."""
    source = plan['stage_from']
    parent_path = root/source['parent_plan']
    checkpoint_path = root/source['checkpoint']
    parent_sha = file_sha(parent_path)
    checkpoint_sha = file_sha(checkpoint_path)
    # Verify identity before unpickling, same rule as load_resume.
    if source['sha256'] != checkpoint_sha:
        raise ValueError('Stage checkpoint identity mismatch')
    if source['parent_plan_sha256'] != parent_sha:
        raise ValueError('Stage parent plan identity mismatch; pass the exact plan file '
                         'that produced the checkpoint (with --data-root, the executed '
                         '.data-root.json)')
    parent = json.loads(parent_path.read_text())
    saved = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    validate_stage(plan, parent, saved, parent_sha=parent_sha, checkpoint_sha=checkpoint_sha)
    return saved
