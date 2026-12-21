"""生成“322M 从0 + 生产配方”的冻结 plan/exposure，再交给 run_local_song_baseline。

这里不自己改 loss/EMA/数据契约：直接复用生产入口
`prepare_native_counterfactual_training`（counterfactual exposure、own-target 条件、
teacher-forced/EMA/checkpoint、validation panel），只在外面套一层 recipe，方便网页
把学习率、warmup、accum、microbatch、EMA、验证集和 checkpoint 间隔传进来。

  python -m scripts.build_l322m_production --recipe plans/evolve/l322m-production.json

recipe 里必须给 base_plan（通常是 /data/round5-level/plan.json）和 tape/mert_features。
base_plan 只当结构模板；生成时会删掉 initialize_from / resume_checkpoint / init_weights，
保证真的从0初始化。
"""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from beatfcn.data_prep.tape import resolve_features_dir, resolve_tape, validate_tape_manifest
from scripts import prepare_native_counterfactual_training as prep


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def is_notalix_vocabulary(value):
    return (isinstance(value, dict) and value.get('relative_blocks') is True
            and value.get('tail_query') is True)


def validate_base_contract(base):
    if base.get('data_contract_version') != 2:
        raise SystemExit('生产 base_plan 必须是 data_contract_version=2，当前是 %r；'
                         '旧模板不能拿来跑生产' % (base.get('data_contract_version'),))


def validate_production_invariants(plan, *, autocast, uses_mel):
    """Production plan must never silently inherit a non-notalix / bf16 / mel layout."""
    if plan.get('data_contract_version') != 2:
        raise SystemExit('生产 plan 的 data_contract_version 必须是 2')
    if not is_notalix_vocabulary(plan.get('vocabulary')):
        raise SystemExit('生产 plan 的 vocabulary 必须是 notalix 布局 '
                         '{"relative_blocks": true, "tail_query": true}，'
                         '当前是 %r' % (plan.get('vocabulary'),))
    if uses_mel:
        norm = plan.get('mel_normalization')
        if not isinstance(norm, dict) or not norm.get('path'):
            raise SystemExit('配方给了 mel_stats，但 plan 里没有 mel_normalization 字典')
    elif plan.get('mel_normalization') != 'none':
        raise SystemExit('生产配方 mel_stats 为空时必须 mel_normalization=none，当前是 %r'
                         % (plan.get('mel_normalization'),))
    if plan.get('autocast') != autocast:
        raise SystemExit('plan.autocast=%r 与配方请求 %r 不一致' % (plan.get('autocast'), autocast))
    for forbidden in ('reference_intensity', 'learning_eval', 'requirement_eval'):
        if plan.get(forbidden):
            raise SystemExit('生产 plan 不应继承旧 %s 字段；请在清理后再生成' % forbidden)


def select_mel_stats(recipe, base):
    """An explicit empty recipe mel_stats means none; only inherit when the key is absent."""
    if 'mel_stats' in recipe:
        return recipe['mel_stats'] or None
    norm = base.get('mel_normalization')
    return norm.get('path') if isinstance(norm, dict) else None





def _abs_path(value):
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def validate_checkpoint_cadence(optimizer_updates, checkpoint_every_updates):
    """阶段内必须能落至少一份中途完整 checkpoint，否则抢占/崩溃只能整段重来。"""
    updates = int(optimizer_updates)
    cadence = int(checkpoint_every_updates)
    if updates < 2:
        raise SystemExit('optimizer_updates 至少为 2')
    if cadence <= 0:
        raise SystemExit('checkpoint_every_updates 必须为正数，否则没有中途完整 checkpoint')
    if cadence >= updates:
        raise SystemExit('checkpoint_every_updates=%s 不小于本阶段 optimizer_updates=%s，'
                         '阶段内不会写出中途完整 checkpoint；请把它调到小于 %s（建议约 %s）'
                         % (cadence, updates, updates, max(1, updates // 2)))


def validate_mode_ratio(value):
    parts = str(value).replace(' ', '').split(':')
    if len(parts) != 2:
        raise SystemExit('mode_ratio 必须写成 "3:1" 或 "1:0"（phira:mania_4k），当前是 %r' % (value,))
    try:
        left, right = (int(part) for part in parts)
    except ValueError:
        raise SystemExit('mode_ratio 两边必须是非负整数，当前是 %r' % (value,))
    if left < 0 or right < 0 or left + right <= 0:
        raise SystemExit('mode_ratio 不能为负且不能两边都是 0，当前是 %r' % (value,))


def production_scale_config(recipe):
    """模型配置：生产固定开 grad_checkpointing，而且必须在 prep 的阶段校验之前就写好。"""
    config = dict(recipe['config'])
    config['grad_checkpointing'] = True
    return config


def preflight_stage_paths(recipe, stage_parent, stage_plan_path, plan_output, exposure):
    """在写任何 plan/exposure 前先查路径冲突，避免把上一阶段的 plan 或训练产物覆盖掉。"""
    name = str(recipe.get('name') or 'l322m-production')
    paths = dict(
        plan_output=_abs_path(plan_output),
        exposure=_abs_path(exposure),
        output=_abs_path(recipe.get('output') or f'/data/evolve/{name}-training.json'),
        checkpoint_dir=_abs_path(recipe.get('checkpoint_dir') or f'/data/evolve/{name}-checkpoints'),
        generation_output=_abs_path(recipe.get('generation_output') or f'/data/evolve/{name}-generation.json'),
        generation_dir=_abs_path(recipe.get('generation_dir') or f'/data/evolve/{name}-generation'))
    if paths['plan_output'] == paths['exposure']:
        raise SystemExit('plan_output 和 exposure 不能是同一个文件：%s' % paths['plan_output'])
    if stage_parent is not None:
        if name == stage_parent.get('id'):
            raise SystemExit('第二阶段必须换新的 name，不能用上一阶段的 %r' % (name,))
        parent_paths = dict(stage_plan=_abs_path(stage_plan_path))
        for field in ('output', 'checkpoint_dir', 'generation_output', 'generation_dir'):
            if stage_parent.get(field):
                parent_paths[field] = _abs_path(stage_parent[field])
        for label, path in paths.items():
            for parent_label, parent_path in parent_paths.items():
                if path == parent_path:
                    raise SystemExit('第二阶段路径与第一阶段冲突：%s=%s 撞上第一阶段 %s=%s；'
                                     '换新的 plan_output/exposure/output/checkpoint_dir 后再生成'
                                     % (label, path, parent_label, parent_path))
    return name, paths


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--recipe', required=True)
    ap.add_argument('--plan-output', default=None)
    ap.add_argument('--exposure', default=None)
    ap.add_argument('--stage-from-plan', default=None,
                    help='parent stage plan JSON (overrides recipe stage_from_plan)')
    ap.add_argument('--stage-from-checkpoint', default=None,
                    help='full checkpoint from the parent stage (overrides recipe stage_from_checkpoint)')
    ap.add_argument('--validation-from-plan', default=None,
                    help='reuse validation_indices from this plan on the same tape '
                         '(overrides recipe validation_from_plan)')
    ap.add_argument('--mode-ratio', default=None,
                    help='phira:mania_4k slot ratio (overrides recipe mode_ratio; pure Phira use 1:0)')
    args = ap.parse_args()
    recipe_path = Path(args.recipe).expanduser()
    if not recipe_path.is_absolute():
        recipe_path = ROOT / recipe_path
    if not recipe_path.is_file():
        raise SystemExit('生产配方不存在：%s' % recipe_path)
    recipe = json.loads(recipe_path.read_text(encoding='utf-8'))
    stage_plan_value = args.stage_from_plan if args.stage_from_plan is not None else recipe.get('stage_from_plan')
    stage_ckpt_value = args.stage_from_checkpoint if args.stage_from_checkpoint is not None else recipe.get('stage_from_checkpoint')
    stage_plan_value, stage_ckpt_value = stage_plan_value or None, stage_ckpt_value or None
    if (stage_plan_value is None) != (stage_ckpt_value is None):
        raise SystemExit('stage_from_plan 和 stage_from_checkpoint 必须同时提供')
    stage_plan_path = stage_checkpoint_path = stage_parent = None
    if stage_plan_value is not None:
        stage_plan_path = Path(stage_plan_value).expanduser()
        if not stage_plan_path.is_absolute():
            stage_plan_path = ROOT / stage_plan_path
        stage_checkpoint_path = Path(stage_ckpt_value).expanduser()
        if not stage_checkpoint_path.is_absolute():
            stage_checkpoint_path = ROOT / stage_checkpoint_path
        stage_plan_path, stage_checkpoint_path = stage_plan_path.resolve(), stage_checkpoint_path.resolve()
        if not stage_plan_path.is_file():
            raise SystemExit('第一阶段 plan 不存在：%s' % stage_plan_path)
        if not stage_checkpoint_path.is_file():
            raise SystemExit('第一阶段 checkpoint 不存在：%s' % stage_checkpoint_path)
        if stage_checkpoint_path.name.startswith('light-'):
            raise SystemExit('第二阶段必须用完整 checkpoint（step-XXXX.pt），不能用 light checkpoint')
        stage_parent = json.loads(stage_plan_path.read_text(encoding='utf-8'))
    validation_plan_value = (args.validation_from_plan if args.validation_from_plan is not None
                             else recipe.get('validation_from_plan'))
    validation_plan_path = None
    if validation_plan_value:
        validation_plan_path = _abs_path(validation_plan_value)
        if not validation_plan_path.is_file():
            raise SystemExit('共享验证集参考 plan 不存在：%s' % validation_plan_path)
    plan_output = Path(args.plan_output or recipe['plan_output']).expanduser()
    if not plan_output.is_absolute():
        plan_output = ROOT / plan_output
    exposure = Path(args.exposure or recipe['exposure']).expanduser()
    if not exposure.is_absolute():
        exposure = ROOT / exposure
    name, generated_paths = preflight_stage_paths(
        recipe, stage_parent, stage_plan_path if stage_parent is not None else None,
        plan_output, exposure)
    optimizer_updates = int(recipe.get('optimizer_updates', 2400))
    checkpoint_every_updates = int(recipe.get('checkpoint_every_updates', 500))
    validate_checkpoint_cadence(optimizer_updates, checkpoint_every_updates)
    base_path = Path(recipe['base_plan'])
    if not base_path.is_absolute():
        base_path = ROOT / base_path
    if not base_path.is_file():
        template = ROOT / 'plans' / 'base-plan-round5.json'
        if not template.is_file():
            raise SystemExit('生产配方需要 base_plan（结构模板）：%s' % base_path)
        print('base_plan %s 不存在，改用仓库里的结构模板 %s' % (base_path, template), flush=True)
        base_path = template
    base = json.loads(base_path.read_text(encoding='utf-8'))
    validate_base_contract(base)
    tape = recipe.get('tape') or base.get('tape')
    mert = recipe.get('mert_features') or base.get('mert_features')
    mel = select_mel_stats(recipe, base)
    if not tape or not mert:
        raise SystemExit('recipe/base_plan 缺少 tape / mert_features')
    vocab = recipe['vocabulary'] if 'vocabulary' in recipe else base.get('vocabulary')
    if not is_notalix_vocabulary(vocab):
        raise SystemExit('生产配方要求 notalix 词表 '
                         '{"relative_blocks": true, "tail_query": true}，当前是 %r' % (vocab,))
    mode_ratio_value = args.mode_ratio if args.mode_ratio is not None else recipe.get('mode_ratio')
    mode_ratio = str(mode_ratio_value) if mode_ratio_value is not None else '3:1'
    validate_mode_ratio(mode_ratio)
    autocast = str(recipe.get('autocast') or 'fp16')
    if autocast not in ('fp16', 'bf16'):
        raise SystemExit('不支持的 autocast：%r' % (autocast,))
    if not Path(tape).is_absolute():
        tape = str(ROOT / tape)
    tape = resolve_tape(tape)
    print('使用 tape：%s' % tape, flush=True)
    if not Path(mert).is_absolute():
        mert = str(ROOT / mert)
    mert = str(resolve_features_dir(mert))
    if not Path(mert).is_dir():
        raise SystemExit('MERT 特征目录不存在：%s' % mert)
    if mel and not Path(mel).is_absolute():
        mel = str(ROOT / mel)
    if mel and not Path(mel).is_file():
        raise SystemExit('mel statistics 不存在：%s（想不做 mel 归一化就把 recipe/base_plan 里的 mel 统计留空）' % mel)

    plan_output.parent.mkdir(parents=True, exist_ok=True)
    exposure.parent.mkdir(parents=True, exist_ok=True)
    # Must be in the config BEFORE prep.validate_stage_parent compares locked
    # configs; forcing it only after prep made stage 2 fail when the recipe's
    # config omitted the flag even though the final plan always enables it.
    scale_config = production_scale_config(recipe)
    scale = Path(tempfile.mkdtemp(prefix='l322m-scale-')) / 'scale.json'
    scale.write_text(json.dumps({'config': scale_config}, ensure_ascii=False), encoding='utf-8')

    argv = [
        '--tape', str(tape),
        '--mert-features', str(mert),
        '--scale-config', str(scale),
        '--name', name,
        '--optimizer-updates', str(optimizer_updates),
        '--accum-steps', str(int(recipe.get('accum_steps', 4))),
        '--physical-microbatch', str(int(recipe.get('physical_microbatch', 1))),
        '--learning-rate', str(float(recipe.get('learning_rate', 1e-4))),
        '--warmup-updates', str(int(recipe.get('warmup_updates', 100))),
        '--minimum-lr', str(float(recipe.get('minimum_lr', 1e-5))),
        '--ema-decay', str(float(recipe.get('ema_decay', .999))),
        '--validation-count', str(int(recipe.get('validation_count', 200))),
        '--checkpoint-every-updates', str(checkpoint_every_updates),
        '--light-checkpoint-every-updates', str(int(recipe.get('light_checkpoint_every_updates', 250))),
        '--max-train-wall-s', str(int(recipe.get('max_train_wall_s', 43200))),
        '--seed', str(int(recipe.get('seed', 20261115))),
        '--benchmark-every-updates', str(int(recipe.get('benchmark_every_updates', 250))),
        '--benchmark-max-wall-s', str(float(recipe.get('benchmark_max_wall_s', 600))),
        '--efficiency-profile', 'none',
        '--base-plan', str(base_path),
        '--exposure', str(exposure),
        '--plan-output', str(plan_output),
    ]
    if validation_plan_path is not None:
        argv += ['--validation-from-plan', str(validation_plan_path)]
    if stage_parent is not None:
        argv += ['--stage-from-plan', str(stage_plan_path),
                 '--stage-from-checkpoint', str(stage_checkpoint_path)]
    if recipe.get('treatment_mix') is not None:
        argv += ['--treatment-mix', json.dumps(recipe['treatment_mix'], ensure_ascii=False)]
    if recipe.get('condition_dropout') is not None:
        argv += ['--condition-dropout', json.dumps(recipe['condition_dropout'], ensure_ascii=False)]
    argv += ['--mode-ratio', mode_ratio]
    if mel:
        argv += ['--mel-stats', str(mel)]
    # Vocabulary layout lives in base_plan unless the recipe overrides it; prepare's
    # own --vocabulary default ({}) would otherwise silently downgrade the template's
    # notalix layout (relative_blocks/tail_query) to the legacy defaults.
    argv += ['--vocabulary', json.dumps(vocab, ensure_ascii=False)]
    # bf16 (Ampere+) or fp16 (V100/T4: no bf16 hardware; GradScaler is automatic).
    argv += ['--autocast', autocast]
    if recipe.get('health'):
        argv += ['--health', str(recipe['health'])]
    if recipe.get('features'):
        argv += ['--features', str(recipe['features'])]
    prep.main(argv)

    plan = json.loads(plan_output.read_text(encoding='utf-8'))
    # 从0：base_plan 只贡献结构/字段，不允许继承任何旧权重或续跑状态。
    cleanup = ['initialize_from', 'resume_checkpoint', 'init_weights', 'round4', 'relaunch',
                'context_training_source_plan', 'memory_probe', 'cuda_graph', 'compile_loss',
                'grouped_max_tokens', 'efficiency_profile', 'yield_control_file',
                'learning_eval', 'requirement_eval', 'reference_intensity']
    if stage_parent is None:
        cleanup.append('stage_from')
    for key in cleanup:
        plan.pop(key, None)
    plan['config']['grad_checkpointing'] = True
    plan['device'] = 'cuda'
    plan['compile'] = bool(recipe.get('compile', False))
    plan['loader_workers'] = int(recipe.get('loader_workers', 4))
    plan['loader_prefetch'] = int(recipe.get('loader_prefetch', 2))
    plan['multiprocess_loader'] = True
    plan['checkpoint_keep'] = int(recipe.get('checkpoint_keep', 1))
    plan['output'] = str(recipe.get('output') or f'/data/evolve/{plan["id"]}-training.json')
    plan['checkpoint_dir'] = str(recipe.get('checkpoint_dir') or f'/data/evolve/{plan["id"]}-checkpoints')
    plan['generation_output'] = str(recipe.get('generation_output') or f'/data/evolve/{plan["id"]}-generation.json')
    plan['generation_dir'] = str(recipe.get('generation_dir') or f'/data/evolve/{plan["id"]}-generation')
    if stage_parent is not None:
        if (plan['id'] == stage_parent.get('id')
                or plan['output'] == stage_parent.get('output')
                or plan['checkpoint_dir'] == stage_parent.get('checkpoint_dir')):
            raise SystemExit('第二阶段必须用新的 name / output / checkpoint_dir，不能覆盖第一阶段产物')
    plan['note'] = ('322M staged production recipe: switch dataset while carrying model/optimizer/EMA state.'
                    if stage_parent is not None else
                    '322M from-scratch production recipe: native counterfactual exposure, own-target conditions, EMA, teacher validation, production runner.')
    try:
        plan['production_recipe'] = str(recipe_path.resolve().relative_to(ROOT))
    except ValueError:
        plan['production_recipe'] = str(recipe_path.resolve())
    plan['recipe_sha256'] = digest(recipe_path)
    plan.setdefault('code_sha256', {})[str(Path(__file__).relative_to(ROOT))] = digest(__file__)
    validate_production_invariants(plan, autocast=autocast, uses_mel=bool(mel))
    temporary_plan = plan_output.with_name(plan_output.name + '.tmp')
    temporary_plan.write_text(json.dumps(plan, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    temporary_plan.replace(plan_output)
    print(json.dumps(dict(plan=str(plan_output), exposure=str(exposure),
                          optimizer_updates=plan['optimizer_updates'], steps=plan['steps'],
                          records=plan.get('validation_selection'),
                          config=plan['config']), ensure_ascii=False, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
