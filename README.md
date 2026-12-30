# Notalix

给一首歌，自动生成各大音游制谱用的采音与排键（Phigros / Phira / osu!mania）。

## 仓库结构
| 路径 | 作用 |
|---|---|
| `beatfcn/events/` | 数据契约层：规范事件表示（整数微秒 + 精确分数拍）、osu!mania 4K / Phira RPE 解析与导出、规则式双手布局 |
| `beatfcn/model/` | 事件模型（P1 / HN2 原生元组状态 / 事件画布等）与编解码、评测 |
| `beatfcn/train/` | 训练环：暴露装载、EMA、LR 曲线、KD、LayerDrop、损失面板、实验战役 |
| `beatfcn/train/peer_rl.py` | peer RL：自采样 REINFORCE，奖励只看可玩性规则（违反记 -1），不用人类谱 |
| `beatfcn/audio/` | 音频特征：本地 / CUDA mel、MERT2 批量编码、PupuM2D、缓存 |
| `beatfcn/ingest/` | 摄取：谱面下载解析、offset、timing、覆盖统计 |
| `beatfcn/spatial/` | 空间侧：RPE 坐标、上下文 |
| `beatfcn/data_prep/` | 本地数据准备：摄取 / MERT 特征 / tape / 单曲提取，普通 GPU 机器直跑（2026-12 起取代 Modal 云作业） |
| `scripts/` | 运行入口与运维：`evolve_finetune.py`（有界微调）、`evolve_surgery.py`（改深/改 FFN 的外科手术）、`draft_song.py`（出谱）、`benchmark_v3.py`（W/H/M 评分）、`ops_autodl/`（租卡无人值守，到点自动关机） |
| `tests/` | 270 个测试文件、1521 个测试函数（219 个文件直接 import `beatfcn`），与 scripts 一一对应 |
| `editor/` | 编辑器推理入口：`infer.py`（出谱 + 出口二选一）、`ms_to_beats.py`（毫秒 → 拍分数精确换算，纯标准库自测） |
| `plans/evolve/` | 16 个预注册实验计划（C1–C11、C6j、peer RL R1，以及 322M 的 mainline / production / scratch） |
| `bench/` | 评测口径与历史指标数据；`scripts/analyze_*.py` 等有引用 |
| `docs/` | `cloud-training.md`（不用 Modal 的本地 / 云 GPU 开训步骤）、`porting-checklist.md`（Modal 移植到本地的坑位清单） |
| `SETUP.md` | 从零到出谱面的环境与全流程 |
| `phira_analysis/` | Phira 全量数据集（9760 个 zip）的抓取、去重与统计留档 |
| `phira_all_charts.jsonl` | Phira 谱面目录，`beatfcn/data_prep/ingest.py` 使用 |
| `train_server.html` + `console_server.py` | 给同学用的一键操作台：网页看机器/环境/数据/开跑状态，后端只读探活、不 import torch |
| `双击安装训练系统.bat` / `启动控制台.sh` | Windows 双击装 WSL 系统并起后端；Linux 侧起后端（tmux 会话 `console`） |

## r5 现状

r5 起模型只做**采音**：位置交给下游规则/编辑器。
同代清理也移除了云端旧模块与一批 probe 脚本，只保留 `beatfcn/train/cohorts.py`（队列/cohort 工具）与
`beatfcn/train/deadlines.py`（截止时间工具）这两个独立工具。
2026-12 起 Modal 云依赖已全部删除，数据准备改走 `beatfcn/data_prep/` 本地流水线（步骤见 `docs/cloud-training.md`）。

```bash
# 有界微调（累积 --updates，每段都是同一轨迹的前缀，可 --resume）
BEATFCN_ALLOW_MISSING_MERT=1 python -m scripts.evolve_finetune --plan PLAN.json --updates 300 --deadline-unix T

# 候选外科手术：少几层 decoder / 窄 FFN
python -m scripts.evolve_surgery --in ckpt.pt --out CAND.pt --depth 8 --ffn 1792

# 出谱（编辑器集成默认：unconditioned 自然采音 + 不做可玩性清理 + 单采样）
python -m scripts.draft_song --audio S --out-dir D --mode phira --profile none --consensus 1

# 编辑器推理：换算版 / 纯毫秒版（无 torch 时可用 --from-draft 只测第二级）
python editor/infer.py --audio song.mp3 --bpm-map bpm.json --model ckpt.pt --out-dir out/
python editor/infer.py --audio song.mp3 --raw --model ckpt.pt --out-dir out/
```

## 322M 生产配方（从0）

训练页默认是 `plans/evolve/l322m-production.json`，不是简化脚本。它会在开跑前用生产入口
`scripts/build_l322m_production.py` 生成冻结 exposure/plan，再交给
`scripts/run_local_song_baseline.py` 跑 native counterfactual、own-target 条件、EMA、
held-out teacher 诊断和 checkpoint/light checkpoint。

```bash
python -m scripts.build_l322m_production --recipe plans/evolve/l322m-production.json
python -m scripts.run_local_song_baseline --plan /data/evolve/l322m-production-plan.json
```


仓库**不含**音频、特征 npz（约 95GB）和大部分权重；按产出线重新生成。
