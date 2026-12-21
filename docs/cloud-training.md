# 不用 Modal 跑训练

目标：任何一台带 NVIDIA 显卡的 Linux 机器，把仓库和数据放上去，一条命令开训。
以前 Modal 只干三件事：打镜像、挂磁盘、后台起进程。这三件在新机器上都不需要，
训练脚本 `scripts/run_local_song_baseline.py` 本身就是普通 Python。

## 机器要求

- 一张 24G 显存以上的 N 卡（3090 / 4090 / A5000 / A100 都行），`nvidia-smi` 能看见卡
- 64G 内存（面板数据要全量驻留）
- Linux，Python 3.11
- 磁盘：仓库几 GB，数据按 `/data` 实际大小算，训练输出再留一倍

## 1. 放代码

```bash
git clone https://github.com/Designant119/beatfcn-dev.git
cd beatfcn-dev
git checkout notalix
```

不想用 git 就把整个目录 `rsync` 上去，效果一样。

## 2. 装依赖

按机器实际的 CUDA 版本装 torch，训练和数据准备共用的硬依赖：

```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install numpy==2.2.6 pyyaml==6.0.2 requests huggingface_hub transformers==4.53.2 safetensors==0.5.3
sudo apt install ffmpeg
```

- `ffmpeg`：`ingest` 解码音频、`draft` 提特征都要用
- `requests`：`ingest` 下载语料
- `huggingface_hub`：`prepare --stage checkpoint` 拉 MERT 权重
- `transformers` / `safetensors`：MERT 编码器

验证：

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

打印 `True` 和卡名才算过。

## 3. 放数据

训练计划里的路径都是 `/data/...` 开头，最省事的做法就是把数据放在 `/data`：

```bash
sudo mkdir -p /data
# 把 stage0 的 tape 和 mert_features 传进去，保持原来的目录层级
rsync -av stage0/ /data/stage0/
```

数据不在 `/data` 也行，用 `--data-root` 指过去，脚本会自动把计划里的 `/data` 前缀换掉：

```bash
python -m scripts.cloud_train_entry --plan /data/stage0/plans/xxx.json --data-root /mnt/mydisk
```

## 4. 开跑

先预检，不占卡：

```bash
python -m scripts.cloud_train_entry --plan /data/stage0/plans/xxx.json --dry-run
```

它会打印显卡型号、显存、计划路径、日志路径和最终要执行的命令，并检查 tape 和
mert_features 在不在。预检过了就正式跑：

```bash
# 前台，日志同时写 logs/<计划名>.log
python -m scripts.cloud_train_entry --plan /data/stage0/plans/xxx.json

# 后台，断开 SSH 也不停
python -m scripts.cloud_train_entry --plan /data/stage0/plans/xxx.json --background
```

断了想接着跑，加 `--resume`。

## 5. 看进度

```bash
tail -f logs/<计划名>.log
```

后台模式的 PID 会在启动时打印，停它就 `kill <pid>`。

## 分阶段换数据续训（两阶段入口）

盘不够一次放全量数据时，可以先用子集跑第一阶段，再把第一阶段完整 checkpoint 接着喂给新数据的第二阶段。

**第一阶段**

按正常流程用子集 A 的 tape / MERT 特征生成并训练计划，使用独立的 `--name`、`output`、`checkpoint_dir`。训练过程会写 `step-XXXX.pt` 完整 checkpoint（含模型、优化器动量、EMA、GradScaler、RNG）。换阶段只能用这种完整 checkpoint，`light-step-*.pt` 不行。

**第二阶段**

准备数据 B 的 tape / MERT 特征后，生成新计划时加两个参数：

```bash
python -m scripts.prepare_native_counterfactual_training \
  --tape <数据B的tape.json> --mert-features <数据B的特征目录> \
  --scale-config <config.json> --name stage2 \
  --optimizer-updates 1200 --learning-rate 5e-5 \
  --stage-from-plan <第一阶段实际执行的plan路径> \
  --stage-from-checkpoint <第一阶段checkpoint目录>/step-XXXX.pt \
  --exposure <stage2-exposure.json> --plan-output <stage2-plan.json>
```

用生产配方入口时，可以在 recipe 里写 `"stage_from_plan"` 和 `"stage_from_checkpoint"`，或直接给 `build_l322m_production.py` 传同名参数。

注意：

- `--stage-from-plan` 必须是**真正产出这个 checkpoint 的那份 plan 文件**。如果第一阶段用 `cloud_train_entry.py --data-root` 改写过路径，要传实际执行的 `.data-root.json`，不能用改路径之前的原计划。
- 第二阶段必须换新的 `--name` / `output` / `checkpoint_dir`，不能覆盖第一阶段产物。
- 保留状态：模型权重、优化器动量、EMA、GradScaler、RNG。清零重来：阶段内步数、学习率 warmup/余弦调度、训练曝光和验证集。
- 必须保持一致：模型 config、词表、loss、优化器设置（weight_decay/betas）、autocast、EMA decay、mel 统计、反事实条件输入契约。可以改：数据 tape/特征、验证集、训练步数、学习率、seed、checkpoint 频率和日志路径。
- 训练第二阶段照常用 `cloud_train_entry.py`。同阶段断点用 `--resume`；如果第二阶段还没写出自己的 checkpoint 就挂了，带 `--resume` 重跑会从第一阶段 checkpoint 重新开始第二阶段。

### 锁同一套验证集 / 官方离线评分

A/B 两个方案的训练 seed 或 tape 不完全一致时，默认抽出的验证窗口可能不是同一批。生成第一份计划后，其余计划加 `--validation-from-plan` 复用同一份 `validation_indices`（要求 tape 文件字节完全一致，否则直接报错）：

```bash
python -m scripts.prepare_native_counterfactual_training \
  ... --validation-from-plan plans/v1-a-stage2-plan.json \
  --plan-output plans/v1-b-stage2-plan.json
```

生产配方入口也认 `--validation-from-plan`（或 recipe 里的 `"validation_from_plan"`）。

只想用官方验证口径给已有 checkpoint 打分、不训练也不改 checkpoint 时，用下面这个只读入口；它调用训练入口同一个 `evaluate_validation`，输出结构与训练报告的 `curve` 点一致。`--validation-from-plan` 同样可用来让两个 checkpoint 共用同一套验证曲目：

```bash
python -m scripts.evaluate_local_song_checkpoint \
  --plan plans/v1-a-plan.json \
  --checkpoint runs/v1-a-checkpoints/step-1920.pt \
  --validation-from-plan plans/v1-shared-validation-plan.json \
  --output runs/v1-a-official-validation.json \
  --device cuda --overwrite
```

## 6. 数据准备

先跑一遍自检，看机器缺什么（只读，不下载）：

```bash
python -m scripts.smoke_data_prep --data-root /data
```

训练要的 tape 和 MERT 特征，用 `scripts/data_prep.py` 在任意 Linux 机器上生成，不碰 Modal：

| 命令 | 做什么 |
| --- | --- |
| `python -m scripts.data_prep ingest --data-root /data --osu-shards 0` | 下载并解析语料（先用一个 shard 试，确认通了再跑全部 205 个） |
| `python -m scripts.data_prep prepare --data-root /data --stage checkpoint --contract contract.json` | 下载 MERT 权重 |
| `python -m scripts.data_prep prepare --data-root /data --stage targets --contract contract.json` | 把谱面切成训练目标 |
| `python -m scripts.data_prep jobs --data-root /data --manifest /data/manifest/charts.jsonl` | 从清单生成提特征的任务合同 |
| `python -m scripts.data_prep extract --data-root /data --contract jobs.json` | 用 GPU 跑 MERT 12/23 层提特征（没卡会直接报错；CPU 跑不起来） |
| `python -m scripts.data_prep tape --data-root /data` | 把目标和特征拼成训练 tape |
| `python -m scripts.data_prep draft --audio new.mp3 --features-dir /data/new/feat` | 单曲提特征 |

`extract` 解码音频的临时目录默认是 `<data-root>/work/audio-cache`，`/tmp` 小的话可以用 `--temporary-root` 指到大盘。

`prepare` 的四个阶段按 `checkpoint` → `targets` → `raw` → `mel` 的顺序跑，每步都可断点续跑，已完成的批次会跳过。

### 准备合同长什么样

`prepare` 的 `--contract` 不是训练计划，是一个单独 JSON：

```json
{
  "output_root": "full-database-v1",
  "manifest": "manifest/charts.jsonl"
}
```

`output_root` 固定写 `full-database-v1`，`manifest` 是 `ingest` 产出的谱面清单，路径相对 `<data-root>`。
`ingest` 需要的 `phira_all_charts.jsonl` 已经在仓库根目录，不用另外准备。

## 和 Modal 的对应关系

| Modal 里做的事 | 现在 |
| --- | --- |
| `modal.Image` 装 torch | 机器上自己 `pip install` |
| `modal.Volume` 挂 `/data` | 数据直接放 `/data`，或 `--data-root` |
| `.spawn()` 后台跑 | `--background` |
| `data.commit()` 同步输出 | 输出直接写本机磁盘，不用同步 |
| 超时 `timeout=7200` | 机器不关机就一直跑，自己看日志 |

旧的 `beatfcn/cloud/` 已整体替换为 `beatfcn/data_prep/`，11 个 Modal 训练/数据入口脚本已经删除，
新流程只走 `scripts/cloud_train_entry.py`。
