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
