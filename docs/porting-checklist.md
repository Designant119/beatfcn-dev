# 从 Modal 移植到本地：检查清单

2026-12 把 `beatfcn/cloud/` 整包迁到 `beatfcn/data_prep/` 时踩过的坑。以后移植别的模块，照这条单子过一遍，能省掉大部分“跑起来才知道”的问题。

## 一、先机械 diff，再跑

把原文件从 git 历史里拿出来，和移植版逐行 diff：

```bash
git show <commit>^:beatfcn/cloud/xxx_app.py > /tmp/orig.py
diff -u /tmp/orig.py beatfcn/data_prep/xxx.py
```

重点不是函数体，是**外层控制**：

- [ ] 超时：Modal 的 `timeout=` 有没有对应的本地超时/杀进程组
- [ ] 并发：`.map.aio` / `max_containers` 有没有被压成串行
- [ ] 环境变量：`PYTHONPATH`、`OMP_NUM_THREADS`、`PYTHONUNBUFFERED`
- [ ] 生命周期：`vol.reload()` / `data.commit()` 删掉后，本地读写是否仍然一致
- [ ] 异常语义：`return_exceptions=True` 的地方，本地是否仍不中断整批

## 二、本地没有、Modal 镜像里有的东西

- [ ] `ffmpeg`（`ingest` 解码、`draft` 提特征）
- [ ] `requests`（`ingest` 下载）
- [ ] `huggingface_hub` 的 API 版本（`snapshot_download` 参数会变）
- [ ] CUDA / torch 版本
- [ ] `/tmp` 空间（Modal 容器大，本地可能只有几 G）

## 三、路径

- [ ] 所有 `/data` 写死的地方改成可配（`data_root` / `set_root`）
- [ ] 相对路径 vs 绝对路径（`MertFeatureStore` 的教训）
- [ ] 临时目录跟随数据盘，不跟 `/tmp`（`temporary_root`）
- [ ] 输出目录父级自动创建

## 四、合同与字段

- [ ] Modal launcher 注入的字段（`source_sha256`、`dispatch_deadline_unix`）本地可能没有，改成可选
- [ ] 返回的 dict 必须 JSON 可序列化（不能夹 `Path`）
- [ ] `run_id` 从参数改成合同字段

## 五、并发与线程数

- [ ] 原容器 8 核写死 `CPU_WORKERS=8`，真机 32/64 核要自动
- [ ] 线程数上限（32）防止打满文件句柄
- [ ] 下载并发对齐原 `max_containers`，别把 2 并发压成 1

## 六、本次实际修过的 12 条

1. `prepare.py` 缺 `set_root`/`_commit`——机械替换锚点没命中，函数没生成
2. `source_sha256` KeyError——本地合同不带该字段
3. `jobs` 生成器缺失——`extract` 没输入
4. `local_dir_use_symlinks` 弃用——新版 `huggingface_hub` 删了
5. `requirements.txt` 缺 `requests`——`ingest` ImportError
6. `extract` 检查点路径写死 `/data`——`--data-root` 别处找不到
7. `draft` 丢超时杀进程组——坏音频卡死
8. `ingest` 的 `phira_download` 串行——下载慢一倍
9. `ingest` 的 `stamp` 串行——盖章慢
10. `tape` 丢 `PYTHONPATH`——边界目录跑不起来
11. `ingest` 断点续传哈希算错——续传形同虚设
12. `ingest` 没装 ffmpeg 就崩——本地机器常见

## 七、验证方式

- [ ] `python -c "import beatfcn.data_prep.xxx"` 能导入
- [ ] `python -m scripts.data_prep xxx --help` 参数齐全
- [ ] 全量测试零回归
- [ ] 真机 GPU 跑一次最小合同（这一步云主机做不了）
- [ ] 真机先跑 `python -m scripts.smoke_data_prep --data-root /data`，看环境缺什么
