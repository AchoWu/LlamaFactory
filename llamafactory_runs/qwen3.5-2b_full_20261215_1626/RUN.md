# 图片质量打分模型 SFT — 服务器执行手册

基座 `Qwen/Qwen3.5-2B`（多模态）· Full 全参数 · 8×H20 96GB
产物目录 `llamafactory_runs/qwen3.5-2b_full_20261215_1626/`（下称 `$RUN_DIR`）

```bash
export RUN_DIR=llamafactory_runs/qwen3.5-2b_full_20261215_1626
```

---

## 1. 下载并预处理图片（约 0.77GB）

```bash
python image_quality/prepare_images.py --workers 32
```

- 图片落到 `data/image_quality_images/`，最长边压到 768px，小图保持原尺寸。
- **可断点续跑**：已下载的自动跳过，失败清单写入 `image_quality/download_failed.jsonl`，重跑即重试。
- 本机 16 并发实测 1.1 张/秒（家宽）。服务器带宽好的话 32 并发应能到 10+ 张/秒，约 20 分钟；若明显慢于此，调高 `--workers`。
- 若服务器在海外、访问不了微信/淘宝 CDN，改在国内机器下载后打包传过去。

## 2. 生成训练/验证集

```bash
python image_quality/build_dataset.py
```

产出 `data/image_quality_train.json`（~9200 条）和 `data/image_quality_val.json`（~1026 条）。
按 (watermark, ad) 联合标签分层 90/10，同一 url 的样本强制同侧，防验证集泄漏。
数据集已注册进 `data/dataset_info.json`，无需再改。

跑完检查输出里这行必须是 0：`训练/验证 url 交集: 0`

## 3. 训练（8 卡）

```bash
FORCE_TORCHRUN=1 NNODES=1 NPROC_PER_NODE=8 \
  nohup llamafactory-cli train $RUN_DIR/sft.yaml > $RUN_DIR/train.log 2>&1 &
```

- 有效 batch = 4 × 2 × 8 = 64，约 **432 步 / 3 epoch**。
- 每 200 步在验证集上评一次，checkpoint 存 `saves/qwen3.5-2b/full/sft_20261215_1626/`。
- 若 8 张卡不是全空，用 `CUDA_VISIBLE_DEVICES=0,1,...` 指定空闲卡，并把 `NPROC_PER_NODE` 改成对应数量。

看进度：

```bash
tr '\r' '\n' < $RUN_DIR/train.log | grep -oE "[0-9]+/[0-9]+ \[[^]]*\]" | tail -1   # 步数
grep -aoE "\{'loss':[^}]*\}" $RUN_DIR/train.log | tail -3                          # 训练 loss
grep -aoE "\{'eval_loss':[^}]*\}" $RUN_DIR/train.log | tail -3                      # 验证 loss
```

训练真正结束的判据：`pgrep -f "llamafactory-cli train"` 无输出 **且** 日志里出现 `train_runtime`。
loss 曲线：`saves/qwen3.5-2b/full/sft_20261215_1626/training_loss.png`

**盯 eval_loss**：如果它开始回升而 train loss 继续降，就是过拟合了，用更早的 checkpoint（`checkpoint-200` 等）。

## 4. 效果验证

```bash
CUDA_VISIBLE_DEVICES=0 python $RUN_DIR/evaluate.py
```

输出两个维度各自的准确率、混淆矩阵、JSON 解析成功率、两项全对率；逐条结果写入 `$RUN_DIR/eval_results.jsonl`。

先用 `--limit 50` 快速试一次确认能跑通，再跑全量。

**关注点**：
- JSON 解析成功率应接近 100%，否则说明 `qwen3_5_nothink` 模板没生效、模型还在输出思考链。
- watermark 的 3 分（纯文本图，验证集约 55 条）单独看召回，这是小类。
- 0 分和 1 分之间的混淆最常见——评分标准里这两档本来就靠主观程度判断。

想自己交互测试：

```bash
llamafactory-cli chat $RUN_DIR/infer.yaml
```

## 5. 导出

```bash
CUDA_VISIBLE_DEVICES=0 llamafactory-cli export $RUN_DIR/export.yaml 2>&1 | tee $RUN_DIR/export.log
```

导出到 `models/Qwen3.5-2B-image-quality/`。
Full 全参数没有 adapter，这一步只是把权重+tokenizer 整理到一个干净目录，不是"合并"。

---

## 关键配置说明

| 配置 | 值 | 为什么 |
|---|---|---|
| `template` | `qwen3_5_nothink` | Qwen3.5 默认模板 `qwen3_5` 是 ReasoningTemplate，会先输出 `<think>` 再出 JSON，与"只输出一个 JSON"冲突。**训练/推理/导出三处必须一致**。 |
| `image_max_pixels` | `589824` (768²) | 图片已预缩放到最长边 768，这里设为兜底上限，不会二次压缩。角落小水印和二维码靠这个分辨率才看得见。 |
| `freeze_vision_tower` | `true` | 预训练 ViT 对水印/文字/二维码的特征提取已够用，模型主要学的是"怎么按这套标准打分"。 |
| `cutoff_len` | `2048` | prompt ~1050 tokens + image ~750 tokens，余量充足。 |
| `eval_dataset` | 独立验证集 | 比 `val_size` 的随机切分好：分层保证小类有样本，按 url 分组防 460 条重复 url 泄漏。 |
