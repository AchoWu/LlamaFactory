# 图片质量打分模型 SFT — 服务器执行手册

基座 `Qwen/Qwen3.5-0.8B`（多模态）· Full 全参数 · 8×H20 96GB
产物目录 `llamafactory_runs/qwen3.5-0.8b_full_20261217_1146/`（下称 `$RUN_DIR`）

```bash
export RUN_DIR=llamafactory_runs/qwen3.5-0.8b_full_20261217_1146
```

---

## 1. 下载并预处理图片

```bash
python image_quality/prepare_images.py --workers 32
```

- 按 **url 去重**下载：10262 条标注只有 9802 个唯一 url，每组只下一次、其余 img_id 复制本地文件。
- 图片落到 `data/image_quality_images/`，最长边压到 768px，小图保持原尺寸。
- **所有图片统一存 JPEG q95**（可用 `--quality` 调整）。不要按 `is_text` 分类编码——那会让"纯文本图"和 JPEG 压缩痕迹在训练数据里强相关，模型可以靠 DCT 伪影猜标签而不是真的看图，而线上图片质量不可控，这个捷径立刻失效。q95 兼顾文字截图的细笔画与体积，约 1.0GB。
- **可断点续跑**：已下载的自动跳过，失败清单写入 `image_quality/download_failed.jsonl`，重跑即重试。
- 预计 ~0.77GB。本机 32 并发实测约 2.2 张/秒（家宽）；服务器带宽好应更快，若明显慢就调高 `--workers`。

跑完检查：失败数应是个位数。失败基本是原图 404 / CDN 超时，这类图直接弃用不影响训练。

## 2. 生成训练/验证集

```bash
python image_quality/build_dataset.py
```

**同一 url 的多条标注会合并成一条**：标签取组内众数，平票则整组丢弃。这一步同时解决了三个问题——重复样本（某张"企业认证"图出现 74 次）、组内标签冲突、以及冲突组被按错误分层键分配。

预期输出：

```
标注 10262 条，图片就绪 ~9750 条
按 url 合并: ... -> 9780 张唯一图片
  组内标签冲突 41 组：取众数解决 19 组，平票丢弃 22 组
训练集 8801 条 / 验证集 979 条
验证集多数类基线: watermark 64.2%  ad 45.8%
```

**要看的两个数：**

1. **平票丢弃的组数**（预期 ~22）。这是真实的标签噪声，丢弃是正确的。
2. **验证集多数类基线**。这个数直接决定了训练出来后指标怎么解读，见第 4 节。

`训练/验证 url 泄漏` 由脚本 assert 保证为 0，不会再单独打印——按 url 分组切分后它恒成立，不是质量信号。

## 3. 训练（8 卡）

```bash
FORCE_TORCHRUN=1 nohup llamafactory-cli train $RUN_DIR/sft.yaml > $RUN_DIR/train.log 2>&1 &
```

`NPROC_PER_NODE` 默认就是机器上的 GPU 数，8 卡全用不用额外指定。若只用部分卡：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 NPROC_PER_NODE=4 \
  FORCE_TORCHRUN=1 nohup llamafactory-cli train $RUN_DIR/sft.yaml > $RUN_DIR/train.log 2>&1 &
```

- 有效 batch = 4 × 2 × 8 = 64，约 **414 步 / 3 epoch**。
- **每 50 步评一次验证集**（约 8 个点），`save_steps: 50`，保留最近 4 个 checkpoint。
- `load_best_model_at_end: true`：训练结束会自动回滚到 eval_loss 最低的 checkpoint，**导出的是最优模型而非最后一个**。

监控：

```bash
tr '\r' '\n' < $RUN_DIR/train.log | grep -oE "[0-9]+/[0-9]+ \[[^]]*\]" | tail -1   # 步数
grep -aoE "\{'loss':[^}]*\}" $RUN_DIR/train.log | tail -3                          # 训练 loss
grep -aoE "\{'eval_loss':[^}]*\}" $RUN_DIR/train.log | tail -5                      # 验证 loss
```

训练真正结束的判据：`pgrep -f "llamafactory-cli train"` 无输出 **且** 日志里出现 `train_runtime`。

loss 曲线：`saves/qwen3.5-0.8b/full/sft_20261217_1146/training_loss.png`

**续跑**：中断后把 `sft.yaml` 里的 `resume_from_checkpoint: null` 改成具体 checkpoint 路径（如 `saves/.../checkpoint-200`），或从最新自动恢复：

```bash
FORCE_TORCHRUN=1 llamafactory-cli train $RUN_DIR/sft.yaml \
  --resume_from_checkpoint $(ls -d saves/qwen3.5-0.8b/full/sft_20261217_1146/checkpoint-* | sort -V | tail -1)
```

> `overwrite_output_dir: false` 的效果是：**中断后直接重跑同一条命令会报错退出**，而不是从头覆盖已有 checkpoint。这是有意的——强制你显式选择"续跑"还是"换目录重来"。想重训就从上一个日期目录换个新名字，别删旧结果。

### 前 5 分钟要盯着

真正的报错都在这个窗口出现（OOM、模板不存在、数据集路径错）。确认看到 tqdm 进度条和第一条 `{'loss': ...}` 再离开。

若显存不够，把 `per_device_train_batch_size: 4` 降到 2、`gradient_accumulation_steps: 2` 升到 4（有效 batch 不变）。

## 4. 效果验证

```bash
CUDA_VISIBLE_DEVICES=0 python $RUN_DIR/evaluate.py
```

先用 `--limit 50` 快速试跑确认能跑通，再跑全量。

输出内容与读法：

```
验证集 979 条（每条为一张唯一图片）
JSON 解析成功 979/979 = 100.00%

                             watermark          ad
多数类基线                      64.2%       45.8%   <- 不超过它就没意义
准确率(解析成功样本)              xx.x%       xx.x%
准确率(全样本)                   xx.x%       xx.x%   <- 解析失败算错
QWK(0/1/2 有序刻度)              x.xxx       x.xxx
macro-F1(全类别)                 x.xxx       x.xxx

纯文本图识别（watermark=3，~55 条）: 召回 xx.x%  精确率 xx.x%
```

**解读顺序不能乱：**

1. **先看基线**。watermark 全猜 2 就有 64.2%，ad 全猜 2 有 45.8%。准确率只比基线高几个点说明模型基本在猜多数类。
2. **看 QWK**。watermark 的 0/1/2 是有序的，差一档和差两档不该等价；QWK 也自动扣掉类别不平衡的虚高。经验参考：<0.2 差，0.2-0.4 一般，0.4-0.6 尚可，>0.6 好。
3. **看 macro-F1**。召回单看会掩盖"3 分全召回、0/1 全错"——macro-F1 每类等权，能暴露这个问题。
4. **watermark=3 单独看**。它表示"纯文本图"，是独立类别而非比 2 更好的档位，所以 QWK 只在 0/1/2 子集上算。

> **注意验证集的乐观偏差**：`load_best_model_at_end` 让验证集参与了 checkpoint 选择，因此这里报的数字略偏乐观。要更严格的结论，应另留测试集；当前配置下把 QWK 与基线对照看即可，不要拿准确率小数点后一位下结论。

想自己交互测试：

```bash
llamafactory-cli chat $RUN_DIR/infer.yaml
```

解析失败率不是接近 100% 时，第一个要查的是模板（是否误用了 `qwen3_5` 而非 `qwen3_5_nothink`）。

## 5. 导出

```bash
CUDA_VISIBLE_DEVICES=0 llamafactory-cli export $RUN_DIR/export.yaml 2>&1 | tee $RUN_DIR/export.log
cp $RUN_DIR/INFERENCE.md models/Qwen3.5-0.8B-image-quality/
```

导出到 `models/Qwen3.5-0.8B-image-quality/`。Full 全参数没有 adapter，这一步只是把权重+tokenizer 整理到干净目录，不是"合并"。

**务必把 `INFERENCE.md` 一起带过去** —— `image_max_pixels=589824` 和 `qwen3_5_nothink` 不记录在权重里，下游加载时漏设就会掉点或输出思考链。

---

## 关键配置说明

| 配置 | 值 | 为什么 |
|---|---|---|
| `template` | `qwen3_5_nothink` | Qwen3.5 默认模板 `qwen3_5` 是 ReasoningTemplate，会先输出 `<think>` 再出 JSON，与"只输出一个 JSON"冲突。**训练/推理/导出三处必须一致**。 |
| `image_max_pixels` | `589824` (768²) | 图片已预缩放到最长边 768，这里设为兜底上限，不会二次压缩。角落小水印和二维码靠这个分辨率才看得见。 |
| `freeze_vision_tower` | `true` | 预训练 ViT 对水印/文字/二维码的特征提取已够用，模型主要学"怎么按这套标准打分"。 |
| `deepspeed` | `ds_z2_config.json` | 0.8B 全参在 96GB 单卡绰绰有余（权重 ~1.6G + 梯度 1.6G + Adam 6.4G），ZeRO-3 的参数分片通信纯属拖慢。放大到 7B+ 再换 z3。 |
| `eval_steps` | `50` | 全程 414 步 → 8 个点，足够看出 eval_loss 是否回升。原设 200 只有 2 个点，画不出曲线。 |
| `load_best_model_at_end` | `true` | 否则导出的是最后一个 checkpoint 而非最优的。 |
| `do_sample` | `false`（推理配置） | LlamaFactory 默认 `True, temperature=0.95`，打分任务必须贪心解码，否则结果不可复现。 |
| `cutoff_len` | `2560` | prompt ~1050 tokens + image ~750 tokens ≈ 1840，2048 只剩 200 余量。超长样本是**整条丢弃**（`supervised.py:172`，只打一行 warning）而非截断，且每条样本 prompt 相同、丢就是成批丢。2560 给足余量，0.8B 模型在 96GB 卡上几乎无成本。 |

## 已知的取舍

- **没有独立测试集**。验证集同时用于 checkpoint 选择和最终报告，指标偏乐观。当前数据量下另切测试集会再少 ~100 条训练数据，权衡后没做；如果后续要反复调参选型，建议加三分之一。
- **视觉塔冻结**。水印/二维码是极细粒度视觉信号，冻结 ViT 是否有瓶颈尚无证据。若 QWK 明显偏低，可做对照实验：`freeze_multi_modal_projector: false` 再跑一次比 QWK。
- **纯 JSON 输出**。`SCORE_WITH_REASON_PROMPT_TEMPLATE` 和标注里的 `remark` 字段未用上。监督信号只有十几个 token，若收敛不理想，改成带理由输出能把信号放大到 ~60 token，值得做消融。
