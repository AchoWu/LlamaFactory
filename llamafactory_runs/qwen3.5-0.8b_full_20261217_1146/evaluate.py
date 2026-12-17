"""在验证集上批量推理，报告打分一致性指标。

训练结束后在服务器上运行：
    CUDA_VISIBLE_DEVICES=0 python llamafactory_runs/<run_id>/evaluate.py

用贪心解码（do_sample=False）：打分任务必须确定性，否则同一张图两次跑可能给出不同分数。

报告里先打多数类基线——模型只要学会"都答 2"就能拿到不低的准确率，没有基线对照
的准确率会严重误导。除准确率外还给 QWK（二次加权 kappa，评分一致性任务的标准
指标，惩罚差两档甚于差一档，且自动扣掉类别不平衡带来的虚高）和 macro-F1。

watermark 的 3 分表示"纯文本图"，是独立类别而非比 2 更好的档位，因此把它从
0/1/2 的有序刻度里拆出来单独报二分类指标，QWK 只在 0/1/2 子集上算。
"""

import argparse
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict

RUN_DIR = os.path.dirname(os.path.abspath(__file__))

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=os.path.join("saves", "qwen3.5-0.8b", "full", "sft_20261217_1146"))
ap.add_argument("--template", default="qwen3_5_nothink")
ap.add_argument("--val", default="data/image_quality_val.json")
ap.add_argument("--media-dir", default="data")
ap.add_argument("--limit", type=int, default=0, help="随机抽 N 条快速试跑，0 表示全量")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default=os.path.join(RUN_DIR, "eval_results.jsonl"))
args = ap.parse_args()

from llamafactory.chat import ChatModel  # noqa: E402

samples = json.load(open(args.val, encoding="utf-8"))
if args.limit:
    # 随机抽样而非取前 N 条：验证集是分层拼接后 shuffle 的，前 N 条不保证覆盖所有层
    import random

    samples = random.Random(args.seed).sample(samples, min(args.limit, len(samples)))
print(f"验证集 {len(samples)} 条，加载模型 {args.model} ...", flush=True)

chat = ChatModel(
    {
        "model_name_or_path": args.model,
        "template": args.template,
        "image_max_pixels": 589824,
        "infer_backend": "huggingface",
        "trust_remote_code": True,
        "do_sample": False,  # 贪心解码，保证可复现
        "max_new_tokens": 32,  # 输出只有十几个 token 的 JSON
    }
)

DIMS = ("watermark_detection", "ad_detection")
VALID = {"watermark_detection": {0, 1, 2, 3}, "ad_detection": {0, 1, 2}}
ORDINAL = {"watermark_detection": [0, 1, 2], "ad_detection": [0, 1, 2]}  # 有序刻度（watermark 的 3 另算）


def coerce(v) -> "int | None":
    """接受 3 / 3.0 / "3"，拒绝其他。模型偶尔会输出 float 或字符串。"""
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return int(v) if v.is_integer() else None
    if isinstance(v, str) and v.strip().isdigit():
        return int(v.strip())
    return None


def parse(text: str) -> "dict | None":
    """模型理论上只输出 JSON；容错地抠出来，避免把格式问题误记成能力问题。"""
    t = re.sub(r"^\s*```(?:json)?|```\s*$", "", text.strip(), flags=re.M)  # 去 markdown 围栏
    obj = None
    for m in re.finditer(r"\{.*?\}", t, re.S):  # 允许嵌套/多个候选，取第一个能解析的
        try:
            obj = json.loads(m.group(0))
            break
        except json.JSONDecodeError:
            continue
    if not isinstance(obj, dict):
        return None
    out = {}
    for d in DIMS:
        v = coerce(obj.get(d))
        if v is None or v not in VALID[d]:
            return None
        out[d] = v
    return out


def qwk(pairs: "list[tuple[int, int]]", labels: "list[int]") -> float:
    """二次加权 kappa。pairs 为 (gold, pred)，只在有序刻度上有意义。"""
    if not pairs:
        return float("nan")
    k = len(labels)
    idx = {v: i for i, v in enumerate(labels)}
    n = len(pairs)
    obs = [[0.0] * k for _ in range(k)]
    for g, p in pairs:
        obs[idx[g]][idx[p]] += 1
    gold_m, pred_m = [0.0] * k, [0.0] * k
    for g, p in pairs:
        gold_m[idx[g]] += 1
        pred_m[idx[p]] += 1
    num = den = 0.0
    for i in range(k):
        for j in range(k):
            w = (i - j) ** 2 / (k - 1) ** 2
            num += w * obs[i][j]
            den += w * gold_m[i] * pred_m[j] / n
    return 1 - num / den if den else float("nan")


def macro_f1(pairs, labels) -> float:
    if not pairs:
        return float("nan")
    scores = []
    for c in labels:
        tp = sum(1 for g, p in pairs if g == c and p == c)
        fp = sum(1 for g, p in pairs if g != c and p == c)
        fn = sum(1 for g, p in pairs if g == c and p != c)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(scores) / len(scores)


results = {d: [] for d in DIMS}  # 解析成功样本的 (gold, pred)
parse_fail = 0
records = []
t0 = time.time()

for i, s in enumerate(samples, 1):
    gold = json.loads(s["messages"][1]["content"])
    img = os.path.join(args.media_dir, s["images"][0])
    prompt = s["messages"][0]["content"].replace("<image>", "", 1)

    resp = chat.chat([{"role": "user", "content": "<image>" + prompt}], images=[img])[0].response_text
    pred = parse(resp)

    if pred is None:
        parse_fail += 1
    else:
        for d in DIMS:
            results[d].append((gold[d], pred[d]))

    records.append({"image": s["images"][0], "gold": gold, "pred": pred, "raw": resp})

    if i % 50 == 0 or i == len(samples):
        acc = {d: sum(1 for g, p in results[d] if g == p) / i * 100 for d in DIMS}
        el = time.time() - t0
        print(
            f"  [{i}/{len(samples)}] wm={acc['watermark_detection']:.1f}% ad={acc['ad_detection']:.1f}% "
            f"解析失败={parse_fail}  {i / el:.2f}/s ETA {(len(samples) - i) / (i / el) / 60:.1f}min",
            flush=True,
        )

n = len(samples)
n_ok = n - parse_fail
with open(args.out, "w", encoding="utf-8") as f:
    for r in records:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

gold_all = [json.loads(s["messages"][1]["content"]) for s in samples]
base = {d: max(Counter(g[d] for g in gold_all).values()) / n * 100 for d in DIMS}

print("\n" + "=" * 68)
print(f"验证集 {n} 条（每条为一张唯一图片）   耗时 {(time.time() - t0) / 60:.1f}min")
print(f"JSON 解析成功 {n_ok}/{n} = {n_ok / n * 100:.2f}%")
print()
print(f"{'':28}{'watermark':>12}{'ad':>12}")
print(f"{'多数类基线':<24}{base['watermark_detection']:>11.1f}%{base['ad_detection']:>11.1f}%   <- 不超过它就没意义")
acc_ok = {d: sum(1 for g, p in results[d] if g == p) / n_ok * 100 if n_ok else 0.0 for d in DIMS}
acc_all = {d: sum(1 for g, p in results[d] if g == p) / n * 100 for d in DIMS}
print(f"{'准确率(解析成功样本)':<21}{acc_ok['watermark_detection']:>11.1f}%{acc_ok['ad_detection']:>11.1f}%")
print(f"{'准确率(全样本)':<23}{acc_all['watermark_detection']:>11.1f}%{acc_all['ad_detection']:>11.1f}%   <- 解析失败算错")

# watermark: 3 分是"纯文本"独立类别，从有序刻度里拆出来
wm_pairs = results["watermark_detection"]
wm_ord = [(g, p) for g, p in wm_pairs if g != 3 and p != 3]
n_gold3 = sum(1 for g, p in wm_pairs if g == 3)  # 本身是纯文本图，合理排除
n_pred3 = sum(1 for g, p in wm_pairs if g != 3 and p == 3)  # 正常图被误判成纯文本
n_excluded = len(wm_pairs) - len(wm_ord)
print(f"{'QWK(0/1/2 有序刻度)':<22}{qwk(wm_ord, [0, 1, 2]):>11.3f}{qwk(results['ad_detection'], [0, 1, 2]):>12.3f}")
print(
    f"  watermark 的 QWK 排除了 {n_excluded} 条含 3 的样本，分母 {len(wm_ord)} 条："
    f"其中 {n_gold3} 条本身是纯文本图（合理排除），{n_pred3} 条是被误判成纯文本的正常图"
)
if n_pred3:
    print(f"  注意：那 {n_pred3} 条误判不进入 QWK，会把该指标抬高；对照上面的准确率看。")
print(f"{'macro-F1(全类别)':<23}{macro_f1(results['watermark_detection'], sorted(VALID['watermark_detection'])):>11.3f}{macro_f1(results['ad_detection'], [0, 1, 2]):>12.3f}")

wm = results["watermark_detection"]
tp = sum(1 for g, p in wm if g == 3 and p == 3)
fp = sum(1 for g, p in wm if g != 3 and p == 3)
fn = sum(1 for g, p in wm if g == 3 and p != 3)
n_text = tp + fn
print(f"\n纯文本图识别（watermark=3，{n_text} 条）: 召回 {tp / n_text * 100 if n_text else 0:.1f}%  "
      f"精确率 {tp / (tp + fp) * 100 if tp + fp else 0:.1f}%  (误判为纯文本 {fp} 条)")

for d in DIMS:
    labels = sorted(VALID[d])
    conf = defaultdict(Counter)
    for g, p in results[d]:
        conf[g][p] += 1
    print(f"\n{d} 混淆矩阵（行=真实, 列=预测；仅统计解析成功样本）")
    print("       " + "".join(f"{p:>7}" for p in labels) + "     召回")
    for g in labels:
        tot = sum(conf[g].values())
        rec = f"{conf[g][g] / tot * 100:5.1f}%" if tot else "    -"
        print(f"  真{g}  " + "".join(f"{conf[g][p]:>7}" for p in labels) + f"   {rec}")

print(f"\n逐条结果已写入 {args.out}")
print("解读提示：先看基线那一行，准确率没明显超过基线就说明模型只是在猜多数类。")
