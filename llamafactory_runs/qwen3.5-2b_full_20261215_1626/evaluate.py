"""在验证集上批量推理，输出水印/广告两个维度的准确率与混淆矩阵。

训练结束后在服务器上运行：
    CUDA_VISIBLE_DEVICES=0 python llamafactory_runs/<run_id>/evaluate.py

参数与同目录 infer.yaml 保持一致（Full 全参数，无 adapter）。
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
ap.add_argument("--model", default=os.path.join("saves", "qwen3.5-2b", "full", "sft_20261215_1626"))
ap.add_argument("--template", default="qwen3_5_nothink")
ap.add_argument("--val", default="data/image_quality_val.json")
ap.add_argument("--media-dir", default="data")
ap.add_argument("--limit", type=int, default=0, help="只评测前 N 条，0 表示全量")
ap.add_argument("--out", default=os.path.join(RUN_DIR, "eval_results.jsonl"))
args = ap.parse_args()

from llamafactory.chat import ChatModel  # noqa: E402

samples = json.load(open(args.val, encoding="utf-8"))
if args.limit:
    samples = samples[: args.limit]
print(f"验证集 {len(samples)} 条，加载模型 {args.model} ...", flush=True)

chat = ChatModel(
    {
        "model_name_or_path": args.model,
        "template": args.template,
        "image_max_pixels": 589824,
        "infer_backend": "huggingface",
        "trust_remote_code": True,
    }
)

DIMS = ("watermark_detection", "ad_detection")
VALID = {"watermark_detection": {0, 1, 2, 3}, "ad_detection": {0, 1, 2}}


def parse(text: str) -> dict | None:
    """模型理论上只输出 JSON；容错地抠出第一个 JSON 对象。"""
    m = re.search(r"\{[^{}]*\}", text, re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    out = {}
    for d in DIMS:
        v = obj.get(d)
        if not isinstance(v, int) or v not in VALID[d]:
            return None
        out[d] = v
    return out


correct = {d: 0 for d in DIMS}
confusion = {d: defaultdict(Counter) for d in DIMS}
both_correct = 0
parse_fail = 0
records = []
t0 = time.time()

for i, s in enumerate(samples, 1):
    gold = json.loads(s["messages"][1]["content"])
    img = os.path.join(args.media_dir, s["images"][0])
    prompt = s["messages"][0]["content"].replace("<image>", "", 1)

    resp = chat.chat(
        [{"role": "user", "content": "<image>" + prompt}],
        images=[img],
    )[0].response_text
    pred = parse(resp)

    if pred is None:
        parse_fail += 1
    else:
        hits = 0
        for d in DIMS:
            confusion[d][gold[d]][pred[d]] += 1
            if pred[d] == gold[d]:
                correct[d] += 1
                hits += 1
        if hits == len(DIMS):
            both_correct += 1

    records.append({"image": s["images"][0], "gold": gold, "pred": pred, "raw": resp})

    if i % 50 == 0 or i == len(samples):
        el = time.time() - t0
        print(
            f"  [{i}/{len(samples)}] watermark={correct['watermark_detection']/i*100:.1f}% "
            f"ad={correct['ad_detection']/i*100:.1f}% both={both_correct/i*100:.1f}% "
            f"解析失败={parse_fail}  {i/el:.2f}/s ETA {(len(samples)-i)/(i/el)/60:.1f}min",
            flush=True,
        )

n = len(samples)
with open(args.out, "w", encoding="utf-8") as f:
    for r in records:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

print("\n" + "=" * 60)
print(f"验证集 {n} 条   耗时 {(time.time()-t0)/60:.1f}min")
print(f"JSON 解析成功率   {(n-parse_fail)/n*100:.2f}%  ({parse_fail} 条失败)")
print(f"watermark 准确率  {correct['watermark_detection']/n*100:.2f}%")
print(f"ad 准确率         {correct['ad_detection']/n*100:.2f}%")
print(f"两项全对          {both_correct/n*100:.2f}%")

for d in DIMS:
    labels = sorted(VALID[d])
    print(f"\n{d} 混淆矩阵（行=真实, 列=预测）")
    print("       " + "".join(f"{p:>7}" for p in labels) + "    召回")
    for g in labels:
        row = confusion[d][g]
        tot = sum(row.values())
        rec = f"{row[g]/tot*100:5.1f}%" if tot else "    -"
        print(f"  真{g}  " + "".join(f"{row[p]:>7}" for p in labels) + f"   {rec}")

print(f"\n逐条结果已写入 {args.out}")
