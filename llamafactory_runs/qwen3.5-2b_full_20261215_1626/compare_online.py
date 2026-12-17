"""对比微调模型与线上模型的打分准确率（以 eval_results.jsonl 的 gold 为人工标注）。

    python llamafactory_runs/<run_id>/compare_online.py

只在"验证集 ∩ 线上结果表"的交集上比较，两边同题同卷才可比。
线上表里越界的分值（watermark 的 4/5/6/8/9）和空值一律按"答错"计入，
不静默丢弃——丢掉只会把线上准确率抬高。
"""

import argparse
import json
import math
import os
from collections import Counter, defaultdict

RUN_DIR = os.path.dirname(os.path.abspath(__file__))

DIMS = ("watermark_detection", "ad_detection")
VALID = {"watermark_detection": {0, 1, 2, 3}, "ad_detection": {0, 1, 2}}
CN = {"watermark_detection": "watermark", "ad_detection": "ad"}


def qwk(pairs, labels):
    """二次加权 kappa，只在有序刻度上有意义。"""
    if not pairs:
        return float("nan")
    k = len(labels)
    idx = {v: i for i, v in enumerate(labels)}
    n = len(pairs)
    obs = [[0.0] * k for _ in range(k)]
    gold_m, pred_m = [0.0] * k, [0.0] * k
    for g, p in pairs:
        obs[idx[g]][idx[p]] += 1
        gold_m[idx[g]] += 1
        pred_m[idx[p]] += 1
    num = den = 0.0
    for i in range(k):
        for j in range(k):
            w = (i - j) ** 2 / (k - 1) ** 2
            num += w * obs[i][j]
            den += w * gold_m[i] * pred_m[j] / n
    return 1 - num / den if den else float("nan")


def coerce(v):
    if v is None:
        return None
    if isinstance(v, bool):
        return None
    if isinstance(v, float):
        return None if math.isnan(v) else (int(v) if v.is_integer() else None)
    if isinstance(v, int):
        return v
    if isinstance(v, str) and v.strip().lstrip("-").isdigit():
        return int(v.strip())
    return None


def load_online(path: str) -> dict:
    """读线上打分，按 img_id 索引。

    .jsonl  = extract_raw_rows.py 的产出，线上分在 online_watermark/online_ad，
              覆盖全部有人工标注的图（推荐）。
    .xlsx   = 早期那份导出，只覆盖约一半，表头是中文且终端下显示为乱码，按列位置取。
    """
    if path.endswith(".jsonl"):
        out = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                out[str(r["img_id"])] = {
                    "watermark_detection": coerce(r.get("online_watermark")),
                    "ad_detection": coerce(r.get("online_ad")),
                }
        return out

    import pandas as pd  # 只有读 xlsx 才需要

    x = pd.read_excel(path)
    cols = x.columns.tolist()
    wm_col, ad_col = cols[-2], cols[-1]  # 倒数第二列水印、最后一列广告
    return {
        str(r["img_id"]): {
            "watermark_detection": coerce(r[wm_col]),
            "ad_detection": coerce(r[ad_col]),
        }
        for _, r in x.iterrows()
    }


ap = argparse.ArgumentParser()
ap.add_argument("--eval", default=os.path.join(RUN_DIR, "eval_results.jsonl"), help="新训模型的逐条预测")
ap.add_argument(
    "--online",
    default=os.path.join(RUN_DIR, "online_result.xlsx"),
    help="线上打分：extract_raw_rows.py 产出的 .jsonl（全量，推荐）或早期 .xlsx（半量）",
)
args = ap.parse_args()

# ---- 读两边 ----
rows = [json.loads(l) for l in open(args.eval, encoding="utf-8")]
online = load_online(args.online)
print(f"线上打分来源: {os.path.basename(args.online)}")


def key(path):
    return os.path.basename(path).rsplit(".", 1)[0]


pairs_in_both = [(r, online[key(r["image"])]) for r in rows if key(r["image"]) in online]
n = len(pairs_in_both)

print("=" * 72)
print(f"验证集 {len(rows)} 条，线上打分 {len(online)} 条，可比交集 {n} 条")
print(f"  验证集中有 {len(rows) - n} 条不在线上表里，本次对比不计入")

# ---- 循环引用自检：线上表的分值是不是就是 gold 本身 ----
print("\n[自检] 线上表分值与 gold 完全一致的比例（若接近 100% 说明两者同源，对比无意义）：")
for d in DIMS:
    same = sum(1 for r, o in pairs_in_both if r["gold"][d] == o[d])
    print(f"  {CN[d]:<10} {same}/{n} = {same / n * 100:.1f}%")

# ---- 三方对比 ----
stat = {}
for d in DIMS:
    gold = [r["gold"][d] for r, _ in pairs_in_both]
    ft = [r["pred"][d] if r["pred"] else None for r, _ in pairs_in_both]
    on = [o[d] for _, o in pairs_in_both]
    on = [v if v in VALID[d] else None for v in on]  # 越界值按无效处理
    stat[d] = {"gold": gold, "ft": ft, "on": on}

print("\n" + "=" * 72)
print(f"{'':30}{'watermark':>14}{'ad':>14}")
base = {}
for d in DIMS:
    base[d] = max(Counter(stat[d]["gold"]).values()) / n * 100
print(f"{'多数类基线':<26}{base[DIMS[0]]:>13.1f}%{base[DIMS[1]]:>13.1f}%   <- 不超过它就没意义")

for name, k in (("微调模型", "ft"), ("线上模型", "on")):
    accs = []
    for d in DIMS:
        ok = sum(1 for g, p in zip(stat[d]["gold"], stat[d][k]) if p is not None and g == p)
        accs.append(ok / n * 100)
    print(f"{name + ' 准确率(全样本)':<23}{accs[0]:>13.1f}%{accs[1]:>13.1f}%")

for name, k in (("微调模型", "ft"), ("线上模型", "on")):
    inv = [sum(1 for p in stat[d][k] if p is None) for d in DIMS]
    print(f"{name + ' 无效/缺失输出':<22}{inv[0]:>13d} {inv[1]:>13d}")

print()
for name, k in (("微调模型", "ft"), ("线上模型", "on")):
    qs = []
    for d in DIMS:
        ps = [(g, p) for g, p in zip(stat[d]["gold"], stat[d][k]) if p is not None and g != 3 and p != 3]
        qs.append(qwk(ps, [0, 1, 2]))
    print(f"{name + ' QWK(0/1/2)':<24}{qs[0]:>13.3f}{qs[1]:>14.3f}")

# ---- 逐维度对照表 ----
for d in DIMS:
    print("\n" + "-" * 72)
    print(f"{d}  混淆矩阵（行=人工标注, 列=预测）")
    labels = sorted(VALID[d])
    for name, k in (("微调模型", "ft"), ("线上模型", "on")):
        conf = defaultdict(Counter)
        for g, p in zip(stat[d]["gold"], stat[d][k]):
            conf[g][p if p is not None else "x"] += 1
        print(f"\n  [{name}]")
        print("         " + "".join(f"{p:>7}" for p in labels) + f"{'无效':>7}     召回")
        for g in labels:
            tot = sum(conf[g].values())
            rec = f"{conf[g][g] / tot * 100:5.1f}%" if tot else "    -"
            print(f"    真{g}  " + "".join(f"{conf[g][p]:>7}" for p in labels) + f"{conf[g]['x']:>7}   {rec}")

# ---- 谁赢谁输 ----
print("\n" + "=" * 72)
print("逐条胜负（仅交集样本）")
for d in DIMS:
    both = win = lose = tie_wrong = 0
    for g, f_, o in zip(stat[d]["gold"], stat[d]["ft"], stat[d]["on"]):
        fo, oo = (f_ == g), (o == g)
        if fo and oo:
            both += 1
        elif fo:
            win += 1
        elif oo:
            lose += 1
        else:
            tie_wrong += 1
    print(f"  {CN[d]:<10} 都对 {both:>4}   只有微调对 {win:>4}   只有线上对 {lose:>4}   都错 {tie_wrong:>4}")
