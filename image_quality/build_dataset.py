"""把 human_labels_all.jsonl 转成 LlamaFactory sharegpt 多模态数据集。

依赖 prepare_images.py 已下载好图片（只收录图片存在的样本）。

    python image_quality/build_dataset.py

产出 data/image_quality_train.json 和 data/image_quality_val.json。
按 (watermark, ad) 联合标签分层 90/10 划分；同一 url 的样本强制分到同一侧，防止验证集泄漏。
"""

import argparse
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))


def load_prompt() -> str:
    """从 image_quality_prompts.py 取 SCORE_PROMPT_TEMPLATE，避免两处维护。"""
    src = open(os.path.join(HERE, "image_quality_prompts.py"), encoding="utf-8").read()
    m = re.search(r'SCORE_PROMPT_TEMPLATE = """(.*?)"""', src, re.S)
    if not m:
        raise RuntimeError("未能在 image_quality_prompts.py 中找到 SCORE_PROMPT_TEMPLATE")
    return m.group(1).strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="image_quality/human_labels_all.jsonl")
    ap.add_argument("--image-dir", default="data/image_quality_images")
    ap.add_argument("--rel-prefix", default="image_quality_images", help="写进数据集的图片路径前缀（相对 data/）")
    ap.add_argument("--out-train", default="data/image_quality_train.json")
    ap.add_argument("--out-val", default="data/image_quality_val.json")
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    prompt = load_prompt()
    with open(args.labels, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    # 只保留图片已下载的样本
    kept, missing = [], 0
    for r in rows:
        if os.path.exists(os.path.join(args.image_dir, f"{r['img_id']}.jpg")):
            kept.append(r)
        else:
            missing += 1
    print(f"标注 {len(rows)} 条，图片就绪 {len(kept)} 条，缺图跳过 {missing} 条")
    if not kept:
        print("没有任何图片，请先运行 prepare_images.py", file=sys.stderr)
        return 1

    # 按 url 分组：同一张图的多条标注必须同进同出，否则验证集会泄漏
    by_url = defaultdict(list)
    for r in kept:
        by_url[r["url"]].append(r)

    # 分层键用组内第一条的标签；分层保证 3 分(纯文本)这类小类在验证集里有足量样本
    groups = list(by_url.values())
    strata = defaultdict(list)
    for g in groups:
        strata[(g[0]["watermark_detection"], g[0]["ad_detection"])].append(g)

    rng = random.Random(args.seed)
    train_rows, val_rows = [], []
    for key in sorted(strata):
        bucket = strata[key]
        rng.shuffle(bucket)
        n_val = round(len(bucket) * args.val_ratio)
        for g in bucket[:n_val]:
            val_rows.extend(g)
        for g in bucket[n_val:]:
            train_rows.extend(g)

    def to_sample(r: dict) -> dict:
        answer = json.dumps(
            {"watermark_detection": r["watermark_detection"], "ad_detection": r["ad_detection"]},
            ensure_ascii=False,
        )
        return {
            "messages": [
                {"role": "user", "content": f"<image>{prompt}"},
                {"role": "assistant", "content": answer},
            ],
            "images": [f"{args.rel_prefix}/{r['img_id']}.jpg"],
        }

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    for path, data in ((args.out_train, train_rows), (args.out_val, val_rows)):
        with open(path, "w", encoding="utf-8") as f:
            json.dump([to_sample(r) for r in data], f, ensure_ascii=False, indent=1)

    def dist(data, field):
        c = Counter(r[field] for r in data)
        return " ".join(f"{k}:{c[k]}({c[k]/len(data)*100:.1f}%)" for k in sorted(c))

    print(f"\n训练集 {len(train_rows)} 条 -> {args.out_train}")
    print(f"  watermark {dist(train_rows, 'watermark_detection')}")
    print(f"  ad        {dist(train_rows, 'ad_detection')}")
    print(f"验证集 {len(val_rows)} 条 -> {args.out_val}")
    print(f"  watermark {dist(val_rows, 'watermark_detection')}")
    print(f"  ad        {dist(val_rows, 'ad_detection')}")

    overlap = {r["url"] for r in train_rows} & {r["url"] for r in val_rows}
    print(f"\n训练/验证 url 交集: {len(overlap)}（应为 0）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
