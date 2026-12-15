"""把 human_labels_all.jsonl 转成 LlamaFactory sharegpt 多模态数据集。

依赖 prepare_images.py 已下载好图片（只收录图片存在的样本）。

    python image_quality/build_dataset.py

产出 data/image_quality_train.json 和 data/image_quality_val.json。

同一 url 的多条标注会合并成一条：标签取组内众数，平票则整组丢弃。这既去掉了重复
样本（如某张"企业认证"图出现 74 次，全量学 74 遍、或垄断验证集 6.8% 的权重），
也解决了组内标签冲突。合并后按 (watermark, ad) 分层 90/10 划分。
"""

import argparse
import importlib.util
import json
import os
import random
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))


def load_prompt() -> str:
    """从 image_quality_prompts.py 取 SCORE_PROMPT_TEMPLATE。

    直接按路径 import（该模块无副作用），比正则解析源码稳：换个引号风格正则就静默失败。
    """
    path = os.path.join(HERE, "image_quality_prompts.py")
    spec = importlib.util.spec_from_file_location("image_quality_prompts", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.SCORE_PROMPT_TEMPLATE.strip()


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

    # 按 url 合并：同一个 url 就是同一张图，多条标注取众数
    by_url = defaultdict(list)
    for r in kept:
        by_url[r["url"]].append(r)

    merged, n_conflict, n_tie, n_dup = [], 0, 0, 0
    for url, group in by_url.items():
        votes = Counter((r["watermark_detection"], r["ad_detection"]) for r in group)
        if len(group) > 1:
            n_dup += len(group) - 1
        if len(votes) > 1:
            n_conflict += 1
            top = votes.most_common()
            if top[0][1] == top[1][1]:  # 平票，无法判定真值，整组丢弃
                n_tie += 1
                continue
        (wm, ad), _ = votes.most_common(1)[0]
        rep = dict(group[0])
        rep["watermark_detection"], rep["ad_detection"] = wm, ad
        rep["_n_annotations"] = len(group)
        merged.append(rep)

    print(f"\n按 url 合并: {len(kept)} 条 -> {len(merged)} 张唯一图片（去掉 {n_dup} 条重复标注）")
    print(f"  组内标签冲突 {n_conflict} 组：取众数解决 {n_conflict - n_tie} 组，平票丢弃 {n_tie} 组")

    # 分层 90/10。合并后每张图只有一个标签，分层键不再有歧义
    strata = defaultdict(list)
    for r in merged:
        strata[(r["watermark_detection"], r["ad_detection"])].append(r)

    rng = random.Random(args.seed)
    train_rows, val_rows = [], []
    for key in sorted(strata):
        bucket = strata[key]
        rng.shuffle(bucket)
        n_val = round(len(bucket) * args.val_ratio)
        val_rows.extend(bucket[:n_val])
        train_rows.extend(bucket[n_val:])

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
        if not data:
            return "(空)"
        c = Counter(r[field] for r in data)
        return " ".join(f"{k}:{c[k]}({c[k] / len(data) * 100:.1f}%)" for k in sorted(c))

    def baseline(data, field):
        """全猜多数类能拿到的准确率。模型不明显超过它就说明没学到东西。"""
        if not data:
            return float("nan")
        c = Counter(r[field] for r in data)
        return max(c.values()) / len(data) * 100

    print(f"\n训练集 {len(train_rows)} 条 -> {args.out_train}")
    print(f"  watermark {dist(train_rows, 'watermark_detection')}")
    print(f"  ad        {dist(train_rows, 'ad_detection')}")
    print(f"验证集 {len(val_rows)} 条 -> {args.out_val}")
    print(f"  watermark {dist(val_rows, 'watermark_detection')}")
    print(f"  ad        {dist(val_rows, 'ad_detection')}")
    print(
        f"\n验证集多数类基线（模型必须明显超过它才有意义）: "
        f"watermark {baseline(val_rows, 'watermark_detection'):.1f}%  ad {baseline(val_rows, 'ad_detection'):.1f}%"
    )

    assert not ({r["url"] for r in train_rows} & {r["url"] for r in val_rows}), "训练/验证集 url 泄漏"
    return 0


if __name__ == "__main__":
    sys.exit(main())
