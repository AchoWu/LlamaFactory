"""按 human_labels_all.jsonl 的清单，从服务器原始表里取回对应的完整行。

在服务器上运行：
    python image_quality/extract_raw_rows.py \
        --labels image_quality/human_labels_all.jsonl \
        --raw /group/40092/howu/ai_or_real_img/dataset/260811/ad_watermark_labels.jsonl \
        --out image_quality/raw_rows_matched.jsonl

三份打分来自三个不同的东西，输出里用不同字段名分开装，不要混：
    watermark_detection / ad_detection   人工标注（来自 --labels），即真值
    online_watermark    / online_ad      线上模型打分（来自 --raw 的同名两列）
    新训模型的预测不在本脚本范围内，在 llamafactory_runs/<run>/eval_results.jsonl

原始表里那两列字段名恰好也叫 watermark_detection/ad_detection，但含义是线上打分。
直接 dict(raw) 打底会让线上分顶着"人工标注"的字段名流进下游，所以这里显式改名。
两者本来就该大面积不一致（实测约 68% 的图至少一维不同）——那是线上模型的误差，不是数据问题。

主键用 img_id，不用 url：
  - img_id 在标注文件里 10262 条全唯一；
  - 但 9802 个 url 对应 10262 条记录，有 117 个 url 挂着多个 img_id（最多 74 条）。
    用 url 匹配会一对多扇出，取回的行张冠李戴。
  - 另有 3 条 url 带 x-signature/x-expires，重新导出时签名会变。
url 只作 img_id 落空时的兜底，一对多的会单独列出等人工确认，不静默取第一条。
"""

import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict

# 本地标注文件独有、原始表里没有的字段（人工标注阶段才产生的）
ANNOTATION_ONLY = ("is_text", "watermark_issue", "ad_issue", "remark", "annotator", "batch")
# 原始表字段名 -> 输出字段名。原始表这两列是线上打分，必须改名，否则会冒充人工标注
ONLINE_RENAME = {"watermark_detection": "online_watermark", "ad_detection": "online_ad"}
HUMAN_FIELDS = ("watermark_detection", "ad_detection")


def norm(v):
    """线上分可能是 "2" / 2.0 / NaN / 越界值，统一成 int 或 None。"""
    if v is None:
        return None
    if isinstance(v, float):
        return None if math.isnan(v) else (int(v) if v.is_integer() else None)
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, str) and v.strip().lstrip("-").isdigit():
        return int(v.strip())
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="image_quality/human_labels_all.jsonl", help="人工标注清单（真值）")
    ap.add_argument(
        "--raw",
        default="/group/40092/howu/ai_or_real_img/dataset/260811/ad_watermark_labels.jsonl",
        help="服务器原始表，其 watermark_detection/ad_detection 两列是线上模型打分",
    )
    ap.add_argument("--out", default="image_quality/raw_rows_matched.jsonl")
    ap.add_argument("--unmatched", default="image_quality/raw_rows_unmatched.jsonl")
    ap.add_argument("--ambiguous", default="image_quality/raw_rows_ambiguous.jsonl")
    ap.add_argument("--no-url-fallback", action="store_true", help="img_id 匹配不上就算了，不用 url 兜底")
    args = ap.parse_args()

    if not os.path.exists(args.raw):
        print(f"找不到原始表: {args.raw}", file=sys.stderr)
        return 1

    # ---- 1. 读人工标注清单，建 img_id / url 两张索引 ----
    want = {}
    with open(args.labels, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                want[r["img_id"]] = r

    url_want = defaultdict(list)
    for r in want.values():
        url_want[r["url"]].append(r["img_id"])

    print(f"人工标注清单 {len(want)} 条（img_id 唯一），涉及 {len(url_want)} 个唯一 url")
    fanout = {u: ids for u, ids in url_want.items() if len(ids) > 1}
    if fanout:
        print(f"  其中 {len(fanout)} 个 url 对应多个 img_id（最多 {max(len(v) for v in fanout.values())} 个）"
              f"——这正是不能拿 url 当主键的原因")

    # ---- 2. 单遍流式扫原始表 ----
    hit_by_id, dup_id, url_candidates = {}, Counter(), defaultdict(list)
    n_raw = 0
    with open(args.raw, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            n_raw += 1
            row = json.loads(line)
            rid = row.get("img_id")
            if rid in want:
                if rid in hit_by_id:
                    dup_id[rid] += 1
                else:
                    hit_by_id[rid] = row
            elif not args.no_url_fallback and row.get("url") in url_want:
                url_candidates[row["url"]].append(row)

    print(f"原始表 {n_raw} 行，按 img_id 命中 {len(hit_by_id)} 条")
    if dup_id:
        print(f"  原始表里有 {len(dup_id)} 个 img_id 出现多次，已取首次出现的那条")

    # ---- 3. url 兜底 ----
    missing = [i for i in want if i not in hit_by_id]
    recovered, ambiguous = {}, {}
    if missing and not args.no_url_fallback:
        for img_id in missing:
            cands = url_candidates.get(want[img_id]["url"], [])
            if len(cands) == 1:
                recovered[img_id] = cands[0]
            elif len(cands) > 1:
                ambiguous[img_id] = cands
        print(f"  img_id 落空 {len(missing)} 条：url 兜底唯一命中 {len(recovered)} 条，"
              f"一对多无法判定 {len(ambiguous)} 条")

    # ---- 4. 合并输出 ----
    agree = {d: 0 for d in HUMAN_FIELDS}
    agree_both = 0
    online_invalid = {d: 0 for d in HUMAN_FIELDS}
    n_out = 0

    with open(args.out, "w", encoding="utf-8") as out:
        for img_id, local in want.items():
            raw = hit_by_id.get(img_id) or recovered.get(img_id)
            if raw is None:
                continue
            n_out += 1
            merged = dict(raw)

            # 原始表的两列是线上打分：改名搬走，别占着人工标注的字段名
            online = {}
            for src, dst in ONLINE_RENAME.items():
                online[dst] = norm(merged.pop(src, None))
                merged[dst] = online[dst]

            # 人工标注以 --labels 为准
            for d in HUMAN_FIELDS:
                merged[d] = local[d]
            for k in ANNOTATION_ONLY:
                if k in local:
                    merged[k] = local[k]

            # img_id 一律以清单为准：图片文件名是 {img_id}.jpg，url 兜底取回的行
            # 其 img_id 可能与清单不同，直接沿用会接不回图片和标注
            merged["_match"] = "img_id" if img_id in hit_by_id else "url"
            if raw.get("img_id") != img_id:
                merged["_raw_img_id"] = raw.get("img_id")
            merged["img_id"] = img_id
            out.write(json.dumps(merged, ensure_ascii=False) + "\n")

            # 线上 vs 人工的一致率（这是信号，不是错误）
            ok = True
            for d, od in ONLINE_RENAME.items():
                if online[od] is None:
                    online_invalid[d] += 1
                if online[od] == local[d]:
                    agree[d] += 1
                else:
                    ok = False
            agree_both += ok

    still_missing = [i for i in want if i not in hit_by_id and i not in recovered]
    if still_missing:
        with open(args.unmatched, "w", encoding="utf-8") as f:
            for i in still_missing:
                f.write(json.dumps(want[i], ensure_ascii=False) + "\n")
    if ambiguous:
        with open(args.ambiguous, "w", encoding="utf-8") as f:
            for i, cands in ambiguous.items():
                f.write(json.dumps({"img_id": i, "local": want[i], "candidates": cands}, ensure_ascii=False) + "\n")

    # ---- 5. 报告 ----
    print("\n" + "=" * 64)
    print(f"取回 {n_out}/{len(want)} 条 -> {args.out}")
    if still_missing:
        print(f"  未取回 {len(still_missing)} 条 -> {args.unmatched}")
    if ambiguous:
        print(f"  其中 url 一对多无法判定的 {len(ambiguous)} 条另见 {args.ambiguous}"
              f"（候选已列出，需人工确认；未写进结果，也计入上面的未取回）")

    print(f"\n输出字段：人工标注在 watermark_detection/ad_detection，"
          f"线上打分在 {'/'.join(ONLINE_RENAME.values())}")
    if n_out:
        print(f"\n线上模型 vs 人工标注的一致率（{n_out} 条，这是线上模型的准确率，不是数据问题）：")
        for d, od in ONLINE_RENAME.items():
            print(f"  {d:<22} {agree[d]}/{n_out} = {agree[d] / n_out * 100:.1f}%"
                  + (f"   线上无效/缺失 {online_invalid[d]} 条" if online_invalid[d] else ""))
        print(f"  {'两维都一致':<20} {agree_both}/{n_out} = {agree_both / n_out * 100:.1f}%")

    extra = sorted({k for r in hit_by_id.values() for k in r} - set(next(iter(want.values()))) - set(ONLINE_RENAME))
    if extra:
        print(f"\n从原始表补回本地没有的字段: {', '.join(extra)}")
    print("\n下一步：把本文件喂给 compare_online.py --online，可在全部验证集样本上做"
          "\"新训模型 vs 线上模型 vs 人工标注\"三方对比（之前用 xlsx 只能覆盖 510 条）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
