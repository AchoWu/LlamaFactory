"""把人工标注、线上模型打分、新训模型预测三份结果合并导出为 jsonl + xlsx。

    python image_quality/export_three_way.py

默认只导出验证集那 975 条——只有这些图三方都有结果，能直接比对。
加 --all 则导出全部 10262 条有人工标注的图，其中非验证集样本新模型列为空
（那些图在训练集里，拿新模型去跑会因为见过而虚高，不能和线上分同台比较）。

三份结果的字段前缀分开：人工 human_*、线上 online_*、新模型 model_*。
不要合并成同名列——之前就是因为原始表的 watermark_detection 顶着人工标注的
字段名，差点把线上分当成真值用。
"""

import argparse
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_RUN = os.path.join(ROOT, "llamafactory_runs", "qwen3.5-0.8b_full_20261217_1146")

DIMS = (("watermark", "watermark_detection"), ("ad", "ad_detection"))

# (输出字段, Excel 表头)。顺序即列序。
COLUMNS = [
    ("img_id", "图片ID"),
    ("in_val", "是否验证集"),
    ("human_watermark", "人工_水印"),
    ("online_watermark", "线上_水印"),
    ("model_watermark", "新模型_水印"),
    ("watermark_online_ok", "线上水印对错"),
    ("watermark_model_ok", "新模型水印对错"),
    ("human_ad", "人工_广告"),
    ("online_ad", "线上_广告"),
    ("model_ad", "新模型_广告"),
    ("ad_online_ok", "线上广告对错"),
    ("ad_model_ok", "新模型广告对错"),
    ("verdict", "胜负"),
    ("is_text", "纯文本图"),
    ("watermark_issue", "人工_水印说明"),
    ("ad_issue", "人工_广告说明"),
    ("remark", "人工_备注"),
    ("annotator", "标注人"),
    ("batch", "标注批次"),
    ("title", "标题"),
    ("site_name", "站点"),
    ("url", "图片URL"),
    ("proxy_url", "内网URL"),
    ("page_url", "页面URL"),
    ("width", "宽"),
    ("height", "高"),
    ("model_raw", "新模型原始输出"),
]

EXCEL_CELL_LIMIT = 32767


def norm(v):
    if v is None:
        return None
    if isinstance(v, bool):
        return None
    if isinstance(v, float):
        return int(v) if float(v).is_integer() else None
    if isinstance(v, int):
        return v
    if isinstance(v, str) and v.strip().lstrip("-").isdigit():
        return int(v.strip())
    return None


def ok_flag(gold, pred, evaluated: bool):
    """对 / 错 / 无效 / 空。

    evaluated=False（该样本压根没跑过这个模型）才留空；跑了但没给出有效分值的记
    "无效"，并在统计里计为错——无效输出静默跳过会把那一方的准确率抬高。
    """
    if not evaluated:
        return ""
    if pred is None:
        return "无效"
    return "对" if pred == gold else "错"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(HERE, "raw_rows_matched.jsonl"),
                    help="extract_raw_rows.py 的产出：人工标注 + 线上打分")
    ap.add_argument("--eval", default=os.path.join(DEFAULT_RUN, "eval_results.jsonl"),
                    help="新训模型在验证集上的逐条预测")
    ap.add_argument("--out-jsonl", default=os.path.join(DEFAULT_RUN, "three_way_results.jsonl"))
    ap.add_argument("--out-xlsx", default=os.path.join(DEFAULT_RUN, "three_way_results.xlsx"))
    ap.add_argument("--all", action="store_true",
                    help="导出全部有人工标注的图（非验证集样本新模型列为空），默认只导验证集")
    args = ap.parse_args()

    # ---- 读三份结果 ----
    raw = {}
    with open(args.raw, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                raw[r["img_id"]] = r

    model = {}
    with open(args.eval, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            e = json.loads(line)
            img_id = os.path.basename(e["image"]).rsplit(".", 1)[0]
            model[img_id] = e

    print(f"人工标注+线上打分 {len(raw)} 条，新模型预测 {len(model)} 条")

    missing = [i for i in model if i not in raw]
    if missing:
        print(f"[!] {len(missing)} 条新模型预测在原始表里找不到，已跳过: {missing[:3]}", file=sys.stderr)

    ids = sorted(raw) if args.all else sorted(i for i in model if i in raw)
    print(f"本次导出 {len(ids)} 条" + ("（全量）" if args.all else "（仅验证集，三方齐全）"))

    # ---- 逐行组装 ----
    rows = []
    for img_id in ids:
        r = raw[img_id]
        m = model.get(img_id)
        pred = (m or {}).get("pred") or {}

        in_val = img_id in model
        row = {"img_id": img_id, "in_val": "是" if in_val else "否"}
        verdicts = []
        for short, full in DIMS:
            gold = norm(r.get(full))
            on = norm(r.get(f"online_{short}"))
            mo = norm(pred.get(full)) if pred else None
            row[f"human_{short}"] = gold
            row[f"online_{short}"] = on
            row[f"model_{short}"] = mo
            # 线上对全部图片都出过分；新模型只跑了验证集
            row[f"{short}_online_ok"] = ok_flag(gold, on, evaluated=True)
            row[f"{short}_model_ok"] = ok_flag(gold, mo, evaluated=in_val)
            if in_val:
                # on/mo 为 None（无效输出）一律算错，不跳过——跳过会抬高那一方
                a, b = mo is not None and mo == gold, on is not None and on == gold
                verdicts.append("都对" if a and b else "仅新模型对" if a else "仅线上对" if b else "都错")

        row["verdict"] = " / ".join(f"{s}:{v}" for (s, _), v in zip(DIMS, verdicts)) if verdicts else ""
        for k in ("is_text", "watermark_issue", "ad_issue", "remark", "annotator", "batch",
                  "title", "site_name", "url", "proxy_url", "page_url", "width", "height"):
            row[k] = r.get(k)
        row["model_raw"] = (m or {}).get("raw", "")
        rows.append(row)

    # ---- jsonl ----
    with open(args.out_jsonl, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"\n写出 {len(rows)} 条 -> {args.out_jsonl}")

    # ---- xlsx ----
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    ws = wb.active
    ws.title = "三方对比"

    head_fill = PatternFill("solid", fgColor="4F6228")
    head_font = Font(color="FFFFFF", bold=True)
    ws.append([label for _, label in COLUMNS])
    for c in range(1, len(COLUMNS) + 1):
        cell = ws.cell(row=1, column=c)
        cell.fill, cell.font = head_fill, head_font
        cell.alignment = Alignment(horizontal="center", vertical="center")

    wrong_fill = PatternFill("solid", fgColor="FFC7CE")  # 错 → 浅红
    right_fill = PatternFill("solid", fgColor="C6EFCE")  # 对 → 浅绿
    flag_cols = {i + 1 for i, (k, _) in enumerate(COLUMNS) if k.endswith("_ok")}

    for row in rows:
        vals = []
        for key, _ in COLUMNS:
            v = row.get(key)
            if isinstance(v, str) and len(v) > EXCEL_CELL_LIMIT:
                v = v[: EXCEL_CELL_LIMIT - 3] + "..."  # 极长标题会让 Excel 拒绝写入
            vals.append(v)
        ws.append(vals)
        n = ws.max_row
        for c in flag_cols:
            cell = ws.cell(row=n, column=c)
            if cell.value == "错":
                cell.fill = wrong_fill
            elif cell.value == "对":
                cell.fill = right_fill

    widths = {"图片ID": 38, "标题": 50, "图片URL": 46, "内网URL": 40, "页面URL": 46,
              "人工_水印说明": 34, "人工_广告说明": 34, "人工_备注": 20,
              "新模型原始输出": 36, "胜负": 30}
    for i, (_, label) in enumerate(COLUMNS, 1):
        ws.column_dimensions[get_column_letter(i)].width = widths.get(label, 13)
    ws.freeze_panes = "C2"  # 锁住表头和图片ID列
    ws.auto_filter.ref = f"A1:{get_column_letter(len(COLUMNS))}{ws.max_row}"

    # ---- 汇总页 ----
    s = wb.create_sheet("汇总")
    s.append(["指标", "watermark", "ad"])
    for c in range(1, 4):
        s.cell(row=1, column=c).fill = head_fill
        s.cell(row=1, column=c).font = head_font

    scored = [r for r in rows if r["in_val"] == "是"]
    n = len(scored)
    s.append(["参与统计的样本数", n, n])
    if n:
        for label, key in (("人工标注多数类基线(%)", None),
                           ("线上模型准确率(%)", "online"),
                           ("新模型准确率(%)", "model")):
            vals = []
            for short, _ in DIMS:
                if key is None:
                    c = Counter(r[f"human_{short}"] for r in scored)
                    vals.append(round(max(c.values()) / n * 100, 1))
                else:
                    ok = sum(1 for r in scored if r[f"{short}_{key}_ok"] == "对")
                    vals.append(round(ok / n * 100, 1))
            s.append([label] + vals)
        s.append(["线上无效输出(计为错)"] + [sum(1 for r in scored if r[f"{short}_online_ok"] == "无效")
                                        for short, _ in DIMS])
        s.append(["新模型无效输出(计为错)"] + [sum(1 for r in scored if r[f"{short}_model_ok"] == "无效")
                                         for short, _ in DIMS])
        tally = {}
        for label in ("都对", "仅新模型对", "仅线上对", "都错"):
            tally[label] = [sum(1 for r in scored if f"{short}:{label}" in r["verdict"]) for short, _ in DIMS]
            s.append([label] + tally[label])
        # 自检：四类必须覆盖全部样本，否则就是有样本被静默丢掉了
        for i, (short, _) in enumerate(DIMS):
            total = sum(tally[k][i] for k in tally)
            if total != n:
                print(f"[!] {short} 胜负四类加总 {total} != 样本数 {n}，有样本被漏掉", file=sys.stderr)
        s.append(["胜负四类加总(应等于样本数)"] + [sum(tally[k][i] for k in tally) for i in range(len(DIMS))])
    s.column_dimensions["A"].width = 26
    s.column_dimensions["B"].width = 13
    s.column_dimensions["C"].width = 13
    s.append([])
    s.append(["说明：人工标注为真值；线上=线上模型打分；新模型=本次微调模型"])
    s.append(["对错列仅在有预测时判定，空白表示该样本没跑新模型（非验证集）"])

    wb.save(args.out_xlsx)
    print(f"写出 Excel -> {args.out_xlsx}  （{ws.max_row - 1} 行 × {len(COLUMNS)} 列，含汇总页）")

    if scored:
        print(f"\n验证集 {len(scored)} 条上的准确率：")
        for short, _ in DIMS:
            mo = sum(1 for r in scored if r[f"{short}_model_ok"] == "对") / len(scored) * 100
            on = sum(1 for r in scored if r[f"{short}_online_ok"] == "对") / len(scored) * 100
            print(f"  {short:<10} 新模型 {mo:5.1f}%   线上 {on:5.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
