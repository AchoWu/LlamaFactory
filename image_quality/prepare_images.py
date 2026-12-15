"""下载 human_labels_all.jsonl 中的图片并预缩放到最长边 768px。

在训练服务器上运行：
    python image_quality/prepare_images.py

可断点续跑：已存在的图片会跳过。失败清单写入 download_failed.jsonl。
"""

import argparse
import io
import json
import os
import ssl
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

from PIL import Image

MAX_EDGE = 768
JPEG_QUALITY = 90
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"

Image.MAX_IMAGE_PIXELS = None  # 数据里有 2400 万像素的图，关掉 decompression bomb 警告

_ctx = ssl.create_default_context()
_ctx.check_hostname = False
_ctx.verify_mode = ssl.CERT_NONE

_lock = threading.Lock()
_stat = {"ok": 0, "skip": 0, "fail": 0}


def fetch(url: str, timeout: int, retries: int) -> bytes:
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            return urllib.request.urlopen(req, timeout=timeout, context=_ctx).read()
        except Exception as e:  # noqa: BLE001
            last = e
            if attempt < retries - 1:
                time.sleep(1.5 * (attempt + 1))
    raise last


def process(row: dict, out_dir: str, timeout: int, retries: int) -> tuple[str, str]:
    """返回 (状态, 信息)。状态为 ok / skip / fail。"""
    img_id = row["img_id"]
    dst = os.path.join(out_dir, f"{img_id}.jpg")
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return "skip", dst

    raw = fetch(row["url"], timeout, retries)
    img = Image.open(io.BytesIO(raw))
    img.load()

    # 统一转 RGB：数据里有 webp / png(带透明通道) / 偶发 CMYK
    if img.mode in ("RGBA", "LA", "P"):
        bg = Image.new("RGB", img.size, (255, 255, 255))
        rgba = img.convert("RGBA")
        bg.paste(rgba, mask=rgba.split()[-1])
        img = bg
    elif img.mode != "RGB":
        img = img.convert("RGB")

    # 最长边超过 768 才缩放，小图原样保留
    if max(img.size) > MAX_EDGE:
        img.thumbnail((MAX_EDGE, MAX_EDGE), Image.LANCZOS)

    tmp = dst + ".tmp"
    img.save(tmp, "JPEG", quality=JPEG_QUALITY, optimize=True)
    os.replace(tmp, dst)
    return "ok", dst


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="image_quality/human_labels_all.jsonl")
    ap.add_argument("--out-dir", default="data/image_quality_images")
    ap.add_argument("--failed", default="image_quality/download_failed.jsonl")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--timeout", type=int, default=20)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 条，0 表示全量")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.labels, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if args.limit:
        rows = rows[: args.limit]

    print(f"待处理 {len(rows)} 条 -> {args.out_dir}  (最长边 {MAX_EDGE}px, {args.workers} 并发)")
    t0 = time.time()
    failures = []

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(process, r, args.out_dir, args.timeout, args.retries): r for r in rows}
        for i, fut in enumerate(as_completed(futures), 1):
            row = futures[fut]
            try:
                status, _ = fut.result()
                with _lock:
                    _stat[status] += 1
            except Exception as e:  # noqa: BLE001
                with _lock:
                    _stat["fail"] += 1
                failures.append({"img_id": row["img_id"], "url": row["url"], "error": f"{type(e).__name__}: {e}"})

            if i % 200 == 0 or i == len(rows):
                el = time.time() - t0
                rate = i / el if el else 0
                eta = (len(rows) - i) / rate if rate else 0
                print(
                    f"  [{i}/{len(rows)}] ok={_stat['ok']} skip={_stat['skip']} fail={_stat['fail']} "
                    f"{rate:.1f}/s ETA {eta/60:.1f}min",
                    flush=True,
                )

    if failures:
        with open(args.failed, "w", encoding="utf-8") as f:
            for item in failures:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"\n{len(failures)} 条失败，清单见 {args.failed}（重跑本脚本会自动重试这些）")

    total_mb = sum(
        os.path.getsize(os.path.join(args.out_dir, n)) for n in os.listdir(args.out_dir) if n.endswith(".jpg")
    ) / 1024**2
    print(f"\n完成：ok={_stat['ok']} skip={_stat['skip']} fail={_stat['fail']}  "
          f"耗时 {(time.time()-t0)/60:.1f}min  目录大小 {total_mb:.0f}MB")
    return 1 if _stat["fail"] and not _stat["ok"] else 0


if __name__ == "__main__":
    sys.exit(main())
