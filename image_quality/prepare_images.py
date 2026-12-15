"""下载 human_labels_all.jsonl 中的图片并预缩放到最长边 768px。

在训练服务器上运行：
    python image_quality/prepare_images.py

可断点续跑：已存在的图片会跳过。失败清单写入 download_failed.jsonl。
"""

import argparse
import io
import json
import os
import shutil
import ssl
import sys
import threading
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

from PIL import Image

MAX_EDGE = 768
# 统一质量。不要按 is_text 分开编码：那会让"纯文本图"和 JPEG 压缩痕迹在训练数据里
# 强相关，模型可以靠 DCT 伪影猜出 is_text，而不是真的看图——线上图片质量不可控，这个
# 捷径立刻失效。q95 兼顾文字截图的细笔画（q90 会有振铃伪影）与文件体积。
JPEG_QUALITY = 95
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"

# 数据里有 2400 万像素的图，关掉 decompression bomb 上限。只处理自己数据集里的已知 URL，
# 且下载后立刻缩放到 768px，峰值内存可控。
Image.MAX_IMAGE_PIXELS = None

# 部分国内图床（公众号、淘宝 CDN）证书链不全，开启校验会直接下载失败。
# 这里拉的都是公开图片、不传任何凭据，故关闭校验；如果你的网络环境能正常校验，
# 建议把下面两行删掉改回默认。
_ctx = ssl.create_default_context()
_ctx.check_hostname = False
_ctx.verify_mode = ssl.CERT_NONE

_lock = threading.Lock()
_stat = {"ok": 0, "skip": 0, "fail": 0, "dedup": 0}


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


def process(group: list[dict], out_dir: str, timeout: int, retries: int, quality: int) -> tuple[str, str]:
    """下载一个 url，落盘到该组所有 img_id。返回 (状态, 信息)，状态为 ok / skip / fail。

    10262 条标注只有 9802 个唯一 url。按 url 分组后每组只下载一次，其余 img_id 直接
    复制本地文件——靠并发线程撞缓存是不行的，同 url 的任务会同时开跑谁也没写进缓存。
    """
    row = group[0]
    # 同一 url 下 img_id 也可能重复（标注表里有完全重复的行），去重避免自我复制
    targets = list(dict.fromkeys(os.path.join(out_dir, f"{r['img_id']}.jpg") for r in group))
    if all(os.path.exists(t) and os.path.getsize(t) > 0 for t in targets):
        with _lock:
            _stat["skip"] += len(targets)
        return "skip", targets[0]

    dst = targets[0]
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
    img.save(tmp, "JPEG", quality=quality, optimize=True)
    os.replace(tmp, dst)
    for extra in targets[1:]:  # 同一张图的其余 img_id
        shutil.copyfile(dst, extra)
    with _lock:
        _stat["ok"] += 1
        _stat["dedup"] += len(targets) - 1
    return "ok", dst


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="image_quality/human_labels_all.jsonl")
    ap.add_argument("--out-dir", default="data/image_quality_images")
    ap.add_argument("--failed", default="image_quality/download_failed.jsonl")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--timeout", type=int, default=20)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 条标注，0 表示全量")
    ap.add_argument(
        "--quality",
        type=int,
        default=JPEG_QUALITY,
        help="JPEG 质量，所有图片统一使用。不要按 is_text 区分，否则压缩痕迹会和标签相关",
    )
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.labels, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if args.limit:
        rows = rows[: args.limit]

    groups = defaultdict(list)
    for r in rows:
        groups[r["url"]].append(r)
    tasks = list(groups.values())

    print(
        f"待处理 {len(rows)} 条标注 / {len(tasks)} 个唯一 url -> {args.out_dir}  "
        f"(最长边 {MAX_EDGE}px, q{args.quality}, {args.workers} 并发)"
    )
    t0 = time.time()
    failures = []

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(process, g, args.out_dir, args.timeout, args.retries, args.quality): g for g in tasks
        }
        for i, fut in enumerate(as_completed(futures), 1):
            group = futures[fut]
            try:
                fut.result()
            except Exception as e:  # noqa: BLE001
                with _lock:
                    _stat["fail"] += len(group)
                for r in group:
                    failures.append(
                        {"img_id": r["img_id"], "url": r["url"], "error": f"{type(e).__name__}: {e}"}
                    )

            if i % 200 == 0 or i == len(tasks):
                el = time.time() - t0
                rate = i / el if el else 0
                eta = (len(tasks) - i) / rate if rate else 0
                print(
                    f"  [{i}/{len(tasks)} url] ok={_stat['ok']} skip={_stat['skip']} "
                    f"复用={_stat['dedup']} fail={_stat['fail']} "
                    f"{rate:.1f}/s ETA {eta / 60:.1f}min",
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
