# 图片质量打分模型 — 推理须知

基座 `Qwen/Qwen3.5-0.8B`，全参数 SFT，用于判断图片的【水印】与【广告】情况。

## 必须显式设置的参数

```python
from llamafactory.chat import ChatModel

chat = ChatModel({
    "model_name_or_path": "models/Qwen3.5-0.8B-image-quality",
    "template": "qwen3_5_nothink",   # 必须与训练一致
    "image_max_pixels": 589824,      # 必须与训练一致（最长边 768）
    "infer_backend": "huggingface",
    "trust_remote_code": True,
    "do_sample": False,              # 贪心，保证同一张图结果稳定
    "max_new_tokens": 32,
})
```

**这三处最容易被漏掉：**

| 参数 | 漏掉的后果 |
|---|---|
| `template: qwen3_5_nothink` | 用默认 `qwen3_5` 会激活思考链，模型先吐一段 `<think>` 再出 JSON，输出不再是纯 JSON |
| `image_max_pixels: 589824` | 不设会走模型默认值（通常更大），图像 token 数翻倍、速度和显存都变差；且训练时是 768 分辨率，推理分辨率不一致会掉点 |
| `do_sample: False` | 默认是 `True, temperature=0.95`，同一张图两次跑可能给出不同分数 |

## 输入格式

prompt 用 `image_quality/image_quality_prompts.py` 里的 `SCORE_PROMPT_TEMPLATE`，图片占位符放在最前面：

```python
prompt = SCORE_PROMPT_TEMPLATE.strip()
resp = chat.chat(
    [{"role": "user", "content": "<image>" + prompt}],
    images=["/path/to/image.jpg"],
)[0].response_text
```

## 输出格式

```json
{"watermark_detection": 2, "ad_detection": 1}
```

- `watermark_detection`: 0 明显水印严重影响观感 / 1 较明显 / 2 无水印或不影响 / **3 纯文本图**（独立类别，不是"比 2 更好"）
- `ad_detection`: 0 有联系方式、购买渠道或引流 / 1 有营销风格元素但无购买方式 / 2 无广告

注意 `watermark_detection=3` 表示"图片是纯文本、不适用水印判断"，下游不要把它当分值参与排序或平均。

## 图片来源建议

训练时图片统一转成 JPEG、最长边压到 768px（小于 768 的保持原尺寸）。线上推理若输入原图，行为一致（模型侧会按 `image_max_pixels` 缩放），但**建议保持同样的预缩放**，避免分辨率分布偏移。
