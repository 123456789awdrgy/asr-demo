# -*- coding: utf-8 -*-
"""用 faster-whisper small 识别 5 段中文测试音频，算字错误率。
同时用 zhconv 转简体、数字转汉字，再算一次“规范化后”的错误率。
"""
import json
import os
import re

from faster_whisper import WhisperModel
from zhconv import convert

MODEL_DIR = r"C:\Users\29427\.dsh\bili-humanism\media-runtime\faster-whisper-small"
AUDIO_DIR = r"C:\Users\29427\Desktop\asr_demo"

REFERENCE = {
    "test1.wav": "今天天气不错，我们下午去图书馆。",
    "test2.wav": "请把小车向前开两米，然后左转。",
    "test3.wav": "语音识别的准确率受到噪声和口音的影响。",
    "test4.wav": "四驱小车通过网页遥控，手机连接热点就能操作。",
    "test5.wav": "二零二六年十二月十七日，气温零下三度。",
}

CN_DIGITS = "零一二三四五六七八九"


def norm(text, simplify=True):
    if simplify:
        text = convert(text, "zh-cn")
    text = re.sub(r"[，。、,.!?！？\s]", "", text)
    text = "".join(CN_DIGITS[int(c)] if c.isdigit() else c for c in text)
    return text


def edit_distance(a, b):
    dp = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        for j, y in enumerate(b, 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (x != y))
            prev = cur
    return dp[-1]


model = WhisperModel(MODEL_DIR, device="cpu", compute_type="int8")

results = []
for name in sorted(REFERENCE):
    path = os.path.join(AUDIO_DIR, name)
    segments, info = model.transcribe(path, language="zh", beam_size=5)
    segs = []
    text = ""
    for s in segments:
        segs.append({"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()})
        text += s.text.strip()

    ref_n = norm(REFERENCE[name])
    hyp_raw = norm(text, simplify=False)
    hyp_n = norm(text)
    raw_err = edit_distance(ref_n, hyp_raw)
    norm_err = edit_distance(ref_n, hyp_n)
    item = {
        "file": name,
        "reference": REFERENCE[name],
        "hypothesis": text,
        "hypothesis_simplified": convert(text, "zh-cn"),
        "duration": round(info.duration, 2),
        "language_probability": round(info.language_probability, 3),
        "segments": segs,
        "raw_errors": raw_err,
        "norm_errors": norm_err,
        "chars": len(ref_n),
        "raw_cer": round(raw_err / len(ref_n), 3),
        "norm_cer": round(norm_err / len(ref_n), 3),
    }
    results.append(item)
    print(name, "|", text, "| raw", f"{raw_err}/{len(ref_n)}", "| norm", f"{norm_err}/{len(ref_n)}")

summary = {
    "model": "faster-whisper small (int8, CPU)",
    "language": "zh",
    "total_chars": sum(r["chars"] for r in results),
    "total_raw_errors": sum(r["raw_errors"] for r in results),
    "total_norm_errors": sum(r["norm_errors"] for r in results),
}
summary["raw_cer"] = round(summary["total_raw_errors"] / summary["total_chars"], 3)
summary["norm_cer"] = round(summary["total_norm_errors"] / summary["total_chars"], 3)
print("overall raw CER", summary["raw_cer"], "norm CER", summary["norm_cer"])

out = os.path.join(AUDIO_DIR, "asr_results.json")
with open(out, "w", encoding="utf-8") as f:
    json.dump({"summary": summary, "results": results}, f, ensure_ascii=False, indent=2)
print("saved", out)
