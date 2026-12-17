# -*- coding: utf-8 -*-
"""为语音识别页面生成图片：波形、频谱、CER 柱状图。"""
import json
import math
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = r"C:\Windows\Fonts\msyh.ttc"
FONT_B = r"C:\Windows\Fonts\msyhbd.ttc"
AUDIO_DIR = r"C:\Users\29427\Desktop\asr_demo"
OUT_DIR = r"C:\Users\29427\Documents\deepseek-harness\default-workspace\asr_demo"

INK = (30, 40, 55)
MUTED = (110, 120, 135)
GRID = (228, 232, 240)
BLUE = (55, 95, 165)
ORANGE = (200, 110, 40)
RED = (200, 70, 70)


def f(size, bold=False):
    return ImageFont.truetype(FONT_B if bold else FONT, size)


def read_wav(path):
    with wave.open(path, "rb") as w:
        n = w.getnframes()
        sr = w.getframerate()
        ch = w.getnchannels()
        width = w.getsampwidth()
        raw = w.readframes(n)
    dtype = {1: np.int8, 2: np.int16, 4: np.int32}[width]
    data = np.frombuffer(raw, dtype=dtype).astype(np.float32)
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1)
    if width == 1:
        data /= 128.0
    elif width == 2:
        data /= 32768.0
    else:
        data /= 2147483648.0
    return data, sr


# ---------- 波形 ----------
data, sr = read_wav(AUDIO_DIR + r"\test4.wav")
dur = len(data) / sr
W, H = 1100, 420
im = Image.new("RGB", (W, H), (255, 255, 255))
d = ImageDraw.Draw(im)
d.text((40, 24), "一段测试音频的波形", font=f(24, True), fill=INK)
d.text((40, 60), f"四驱小车通过网页遥控，手机连接热点就能操作。  |  {dur:.2f} 秒，{sr} Hz",
       font=f(14), fill=MUTED)

L, T, R, B = 80, 110, 1050, 350
mid = (T + B) / 2
d.line([(L, mid), (R, mid)], fill=(220, 224, 232), width=1)
n = R - L
chunk = len(data) / n
for i in range(n):
    seg = data[int(i * chunk): int((i + 1) * chunk)]
    if len(seg) == 0:
        continue
    hi = float(seg.max())
    lo = float(seg.min())
    d.line([(L + i, mid - hi * (B - T) / 2), (L + i, mid - lo * (B - T) / 2)], fill=BLUE)
d.rectangle([L, T, R, B], outline=(205, 210, 218), width=1)
for sec in range(int(dur) + 1):
    x = L + (R - L) * sec / dur
    d.text((x - 8, B + 8), str(sec), font=f(12), fill=MUTED)
im.save(OUT_DIR + r"\fig_wave.png")


# ---------- 频谱 ----------
def spectrogram(sig, sr, frame=512, hop=128):
    sig = np.append(sig, np.zeros(frame))
    frames = 1 + (len(sig) - frame) // hop
    win = np.hanning(frame)
    spec = np.zeros((frame // 2 + 1, frames), dtype=np.float32)
    for i in range(frames):
        chunk = sig[i * hop: i * hop + frame] * win
        spec[:, i] = np.abs(np.fft.rfft(chunk))
    spec = np.log(spec + 1e-6)
    spec -= spec.min()
    spec /= spec.max()
    return spec


spec = spectrogram(data, sr)
W, H = 1100, 460
im = Image.new("RGB", (W, H), (255, 255, 255))
d = ImageDraw.Draw(im)
d.text((40, 24), "同一段音频的频谱图", font=f(24, True), fill=INK)
d.text((40, 60), "横轴是时间，纵轴是频率（0–11kHz），越亮的格子能量越强",
       font=f(14), fill=MUTED)

L, T, R, B = 80, 110, 1050, 400
h, w = spec.shape
# 只画 0~8000Hz（约前 40% 的频率行）
rows = int(h * 8000 / (sr / 2))
spec_show = spec[:rows][::-1]
rgb = np.zeros((rows, w, 3), dtype=np.uint8)
v = spec_show
# 简单色带：黑 → 蓝 → 黄 → 白
r = np.clip(v * 2.2, 0, 1)
g = np.clip(v * 2.2 - 0.6, 0, 1)
b = np.clip(1 - v * 1.8, 0, 1) * 0.65 + np.clip(v * 2.0 - 0.9, 0, 1)
rgb[:, :, 0] = (r * 255).astype(np.uint8)
rgb[:, :, 1] = (g * 255).astype(np.uint8)
rgb[:, :, 2] = (np.clip(b, 0, 1) * 255).astype(np.uint8)
img = Image.fromarray(rgb).resize((R - L, B - T))
im.paste(img, (L, T))
d.rectangle([L, T, R, B], outline=(200, 205, 212), width=1)
for sec in range(int(dur) + 1):
    x = L + (R - L) * sec / dur
    d.text((x - 8, B + 8), str(sec) + "s", font=f(12), fill=MUTED)
for khz in (2, 4, 6, 8):
    y = B - (B - T) * (khz * 1000 / 8000)
    d.text((L - 44, y - 8), f"{khz}kHz", font=f(11), fill=MUTED)
im.save(OUT_DIR + r"\fig_spec.png")


# ---------- CER 柱状图 ----------
res = json.load(open(AUDIO_DIR + r"\asr_results.json", encoding="utf-8"))["results"]
labels = [f"S{i + 1}" for i in range(len(res))]
raw = [r["raw_cer"] * 100 for r in res]
nor = [r["norm_cer"] * 100 for r in res]

W, H = 1100, 460
im = Image.new("RGB", (W, H), (255, 255, 255))
d = ImageDraw.Draw(im)
d.text((40, 24), "原始字错误率 vs 规范化后", font=f(24, True), fill=INK)
d.text((40, 60), "原始统计把“繁体”和“数字写法”都算成错；转简体和数字归一之后，只剩一处“十七→一七”",
       font=f(13), fill=MUTED)

L, T, R, B = 100, 120, 1020, 380
d.line([(L, B), (R, B)], fill=(200, 205, 212), width=2)
ymax = 50
for gv in range(0, ymax + 1, 10):
    y = B - (B - T) * gv / ymax
    d.line([(L, y), (R, y)], fill=GRID, width=1)
    d.text((L - 34, y - 8), f"{gv}%", font=f(11), fill=MUTED)

group_w = (R - L) / len(labels)
bar_w = 44
for i, (a, b) in enumerate(zip(raw, nor)):
    gx = L + group_w * i + group_w / 2
    for j, (val, color) in enumerate(((a, BLUE), (b, ORANGE))):
        x = gx + (j - 0.5) * (bar_w + 10) - bar_w / 2
        hgt = (B - T) * val / ymax
        d.rectangle([x, B - hgt, x + bar_w, B], fill=color)
        d.text((x + bar_w / 2, B - hgt - 16), f"{val:.0f}", font=f(11), fill=INK, anchor="mm")
    d.text((gx, B + 18), labels[i], font=f(13), fill=INK, anchor="mm")

d.rectangle([760, 110, 800, 126], fill=BLUE)
d.text((810, 108), "原始", font=f(13), fill=INK)
d.rectangle([900, 110, 940, 126], fill=ORANGE)
d.text((950, 108), "规范化", font=f(13), fill=INK)
im.save(OUT_DIR + r"\fig_cer.png")

print("figs done")

