# -*- coding: utf-8 -*-
"""生成语音识别展示页 index.html。"""
import json
import os
import shutil

AUDIO_DIR = r"C:\Users\29427\Desktop\asr_demo"
SITE = r"C:\Users\29427\Documents\deepseek-harness\default-workspace\asr_demo"
data = json.load(open(os.path.join(AUDIO_DIR, "asr_results.json"), encoding="utf-8"))
summary = data["summary"]
results = data["results"]

rows = []
for i, r in enumerate(results, start=1):
    rows.append(
        f"<tr><td>S{i}</td><td>{r['reference']}</td><td>{r['hypothesis_simplified']}</td>"
        f"<td>{r['duration']:.1f}s</td><td>{r['raw_errors']}/{r['chars']}</td>"
        f"<td>{r['norm_errors']}/{r['chars']}</td></tr>"
    )
table_rows = "\n".join(rows)

html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>语音识别：从声波到文字</title>
<style>
  :root{{
    --ink:#1f2937; --muted:#6b7280; --line:#e5e7eb;
    --accent:#2f5fa8; --bg:#fbfbfa; --card:#ffffff;
  }}
  *{{box-sizing:border-box}}
  body{{margin:0;background:var(--bg);color:var(--ink);
    font-family:"Noto Serif SC","Source Han Serif SC","Songti SC",Georgia,serif;
    line-height:1.85;font-size:17px;}}
  main{{max-width:880px;margin:0 auto;padding:56px 24px 96px}}
  header{{border-bottom:2px solid var(--ink);padding-bottom:28px;margin-bottom:40px}}
  .kicker{{font-family:ui-sans-serif,system-ui,"Microsoft YaHei",sans-serif;
    font-size:13px;letter-spacing:.18em;color:var(--muted);text-transform:uppercase}}
  h1{{font-size:34px;line-height:1.3;margin:14px 0 10px;letter-spacing:.5px}}
  .sub{{color:var(--muted);font-size:15px}}
  h2{{font-size:23px;margin:56px 0 14px;padding-bottom:8px;border-bottom:1px solid var(--line)}}
  h3{{font-size:18px;margin:30px 0 8px}}
  p{{margin:14px 0}}
  .note{{font-size:14.5px;color:var(--muted)}}
  figure{{margin:26px 0 8px;background:var(--card);border:1px solid var(--line);padding:14px}}
  figure img{{width:100%;display:block}}
  figcaption{{font-size:13.5px;color:var(--muted);margin-top:10px}}
  code,pre{{font-family:"Cascadia Mono",Consolas,"Courier New",monospace}}
  code{{background:#f1f3f6;padding:1px 5px;border-radius:3px;font-size:.92em}}
  pre{{background:#1f2430;color:#e6e9ef;padding:18px 20px;overflow:auto;
      font-size:13.5px;line-height:1.7;border-radius:4px}}
  table{{border-collapse:collapse;width:100%;margin:18px 0;font-size:14px;
        font-family:ui-sans-serif,system-ui,"Microsoft YaHei",sans-serif}}
  th,td{{border-bottom:1px solid var(--line);padding:9px 10px;text-align:left;vertical-align:top}}
  th{{color:var(--muted);font-weight:600;font-size:13px}}
  .stats{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:14px;margin:22px 0}}
  .stat{{background:var(--card);border:1px solid var(--line);padding:14px 16px}}
  .stat b{{display:block;font-size:24px;font-family:ui-sans-serif,system-ui,sans-serif}}
  .stat span{{font-size:13px;color:var(--muted)}}
  .pipe{{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:18px 0;
        font-family:ui-sans-serif,system-ui,"Microsoft YaHei",sans-serif;font-size:14px}}
  .pipe div{{background:var(--card);border:1px solid var(--line);padding:8px 12px;border-radius:4px}}
  .pipe span{{color:var(--muted)}}
  audio{{width:100%;margin:10px 0}}
  footer{{margin-top:72px;padding-top:20px;border-top:1px solid var(--line);
         font-size:13.5px;color:var(--muted)}}
  a{{color:var(--accent)}}
</style>
</head>
<body>
<main>

<header>
  <div class="kicker">人工智能通识 · 选题研究 · 语音识别</div>
  <h1>语音识别：从声波到文字</h1>
  <p class="sub">选一个方向，弄明白它怎么从“听到声音”变成“写出文字”，
    再拿自己生成的声音跑一遍。</p>
</header>

<p>人说话时，声波从声带出来，经过口腔、鼻腔被塑形，变成一串起伏的振动。
麦克风把它变成电信号，声卡每秒采样一万六千次，存成一排数字。
语音识别要做的，是从这排数字里，把说过的话还原出来。</p>

<h2>一、声音的数字化</h2>

<p>电脑不认识“声音”，只认识数字。采样就是每隔一小段时间量一次振动的幅度。
常用的采样率是 16 kHz，也就是每秒量 16000 次；量化用的是 16 位整数。</p>

<p>一段话有长短，但模型不能一口吃下几分钟的音频，所以要先“切帧”：
每一帧取 25 毫秒，相邻两帧错开 10 毫秒。切出来的每帧，还要乘一个窗函数，
让两头平滑衰减，避免边界处出现假的频率。</p>

<figure>
  <img src="fig_wave.png" alt="波形">
  <figcaption>图 1　一句话的波形。可以看到说话的时候振幅大，停顿处接近一条线。</figcaption>
</figure>

<h3>为什么要做频谱</h3>

<p>同一句话，大人说和小孩说，音高差很远，但它们的“特征”其实很像。
把每一帧从时间域转成频率域，看能量分布在哪些频率上，再取对数、做一组滤波器，
就得到梅尔频谱（log-mel）——这是现代语音识别最常用的输入特征。</p>

<figure>
  <img src="fig_spec.png" alt="频谱图">
  <figcaption>图 2　同一段话的频谱图。亮的地方是元音（能量集中在低频），
    暗的地方是清辅音或停顿。</figcaption>
</figure>

<p>音频原文件可以在这里听：</p>
<audio controls src="test4.wav"></audio>
<p class="note">S4：四驱小车通过网页遥控，手机连接热点就能操作。（Windows 语音合成生成）</p>

<h2>二、语音识别的三条技术路线</h2>

<p>三十年里，语音识别换过三次主流做法。</p>

<table>
  <tr><th>年代</th><th>方法</th><th>怎么做</th><th>局限</th></tr>
  <tr><td>1980s–2000s</td><td>HMM-GMM</td>
      <td>把语音看成隐马尔可夫过程，用高斯混合模型估计每个状态的特征分布</td>
      <td>需要人工设计特征、对齐音素，数据少时容易崩</td></tr>
  <tr><td>2015 前后</td><td>CTC</td>
      <td>用深度网络直接输出字符序列，中间不切音素，靠 CTC 处理“一个音发多久”</td>
      <td>训练难，需要大量数据，语言模型还得单独接</td></tr>
  <tr><td>2022 之后</td><td>Transformer 编解码</td>
      <td>音频先编码成频谱序列，解码器逐个吐字，训练时海量多语种数据</td>
      <td>模型大、吃算力，长音频要切片</td></tr>
</table>

<p>Whisper 属于第三种。它的输入是 30 秒的 log-mel 频谱，
编码器把声音压成特征，解码器像写句子一样，一个字一个字地生成，
同时给出时间戳。模型在几百小时的多语言数据上训练过，所以能识别几十种语言。</p>

<h2>三、自己跑一遍：五句话的测试</h2>

<p>没有真人录音，就用 Windows 自带的语音合成（Huihui 中文女声）念了五句话，
再交给 faster-whisper 的 <code>small</code> 模型识别。
模型在 CPU 上运行，int8 量化，不需要显卡。</p>

<div class="stats">
  <div class="stat"><b>{summary['total_chars']}</b><span>参考文本总字数</span></div>
  <div class="stat"><b>{summary['raw_cer']*100:.1f}%</b><span>原始字错误率</span></div>
  <div class="stat"><b>{summary['norm_cer']*100:.1f}%</b><span>规范化后字错误率</span></div>
  <div class="stat"><b>5</b><span>测试句数</span></div>
</div>

<table>
  <tr><th>编号</th><th>我说的话（参考）</th><th>模型输出（简体后）</th><th>时长</th><th>原始错误</th><th>规范化后</th></tr>
{table_rows}
</table>

<figure>
  <img src="fig_cer.png" alt="CER 对比">
  <figcaption>图 3　逐句的字错误率。S1 是繁简差异，S5 是数字写法差异。</figcaption>
</figure>

<h2>四、三个发现</h2>

<h3>1. 模型输出繁体</h3>

<p>第一句识别结果是“今天天氣不錯，我們下午去圖書館”。五句里只有这一句是繁体，
其他四句是简体。原因是训练语料里繁体中文占比不低，模型没有“简体优先”的概念。
按字面比对，14 个字错了 6 个；用繁简转换统一之后，错误率归零。</p>

<h3>2. 数字会被“归一化”</h3>

<p>第五句参考文本是“二零二六年十二月十七日”，模型输出“2026年12月17日”。
数字本身没听错，而是模型自动把口语数字写成了阿拉伯数字。
把数字转回汉字时，“17”会变成“一七”，不是“十七”，于是剩下 2 个错误——
这属于文本规范化问题，不是识别错了。</p>

<h3>3. 空白和标点</h3>

<p>模型输出的标点是半角逗号，参考文本是全角；计算错误率前要去掉标点和空格。
另外 Whisper 每个词会带时间戳，长音频可以据此切句，这也是它做字幕的基础。</p>

<h2>五、和我做的小车有什么关系</h2>

<p>小车最后接的是 ASRPRO 离线语音模块，和 Whisper 是两种完全不同的方案：</p>

<table>
  <tr><th></th><th>ASRPRO（离线关键词）</th><th>Whisper（本地大模型）</th></tr>
  <tr><td>识别什么</td><td>预先约定的几十个词</td><td>自由说的话</td></tr>
  <tr><td>模型大小</td><td>几 KB 的声学模型 + 命令词表</td><td>small 约 460 MB</td></tr>
  <tr><td>跑在哪</td><td>模块自带的单片机</td><td>电脑 / 树莓派</td></tr>
  <tr><td>延迟</td><td>几十毫秒</td><td>几百毫秒到几秒</td></tr>
  <tr><td>离线</td><td>是</td><td>是（模型在本地）</td></tr>
</table>

<p>做小车时，指令只有“前进、后退、左转、右转、停”五个词，
用 ASRPRO 刚刚好，便宜、快、不联网。如果是“帮我把桌上的书拿过来”这种话，
就需要 Whisper 这种能听懂整句的模型，再把识别出的文字交给规则或大模型去理解。
两类模型各有位置。</p>

<h2>六、复现</h2>

<pre># 1. 生成测试音频（Windows PowerShell + 系统语音合成）
powershell -File gen_asr_audio.ps1

# 2. 识别并算字错误率（需要 faster-whisper、zhconv）
python transcribe.py

# 3. 画图
python make_asr_figs.py</pre>

<p>核心代码不到二十行：</p>

<pre>from faster_whisper import WhisperModel

model = WhisperModel("faster-whisper-small", device="cpu", compute_type="int8")
segments, info = model.transcribe("test2.wav", language="zh", beam_size=5)
for s in segments:
    print(s.start, s.end, s.text)</pre>

<p>字错误率（CER）的算法：把参考文本和识别结果都去掉标点，
逐字比较，统计“插入、删除、替换”最少需要几次操作，再除以参考字数。</p>

<h2>七、一句话总结</h2>

<p>语音识别不是“听音写字”，而是把声音切成帧、变成频谱、交给模型预测字符序列。
模型越通用，越需要在后处理上较真：简体、数字、标点，都会让“看起来错误率很高”
的结果其实是对的。</p>

<footer>
  人工智能通识 · 选题研究 · 语音识别<br>
  音频由 Windows 语音合成生成，模型为 faster-whisper small（int8，CPU），
  数据与脚本见同目录：<code>asr_results.json</code>、<code>transcribe.py</code>、<code>make_asr_figs.py</code>。
</footer>

</main>
</body>
</html>
"""

out = os.path.join(SITE, "index.html")
with open(out, "w", encoding="utf-8") as f:
    f.write(html)

# 拷贝音频
for name in ("test2.wav", "test4.wav"):
    src = os.path.join(AUDIO_DIR, name)
    if os.path.exists(src):
        shutil.copy(src, os.path.join(SITE, name))

# 拷贝结果
shutil.copy(os.path.join(AUDIO_DIR, "asr_results.json"), os.path.join(SITE, "asr_results.json"))
print("site written", out, len(html))
