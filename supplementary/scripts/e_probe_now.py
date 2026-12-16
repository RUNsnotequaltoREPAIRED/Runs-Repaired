# -*- coding: utf-8 -*-
r"""e_probe_now.py — 单发轻请求探通道（1213 晚建）：上游是否恢复、回显模型是否仍 glm-5.3。
只发一次 max_tokens=16 的请求（60s 超时、不重试），台账 tag=probe_now（分析脚本不计）。
用法：& .\.venv\Scripts\python.exe -u .\threearm\e_probe_now.py"""
import sys
import time

sys.path.insert(0, r".\threearm")
import e_llm

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
t0 = time.time()
try:
    r = e_llm.call("You are a helpful assistant.", "Reply with the single word OK.", max_tokens=16,
                   thinking="disabled", timeout=60, retries=0, tag="probe_now")
    print(f"OK  model={r['model']} stop={r['stop_reason']} llm_s={r['llm_s']} "
          f"usage={ {k: v for k, v in r['usage'].items() if 'tokens' in k} } text={r['text'][:40]!r}")
except Exception as e:
    print(f"FAIL after {time.time() - t0:.1f}s: {str(e)[:300]}")
    sys.exit(1)
