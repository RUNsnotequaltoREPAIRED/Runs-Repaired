# -*- coding: utf-8 -*-
"""等待器：轮询 e_run.log 出现指定标记行后运行 e_analyze.py 并退出（完成即唤醒主会话）。
用法：python -I e_wait_then_analyze.py "<标记子串>" [最长等待分钟=600]"""
import subprocess, sys, time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
LOG = r".\threearm\e_run.log"
marker = sys.argv[1]
max_min = int(sys.argv[2]) if len(sys.argv) > 2 else 600
t0 = time.time()
while True:
    try:
        txt = open(LOG, encoding="utf-8", errors="replace").read()
    except OSError:
        txt = ""
    hit = [l for l in txt.splitlines() if marker in l]
    if hit:
        print("marker reached:", hit[-1], flush=True)
        break
    if "e_run end" in txt[-400:] or "STOP set" in txt[-600:] or "batch stopped" in txt[-600:]:
        print("batch ended/stopped before marker; last lines:\n" + "\n".join(txt.splitlines()[-6:]), flush=True)
        break
    if time.time() - t0 > max_min * 60:
        print("wait timeout; last lines:\n" + "\n".join(txt.splitlines()[-6:]), flush=True)
        break
    time.sleep(30)
r = subprocess.run([r".\.venv\Scripts\python.exe", "-u", r".\threearm\e_analyze.py"],
                   capture_output=True, text=True, encoding="utf-8", errors="replace",
                   creationflags=subprocess.CREATE_NO_WINDOW)
print(r.stdout[-14000:])
print(r.stderr[-1500:])
