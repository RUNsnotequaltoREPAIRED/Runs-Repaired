# -*- coding: utf-8 -*-
"""a6d_muffin_customobj_ladder.py — 39 个 wrapper-only 官方 h5 的 custom_objects 恢复阶梯（待办②）。

对 a6c 里 "wrapper-nested legacy config"（只含包装层、不含被删层类）的源端有效失败模型，
把全部 keras.layers 标准层类当 custom_objects 传入后重新加载+前向：
  - 若全部恢复 → 论文可写 "supplying the standard layer classes as custom objects recovers all N"
    （此前只手工验过 3 个）。
隔离：单工作进程逐模型处理、每模型落一行心跳；内存帽沿用 Job Object（14G）。
互斥：跑前检查 audit\HEAVY_JOB.lock。
产物：audit\out\a6d_muffin_customobj_ladder.json
"""
import ctypes
import json
import os
import subprocess
import sys
import time
from collections import Counter
from ctypes import wintypes

OUT_DIR = r"audit\out"
WORKER = r"audit\scripts\a6d_worker.py"
PY = r".venv\Scripts\python.exe"
LOCK = r"audit\HEAVY_JOB.lock"
OUT = os.path.join(OUT_DIR, "a6d_muffin_customobj_ladder.json")
STALE_SEC = 300

census = json.load(open(os.path.join(OUT_DIR, "a6c_muffin_census.json"), encoding="utf-8"))
items = [d for d in census["detail"] if d["big"] == "wrapper-nested legacy config"]
print("[a6d] wrapper-only source-valid failing:", len(items), flush=True)

if os.path.exists(OUT):
    print("[a6d] 已有产物，先删再跑", flush=True)
    sys.exit(3)
if os.path.exists(LOCK):
    print("[a6d] HEAVY_JOB.lock 存在（另一窗口在跑重活），退出：", open(LOCK, encoding="utf-8").read(), flush=True)
    sys.exit(3)
with open(LOCK, "w", encoding="utf-8") as f:
    f.write("paper-1 window / a6d_muffin_customobj_ladder.py / started %s\n" % time.strftime("%Y-%m-%d %H:%M:%S"))

# ---- Job Object（与 a6b 同款）----
JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
JobObjectExtendedLimitInformation = 9


class IO_COUNTERS(ctypes.Structure):
    _fields_ = [(n, ctypes.c_ulonglong) for n in (
        "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
        "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]


class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong),
                ("PerJobUserTimeLimit", ctypes.c_longlong),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.POINTER(wintypes.ULONG)),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD)]


class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t)]


def make_job(cap_bytes):
    k32 = ctypes.windll.kernel32
    job = k32.CreateJobObjectW(None, None)
    info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_PROCESS_MEMORY
    info.ProcessMemoryLimit = cap_bytes
    k32.SetInformationJobObject(job, JobObjectExtendedLimitInformation,
                                ctypes.byref(info), ctypes.sizeof(info))
    return job


k32 = ctypes.windll.kernel32
part = os.path.join(OUT_DIR, "a6d_part.json")
wlog = os.path.join(OUT_DIR, "a6d_wlog.txt")
try:
    if os.path.exists(part):
        os.remove(part)
    job = make_job(int(14 * 1024 ** 3))
    with open(wlog, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen([PY, "-I", "-u", WORKER,
                                 json.dumps([d["ds"] + "|" + d["id"] for d in items]), part],
                                stdout=lf, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, creationflags=0x08000000)
    k32.AssignProcessToJobObject(job, int(proc._handle))
    killed = False
    last_beat = time.time()
    while proc.poll() is None:
        time.sleep(3)
        mt = os.path.getmtime(part) if os.path.exists(part) else None
        if mt is not None and mt > last_beat:
            last_beat = mt
        elif time.time() - last_beat > STALE_SEC:
            proc.kill()
            killed = True
            break
    k32.CloseHandle(job)
    got = json.load(open(part, encoding="utf-8")) if os.path.exists(part) else []
    json.dump({"n_items": len(items), "killed": killed, "rc": proc.returncode,
               "entries": got, "summary": dict(Counter("%s@%s" % (e.get("state"), e.get("stage")) for e in got))},
              open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("[a6d] DONE rc=%s killed=%s %s" % (proc.returncode, killed,
          dict(Counter("%s@%s" % (e.get("state"), e.get("stage")) for e in got))), flush=True)
finally:
    try:
        os.remove(LOCK)
    except OSError:
        pass
