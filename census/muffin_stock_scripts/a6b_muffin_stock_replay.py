# -*- coding: utf-8 -*-
r"""A-E6b: Muffin 官方 h5 回放 —— stock 管线自己序列化的 models\tensorflow.h5 放到目标环境（Keras 3.9 / TF 2.19，
.\.venv）加载 + 前向。不经过任何自写转换器，与 the published baseline 无关。

用法:
    & .\.venv\Scripts\python.exe -u .\audit\scripts\a6b_muffin_stock_replay.py            # 源端有效集（179）
    & .\.venv\Scripts\python.exe -u .\audit\scripts\a6b_muffin_stock_replay.py all_h5       # 凡有官方 h5 的（232）
输入:  .\audit\out\a6_muffin_stock_inventory.json（a6a 的盘点）
产出:  .\audit\out\a6b_muffin_stock_replay.json（可断点续跑）；工作目录 audit\out\a6b_work\
隔离:  Job Object 内存帽 14G + 批内心跳超时（STALE_SEC 无新结果即杀）；被杀/硬死的项单独标记，其后各项换新进程续跑。
互斥:  跑前检查/写入 .\audit\HEAVY_JOB.lock（跨窗口一次只开一个 TF 重进程），跑完删除。
"""
import ctypes
import json
import os
import subprocess
import sys
import time
from ctypes import wintypes

INV = r".\audit\out\a6_muffin_stock_inventory.json"
OUT = r".\audit\out\a6b_muffin_stock_replay.json"
WORKDIR = r".\audit\out\a6b_work"
WORKER = r".\audit\scripts\a6b_worker.py"
PY = r".\.venv\Scripts\python.exe"
LOCK = r".\audit\HEAVY_JOB.lock"
CAP_GB = 14
BATCH = 12
STALE_SEC = 300

JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
JobObjectExtendedLimitInformation = 9


class IO_COUNTERS(ctypes.Structure):
    _fields_ = [(n, ctypes.c_ulonglong) for n in (
        "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
        "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]


class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_longlong),
        ("PerJobUserTimeLimit", ctypes.c_longlong),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.POINTER(wintypes.ULONG)),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


def make_job(cap_bytes):
    k32 = ctypes.windll.kernel32
    job = k32.CreateJobObjectW(None, None)
    info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_PROCESS_MEMORY
    info.ProcessMemoryLimit = cap_bytes
    k32.SetInformationJobObject(job, JobObjectExtendedLimitInformation,
                                ctypes.byref(info), ctypes.sizeof(info))
    return job


def load_part(path):
    if not os.path.exists(path):
        return []
    try:
        return json.load(open(path, encoding="utf-8"))
    except Exception:
        return []


def save(entries, scope):
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump({"scope": scope, "entries": entries}, f, ensure_ascii=False, indent=0)


def main():
    scope = sys.argv[1] if len(sys.argv) > 1 else "src_ok"
    rows = json.load(open(INV, encoding="utf-8"))["rows"]
    if scope == "all_h5":
        items = [r for r in rows if r["h5"]["tensorflow"]]
    else:
        items = [r for r in rows if r["src_ok"]]
    os.makedirs(WORKDIR, exist_ok=True)
    entries, done = [], set()
    if os.path.exists(OUT):
        prev = json.load(open(OUT, encoding="utf-8"))
        if prev.get("scope") == scope:
            entries = prev["entries"]
            done = {e["dir"] for e in entries}
    todo = [{k: r[k] for k in ("ds", "id", "dir", "src_ok")} for r in items if r["dir"] not in done]
    print("[a6b] scope=%s items=%d todo=%d (resume %d)" % (scope, len(items), len(todo), len(done)), flush=True)
    if not todo:
        return
    if os.path.exists(LOCK):
        print("[a6b] HEAVY_JOB.lock 已存在，另一个窗口在跑重活，退出:", open(LOCK, encoding="utf-8").read(), flush=True)
        sys.exit(3)
    with open(LOCK, "w", encoding="utf-8") as f:
        f.write("paper-1 window / a6b_muffin_stock_replay.py / started %s\n" % time.strftime("%Y-%m-%d %H:%M:%S"))
    k32 = ctypes.windll.kernel32
    t_all = time.time()
    first = True
    try:
        i = 0
        while i < len(todo):
            chunk = todo[i:i + BATCH]
            tag = "%s_%03d" % (scope, i // BATCH)
            batch_path = os.path.join(WORKDIR, "batch_%s.json" % tag)
            part_path = os.path.join(WORKDIR, "part_%s.json" % tag)
            wlog = os.path.join(WORKDIR, "wlog_%s.txt" % tag)
            with open(batch_path, "w", encoding="utf-8") as f:
                json.dump(chunk, f, ensure_ascii=False)
            job = make_job(int(CAP_GB * 1024 ** 3))
            with open(wlog, "w", encoding="utf-8") as lf:
                proc = subprocess.Popen([PY, "-I", "-u", WORKER, batch_path, part_path],
                                        stdout=lf, stderr=subprocess.STDOUT,
                                        stdin=subprocess.DEVNULL, creationflags=0x08000000)
            k32.AssignProcessToJobObject(job, int(proc._handle))
            killed = False
            last_beat = time.time()
            while proc.poll() is None:
                time.sleep(3)
                mt = os.path.getmtime(part_path) if os.path.exists(part_path) else None
                if mt is not None and mt > last_beat:
                    last_beat = mt
                elif time.time() - last_beat > STALE_SEC:
                    proc.kill()
                    killed = True
                    break
            k32.CloseHandle(job)
            got = load_part(part_path)
            entries.extend(got)
            got_dirs = {g["dir"] for g in got}
            save(entries, scope)
            print("[a6b] %s: got %d/%d rc=%s%s  (%.0fs elapsed)" % (
                tag, len(got), len(chunk), proc.returncode, " KILLED(stale)" if killed else "",
                time.time() - t_all), flush=True)
            missing = [c for c in chunk if c["dir"] not in got_dirs]
            if missing:
                tail = ""
                if os.path.exists(wlog):
                    tail = open(wlog, encoding="utf-8", errors="replace").read()[-500:]
                c0 = missing[0]
                entries.append(dict(c0, state="killed" if killed else "worker_died", stage=None,
                                    rc=proc.returncode, tail=tail))
                save(entries, scope)
                print("[a6b]   %s -> %s rc=%s tail=%r" % (c0["ds"] + "_" + c0["id"],
                      "killed" if killed else "worker_died", proc.returncode, tail[-200:]), flush=True)
                if first and not got and not killed:
                    print("[a6b] 首批零产出且非超时（疑似导入失败），中止", flush=True)
                    break
            # 下一个工作进程从"首个缺失项之后"开始；其余缺失项换新进程重试
            i += len(chunk) - len(missing) + (1 if missing else 0)
            first = False
    finally:
        try:
            os.remove(LOCK)
        except OSError:
            pass
    from collections import Counter
    print("[a6b] DONE in %.0fs" % (time.time() - t_all), flush=True)
    print("[a6b] state x stage:", dict(Counter("%s@%s" % (e.get("state"), e.get("stage")) for e in entries)), flush=True)


if __name__ == "__main__":
    main()
