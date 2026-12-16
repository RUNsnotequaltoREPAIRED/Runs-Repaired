# -*- coding: utf-8 -*-
"""TitanFuzz codex 种子重放 census v2（批量 worker 模式）。

与 v1（逐脚本子进程）差异：worker 一次 import torch 连跑 25 脚本（exec 隔离、
每脚本新 globals），摊薄 import 开销 ~4 倍；父进程心跳看门狗（90s 无进度杀批，
当前脚本记 timeout）；Job Object 4G commit 帽防野脚本打爆页面文件。
每脚本 import 头垫片按 titanfuzz util.py:376 原义（torch/tf + numpy）。

用法：
  冒烟： python tf_census2.py --side torch2 --per-api 2 --limit 40
  全量： python tf_census2.py --side torch2 --per-api 2   （后台跑，断点续）"""
import argparse
import ctypes
import glob
import json
import os
import subprocess
import sys
import time
import traceback
from ctypes import wintypes

ROOT = r".\tools\titanfuzz_corpus\extracted\codex_seed_programs"
OUTDIR = r".\torch_axis"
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


WORKER_SRC = r'''# -*- coding: utf-8 -*-
import json, os, sys, time, io, re, traceback
from contextlib import redirect_stdout

batch_path, part_path, fam = sys.argv[1], sys.argv[2], sys.argv[3]
HEADER = {"torch": "import torch\nimport numpy as np\n",
          "tf": "import tensorflow as tf\nimport numpy as np\n"}
preload = compile(HEADER[fam], "<header>", "exec")
PRELOAD_G = {"__name__": "__notmain__"}
exec(preload, PRELOAD_G)  # 垫片名空间（备查）；真正注入在逐脚本 exec 前（tf 种子裸写无 import，
                          # 垫片必须进脚本 globals——torch 侧脚本自带 import 掩盖了此坑，tf 侧 40/40 NameError 实锤）

batch = json.load(open(batch_path, encoding="utf-8"))
out = []
for item in batch:
    path = item["file"]
    rec = dict(item)
    t0 = time.time()
    buf = io.StringIO()
    try:
        src = open(path, encoding="utf-8", errors="replace").read()
        g = {"__name__": "__notmain__", "__file__": path}
        exec(preload, g)  # 垫片注入脚本 globals（每脚本独立、互不污染）
        with redirect_stdout(buf):
            exec(compile(src, path, "exec"), g)
        rec.update(state="ok", exit=0)
        text = buf.getvalue()
    except SystemExit as e:
        rec.update(state="ok" if e.code in (0, None) else "invalid", exit=e.code)
        text = buf.getvalue()
    except BaseException:
        etype, eval_, tb = sys.exc_info()
        traceback_tail = "".join(traceback.format_exception_only(etype, eval_))
        text = buf.getvalue() + traceback_tail
        rec.update(state="invalid", exit=1, err=traceback_tail[-800:])
    except Exception:
        pass
    rec["wall"] = round(time.time() - t0, 2)
    rec["tail"] = (text or "")[-300:]
    if rec["state"] == "invalid" and "err" in rec:
        m = re.search(r"No module named '([^']+)'", rec["err"])
        if m and m.group(1).split(".")[0] not in ("torch", "numpy", "tensorflow"):
            rec["state"] = "invalid_env"
    out.append(rec)
    with open(part_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)  # 心跳=part 文件重写
print(json.dumps({"n": len(out)}))
'''


DOWNLOADY = ("tf.keras.applications", "tf.keras.datasets")  # 下载权重/数据集族：网络环境类非 API 漂移（NASNet 90s 心跳杀批实锤）


def build_script_list(root, family, subset, per_api, limit):
    scripts = []
    for d in sorted(glob.glob(os.path.join(root, family, subset, "*"))):
        if not os.path.isdir(d):
            continue
        if os.path.basename(d) in DOWNLOADY or os.path.basename(d).startswith(DOWNLOADY):
            continue
        files = sorted(glob.glob(os.path.join(d, "*.py")))[:per_api]
        for f in files:
            scripts.append({"file": f, "api": os.path.basename(d),
                            "name": os.path.splitext(os.path.basename(f))[0]})
    if limit:
        scripts = scripts[:limit]
    return scripts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", required=True, choices=["torch1", "torch2", "tf210", "tf219"])
    ap.add_argument("--family", default="codex_tf_seeds")
    ap.add_argument("--subset", default="fix")
    ap.add_argument("--per-api", type=int, default=2)
    ap.add_argument("--batch", type=int, default=25)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--stale-sec", type=int, default=90)
    ap.add_argument("--cap-gb", type=float, default=4.0)
    args = ap.parse_args()

    py = (r".\.venv_torch1\Scripts\python.exe" if args.side == "torch1"
          else r".\.venv_torch2\Scripts\python.exe" if args.side == "torch2"
          else r".\.venv_tf210\Scripts\python.exe" if args.side == "tf210"
          else r".\.venv\Scripts\python.exe")
    fam = "torch" if args.family == "codex_torch_seeds" else "tf"
    tag = f"{args.side}_{fam}_{args.subset}_papi{args.per_api}"
    out_json = os.path.join(OUTDIR, f"census_{tag}.json")
    workdir = os.path.join(OUTDIR, "_census_work")
    os.makedirs(workdir, exist_ok=True)
    worker_py = os.path.join(workdir, f"worker_{tag}.py")
    with open(worker_py, "w", encoding="utf-8") as f:
        f.write(WORKER_SRC)

    todo = build_script_list(ROOT, args.family, args.subset, args.per_api, args.limit)
    done = set()
    entries = []
    if os.path.exists(out_json):
        prev = json.load(open(out_json, encoding="utf-8"))
        entries = prev["entries"]
        done = {(e["file"], e.get("state")) for e in entries if e.get("state") not in (None, "timeout")}
        done = {e["file"] for e in entries if e.get("state") != "timeout"}
    print(f"[{tag}] {len(todo)} scripts, {len(done)} done (resume)")

    k32 = ctypes.windll.kernel32
    n_batches = (len(todo) + args.batch - 1) // args.batch
    for bi in range(n_batches):
        chunk = [s for s in todo[bi * args.batch:(bi + 1) * args.batch]
                 if s["file"] not in done]
        if not chunk:
            continue
        batch_path = os.path.join(workdir, f"batch_{tag}_{bi}.json")
        part_path = os.path.join(workdir, f"part_{tag}_{bi}.json")
        with open(batch_path, "w", encoding="utf-8") as f:
            json.dump(chunk, f, ensure_ascii=False)
        job = make_job(int(args.cap_gb * 1024 ** 3))
        wlog = os.path.join(workdir, f"wlog_{tag}_{bi}.txt")
        with open(wlog, "w", encoding="utf-8") as lf:
            proc = subprocess.Popen([py, "-u", worker_py, batch_path, part_path, fam],
                                    stdout=lf, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, creationflags=0x08000000)
        k32.AssignProcessToJobObject(job, int(proc._handle))
        killed = False
        while proc.poll() is None:
            time.sleep(5)
            if os.path.exists(part_path) and time.time() - os.path.getmtime(part_path) > args.stale_sec:
                proc.kill()
                killed = True
                break
        k32.CloseHandle(job)
        got = []
        if os.path.exists(part_path):
            try:
                got = json.load(open(part_path, encoding="utf-8"))
            except Exception:
                got = []
        done_files = {g["file"] for g in got}
        entries.extend(got)
        missing = [s["file"] for s in chunk if s["file"] not in done_files]
        if killed:
            # 心跳死后：批内首个未落盘脚本记 timeout（死循环/巨内存嫌疑），本会话不再重试
            for s in chunk:
                if s["file"] not in done_files:
                    entries.append({**s, "state": "timeout", "exit": None, "wall": args.stale_sec})
                    done.add(s["file"])
                    break
        elif missing:
            # worker 硬死（C 层 abort/段错误）：未落盘脚本记 worker_died，本会话不重试
            for s in chunk:
                if s["file"] not in done_files:
                    entries.append({**s, "state": "worker_died", "exit": None,
                                    "wall": None, "tail_head": open(wlog, encoding="utf-8",
                                                                    errors="replace").read()[-300:] if os.path.exists(wlog) else ""})
                    done.add(s["file"])
                    break
            for f in missing[1:]:
                done.add(f)  # 同批其余脚本本会话跳过，留待下次会话重试
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump({"side": args.side, "family": args.family, "subset": args.subset,
                       "per_api": args.per_api, "entries": entries}, f, ensure_ascii=False)
        try:
            os.remove(part_path)
        except OSError:
            pass
        from collections import Counter
        stat = Counter(e["state"] for e in entries)
        print(f"[{tag}] batch {bi+1}/{n_batches} total={len(entries)} {dict(stat)}",
              flush=True)

    from collections import Counter
    stat = Counter(e["state"] for e in entries)
    print(f"[{tag}] DONE {dict(stat)} -> {out_json}", flush=True)


if __name__ == "__main__":
    main()



