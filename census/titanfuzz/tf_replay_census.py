# -*- coding: utf-8 -*-
"""TitanFuzz codex 种子重放 census（torch 版本对）。

用法（在 corpus 已解压后）：
  python tf_replay_census.py --corpus ./tools/titanfuzz_corpus/extracted/codex_seed_programs \
      --py ./.venv_torch2/Scripts/python.exe --side torch2 \
      --out ./tools/titanfuzz_corpus/census_torch2.json [--limit N] [--api codex_torch_seeds]

要点：
- 每脚本独立子进程 + -I 隔离 + 硬超时 + Windows Job Object commit 帽（防 LLM 野脚本打爆整机页面文件）
- 断点续跑：out JSON 里已有的条目跳过
- 分类：ok / invalid(非零退出+traceback) / timeout / jobmem(撞内存帽被杀)
"""
import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
from ctypes import wintypes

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


def make_job(commit_cap_bytes: int):
    """建 Job Object 并设 per-process commit 帽；返回句柄（调用方负责关）。"""
    k32 = ctypes.windll.kernel32
    job = k32.CreateJobObjectW(None, None)
    if not job:
        raise OSError("CreateJobObjectW failed")
    info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_PROCESS_MEMORY
    info.ProcessMemoryLimit = commit_cap_bytes
    if not k32.SetInformationJobObject(job, JobObjectExtendedLimitInformation,
                                       ctypes.byref(info), ctypes.sizeof(info)):
        k32.CloseHandle(job)
        raise OSError("SetInformationJobObject failed")
    return job


SHIM = r'''# -*- coding: utf-8 -*-
import sys
HEADER = {"torch": "import torch\nimport numpy as np\n",
          "tf": "import tensorflow as tf\nimport numpy as np\n"}
target = sys.argv[1]
fam = sys.argv[2]
src = HEADER[fam] + open(target, encoding="utf-8", errors="replace").read()
g = {"__name__": "__main__", "__file__": target}
exec(compile(src, target, "exec"), g)
'''


def run_one(py: str, script: str, scratch: str, timeout_s: int, commit_cap: int, fam: str):
    k32 = ctypes.windll.kernel32
    shim = os.path.join(scratch, "_run_shim.py")
    with open(shim, "w", encoding="utf-8") as f:
        f.write(SHIM)
    job = make_job(commit_cap)
    try:
        creationflags = 0x08000000  # CREATE_NO_WINDOW
        proc = subprocess.Popen(
            [py, "-I", "-u", shim, script, fam],
            cwd=scratch,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            creationflags=creationflags,
        )
        k32.AssignProcessToJobObject(job, int(proc._handle))
        t0 = time.time()
        jobmem = False
        try:
            out, _ = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            out, _ = proc.communicate()
            return {"state": "timeout", "exit": None, "wall": round(time.time() - t0, 1),
                    "tail": "", "jobmem": False}
        wall = round(time.time() - t0, 1)
        # 撞 Job 内存帽：进程被杀且退出码特殊（通常 1/访问被拒绝），用文本辅助判断
        text = out.decode("utf-8", "replace") if out else ""
        if proc.returncode != 0 and ("MemoryError" in text or "bad allocation" in text.lower()):
            jobmem = True
        state = "ok" if proc.returncode == 0 else "invalid"
        if state == "invalid":
            import re as _re
            m = _re.findall(r"ModuleNotFoundError: No module named '([^']+)'", text)
            if m and m[-1].split(".")[0] not in ("torch", "numpy", "tensorflow", "keras"):
                state = "invalid_env"  # 缺三方依赖=环境级，不算 API 级失效
        return {"state": state, "exit": proc.returncode, "wall": wall,
                "tail": text[-1500:], "jobmem": jobmem}
    finally:
        k32.CloseHandle(job)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True, help="解压后的 codex_seed_programs 根")
    ap.add_argument("--py", required=True, help="目标端 python.exe 绝对路径")
    ap.add_argument("--side", required=True, help="torch1 / torch2（只用于命名与记录）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--family", default="codex_torch_seeds",
                    help="codex_torch_seeds 或 codex_tf_seeds")
    ap.add_argument("--subset", default="fix", help="fix=有效种子 / raw=全量")
    ap.add_argument("--timeout", type=int, default=30)
    ap.add_argument("--commit-cap-gb", type=float, default=3.0)
    ap.add_argument("--limit", type=int, default=0, help=">0 只跑前 N 个（冒烟）")
    args = ap.parse_args()

    root = os.path.join(args.corpus, args.family, args.subset)
    if not os.path.isdir(root):
        print(f"[FATAL] corpus root not found: {root}")
        sys.exit(2)

    scripts = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for fn in sorted(filenames):
            if fn.endswith(".py"):
                scripts.append(os.path.join(dirpath, fn))
    scripts.sort()
    if args.limit:
        scripts = scripts[: args.limit]
    print(f"[census:{args.side}] {len(scripts)} scripts under {root}")

    done = {}
    if os.path.exists(args.out):
        with open(args.out, "r", encoding="utf-8") as f:
            prev = json.load(f)
        done = {e["file"]: e for e in prev.get("entries", [])}
        print(f"[census:{args.side}] resume: {len(done)} already recorded")

    scratch = os.path.join(os.path.dirname(os.path.abspath(args.out)), "_scratch")
    os.makedirs(scratch, exist_ok=True)

    entries = list(done.values())
    commit_cap = int(args.commit_cap_gb * 1024 ** 3)
    for i, s in enumerate(scripts):
        rel = os.path.relpath(s, root)
        if rel in done:
            continue
        api = rel.split(os.sep)[0]
        fam = "torch" if args.family == "codex_torch_seeds" else "tf"
        r = run_one(args.py, s, scratch, args.timeout, commit_cap, fam)
        e = {"file": rel, "api": api, **r}
        entries.append(e)
        if (i + 1) % 25 == 0:
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump({"side": args.side, "family": args.family,
                           "subset": args.subset, "entries": entries}, f,
                          ensure_ascii=False, indent=1)
            n_ok = sum(1 for x in entries if x["state"] == "ok")
            print(f"  [{i+1}/{len(scripts)}] ok={n_ok} invalid={len(entries)-n_ok} last={rel}:{r['state']}")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"side": args.side, "family": args.family, "subset": args.subset,
                   "entries": entries}, f, ensure_ascii=False, indent=1)

    from collections import Counter
    stat = Counter(e["state"] for e in entries)
    print(f"[census:{args.side}] DONE total={len(entries)} {dict(stat)}")


if __name__ == "__main__":
    main()
