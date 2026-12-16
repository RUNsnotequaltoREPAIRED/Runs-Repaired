# -*- coding: utf-8 -*-
"""GANDALF census 驱动 v2：批量 worker（每进程 25 spec，TF 只 import 一次）+ 断点续跑。
批超时→退化单跑隔离挂死模型（300s/个）。一次只有一个 TF 子进程。"""
import os, sys, json, subprocess

ROOT = r".\tools\gandalf_repo\trials\results"
REPORT = r".\gandalf\gandalf_census_report.json"
WORKER = r".\gandalf\gandalf_census_worker.py"
BATCH = 25
BATCH_TIMEOUT = 900   # 25 个 × 平均 ~30s 富余
SINGLE_TIMEOUT = 300


def iter_specs():
    """只取 meta/tf/ 半边（879 个）——torch 镜像半边留给 torch 版本轴。"""
    for dirpath, _, files in os.walk(ROOT):
        if os.path.basename(os.path.dirname(dirpath)) == "meta" and os.path.basename(dirpath) == "tf":
            for f in sorted(files):
                if f.endswith(".json"):
                    yield os.path.relpath(os.path.join(dirpath, f), ROOT).replace("\\", "/")


def run_batch(keys, timeout, exe=sys.executable):
    """跑一批，返回 {key: status dict}。worker 逐行打 RESULT。encoding 必须 utf-8（中文报错×GBK reader 实证炸点）。"""
    r = subprocess.run([exe, WORKER, *keys], capture_output=True, timeout=timeout,
                       cwd=r".\gandalf",
                       encoding="utf-8", errors="replace")
    res = {}
    phase = "build"
    for ln in (r.stdout or "").splitlines():
        if ln.startswith("PHASE"):
            phase = ln.split()[1]
        elif ln.startswith("RESULT "):
            parts = ln[7:].split(" ", 2)
            res[parts[0]] = {"status": parts[1], "out": parts[2][:300] if len(parts) > 2 else ""}
    # 批内没出结果但有 phase 标记的：进程死于该阶段
    if r.returncode != 0:
        for k in keys:
            if k not in res:
                res[k] = {"status": f"{phase}_fail",
                          "err": (r.stderr or r.stdout or "")[-400:]}
    return res


def main():
    out = {}
    if os.path.exists(REPORT):
        out = json.load(open(REPORT, encoding="utf-8"))
        print("resume:", len(out), flush=True)
    todo = [k for k in sorted(iter_specs()) if k not in out or out[k].get("status") == "missing"]
    print(f"total {len(todo)} to run", flush=True)
    i = 0
    while i < len(todo):
        batch = todo[i:i + BATCH]
        try:
            res = run_batch(batch, BATCH_TIMEOUT)
        except subprocess.TimeoutExpired:
            print(f"batch timeout ({batch[0]}..), falling back to singles", flush=True)
            res = {}
            for k in batch:
                try:
                    res.update(run_batch([k], SINGLE_TIMEOUT))
                except subprocess.TimeoutExpired:
                    res[k] = {"status": "timeout"}
        for k in batch:
            out[k] = res.get(k, {"status": "missing"})
        json.dump(out, open(REPORT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        i += BATCH
        done = len(todo) - max(len(todo) - i, 0)
        print(f"[{done}/{len(todo)}] last={batch[-1]} {res.get(batch[-1], {}).get('status')}", flush=True)
    from collections import Counter
    c = Counter(v["status"] for v in out.values())
    print("\n== GANDALF census ==")
    for k, n in c.most_common():
        print(f"{k}: {n}")
    print(f"total: {len(out)}")


if __name__ == "__main__":
    main()
