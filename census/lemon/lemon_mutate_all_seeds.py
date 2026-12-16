# -*- coding: utf-8 -*-
# LEMON 全种子批量变异（internal notes）：
#   Phase A 首轮 12 算子 × 12 种子（2020 原版种子，lemon_origin/origin_model/）
#   Phase B 分层链式（alexnet/lenet/lstm 全量，imagenet 族少量，vgg 最少——磁盘与时间权衡）
# py36 子进程逐个跑（一次一个 TF 进程，internal notes坑），断点续跑=输出存在即跳过。
import json
import os
import random
import shutil
import subprocess
import time

random.seed(20261008)

PY36 = r"<TOOLS>/py36\python.exe"
LEMON = r".\tools\LEMON"
ORIGIN = r".\tools\lemon_origin\origin_model"
OUT = r".\tools\lemon_corpus\mut_model2"
MANIFEST = r".\tools\lemon_corpus\mutate2_manifest.json"
OPS = ["WS", "GF", "NEB", "NAI", "NS", "ARem", "ARep", "LA", "LC", "LR", "LS", "MLA"]

CHAIN_N = {
    "alexnet-cifar10_origin": 40,          # 当年 invalid 主力（crashresult.txt 实锤）
    "lenet5-mnist_origin": 30,
    "lenet5-fashion-mnist_origin": 30,
    "lstm0-sinewave_origin": 20,
    "lstm2-price_origin": 20,
    "densenet121-imagenet_origin": 6,
    "mobilenet.1.00.224-imagenet_origin": 6,
    "resnet50-imagenet_origin": 6,
    "inception.v3-imagenet_origin": 6,
    "xception-imagenet_origin": 6,
    "vgg16-imagenet_origin": 4,
    "vgg19-imagenet_origin": 4,
}

# 确定必超时零产出的（1009 拍板：两次运行两次全超时的实证项，跳过不白烧预算；其余照跑）
CERTAIN_TIMEOUT_SKIP = {("densenet121-imagenet_origin.h5", op)
                        for op in ("LA", "LC", "LR", "LS", "MLA")}

env = dict(os.environ)
env["PYTHONPATH"] = LEMON
env["CUDA_VISIBLE_DEVICES"] = ""
env["TF_CPP_MIN_LOG_LEVEL"] = "2"
env["PYTHONIOENCODING"] = "utf-8"


def run_mut(model_path, op, save_path, mb):
    timeout = min(900, 90 + mb * 2)
    try:
        r = subprocess.run(
            [PY36, "-u", "-m", "scripts.mutation.model_mutation_generators",
             "--model", model_path, "--mutate_op", op,
             "--save_path", save_path, "--mutate_ratio", "0.3"],
            cwd=LEMON, env=env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, "TimeoutExpired(%ds)" % timeout
    if r.returncode == 0 and os.path.exists(save_path):
        return True, ""
    lines = [l for l in (r.stderr or "").splitlines() if l.strip()]
    reason = next((l for l in reversed(lines) if "Error" in l or "Exception" in l or "Warning" in l),
                  lines[-1] if lines else "?")
    return False, reason[:160]


def family_pool(base):
    """该家族在 OUT 里的全部现有文件（seed + 首轮 + 链式）"""
    pats = (base + ".h5", base + "_", base)
    return [f for f in os.listdir(OUT) if f == pats[0] or f.startswith(pats[1]) or f.startswith(pats[2])]


os.makedirs(OUT, exist_ok=True)
manifest = {"runs": []}
t0 = time.time()
ok = fail = skip = 0

# ---------- Phase A：首轮 12 算子 × 12 种子 ----------
seeds = sorted(f for f in os.listdir(ORIGIN) if f.endswith(".h5"))
for s in seeds:
    base = s[:-3]
    src = os.path.join(ORIGIN, s)
    dst = os.path.join(OUT, s)
    if not os.path.exists(dst):
        shutil.copy(src, dst)
    mb = os.path.getsize(src) / 1e6
    for op in OPS:
        if (s, op) in CERTAIN_TIMEOUT_SKIP:
            manifest["runs"].append({"seed": s, "op": op, "status": "skip-certain-timeout"})
            skip += 1
            continue
        out = os.path.join(OUT, "%s_%s.h5" % (base, op))
        if os.path.exists(out):
            skip += 1
            manifest["runs"].append({"seed": s, "op": op, "status": "skip-exists"})
            continue
        good, reason = run_mut(src, op, out, mb)
        manifest["runs"].append({"seed": s, "op": op, "status": "ok" if good else "fail", "reason": reason})
        if good:
            ok += 1
        else:
            fail += 1
            try:
                os.remove(out)
            except OSError:
                pass
        print("[%7.1fs] %-34s %-4s %s" % (time.time() - t0, s, op, "OK" if good else "FAIL " + reason), flush=True)
        json.dump(manifest, open(MANIFEST, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# ---------- Phase B：分层链式（seed-pool 随机链） ----------
for base, n in CHAIN_N.items():
    pool = family_pool(base)
    if base + ".h5" not in pool:
        print("!! seed missing for", base, "skip chains")
        continue
    opn = {op: 0 for op in OPS}
    for i in range(n):
        seed_name = random.choice(pool)
        op = random.choice(OPS)
        opn[op] += 1
        out = os.path.join(OUT, "%s~%s%d.h5" % (seed_name[:-3], op, opn[op]))
        if os.path.exists(out):
            skip += 1
            continue
        mb = os.path.getsize(os.path.join(OUT, seed_name)) / 1e6
        good, reason = run_mut(os.path.join(OUT, seed_name), op, out, mb)
        manifest["runs"].append({"seed": base, "src": seed_name, "op": op,
                                 "status": "ok" if good else "fail", "reason": reason})
        if good:
            pool.append(os.path.basename(out))
            ok += 1
        else:
            fail += 1
            try:
                os.remove(out)
            except OSError:
                pass
        print("[%7.1fs] %-28s chain %-40s %-4s %s"
              % (time.time() - t0, base, seed_name, op, "OK" if good else "FAIL " + reason), flush=True)
        json.dump(manifest, open(MANIFEST, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# ---------- 收尾统计 ----------
from collections import Counter
op_stat = Counter()
for r in manifest["runs"]:
    if r["status"] == "ok":
        op_stat[r["op"]] += 1
print("=" * 60)
print("MUTATION DONE: ok=%d fail=%d skip=%d in %.1f min" % (ok, fail, skip, (time.time() - t0) / 60))
print("op success:", dict(op_stat))
print("corpus size:", len([f for f in os.listdir(OUT) if f.endswith('.h5')]))
manifest["summary"] = {"ok": ok, "fail": fail, "skip": skip,
                       "minutes": round((time.time() - t0) / 60, 1), "op_success": dict(op_stat)}
json.dump(manifest, open(MANIFEST, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
