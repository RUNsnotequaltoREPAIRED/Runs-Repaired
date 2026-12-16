# -*- coding: utf-8 -*-
# LEMON 全链路 runner：变异 → py36 原版判定 → Keras3 判定（严格串行，一次一个 TF 进程）
import os
import subprocess
import sys
import time

VENV = r".\.venv\Scripts\python.exe"
PY36 = r"<TOOLS>/py36\python.exe"
T = r".\tools"
LOGDIR = r".\tools\lemon_corpus"

PHASES = [
    ("mutate", [VENV, os.path.join(T, "lemon_mutate_all_seeds.py")], "lemon_mutate2.log"),
    ("judge_py36", [PY36, "-I", os.path.join(T, "lemon_judge_all_py36.py")], "lemon_judge_py36_all.log"),
    ("judge_keras3", [VENV, "-I", os.path.join(T, "lemon_judge_all_keras3.py")], "lemon_judge_keras3_all.log"),
]

env = dict(os.environ)
env["PYTHONIOENCODING"] = "utf-8"
env["TF_CPP_MIN_LOG_LEVEL"] = "2"

t0 = time.time()
for name, cmd, log in PHASES:
    print("=" * 60, flush=True)
    print("[%7.1fs] PHASE %s START -> %s" % (time.time() - t0, name, log), flush=True)
    with open(os.path.join(LOGDIR, log), "w", encoding="utf-8") as lf:
        r = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    print("[%7.1fs] PHASE %s END rc=%d" % (time.time() - t0, name, r.returncode), flush=True)
    if r.returncode != 0:
        print("  !! phase failed, continuing with what exists", flush=True)

print("=" * 60)
print("PIPELINE DONE in %.1f min" % ((time.time() - t0) / 60))
