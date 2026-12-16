# LEMON 链式变异驱动（3.12 编排 + py36 子进程做变异）
# 模仿 LEMON 原版 seed-pool 模式（简化：无预测反馈，成功变异体全部入池——更激进地产 invalid）
import os
import random
import subprocess

random.seed(42)

PY36 = r"<TOOLS>/py36\python.exe"
LEMON = r".\tools\LEMON"
OUT = r".\tools\lemon_corpus\mut_model"
SEED = r"<EXTERNAL>/LEMON-master\invalid\lenet5-fashion-mnist_origin0.h5"
N = 40
OPS = ["WS", "GF", "NEB", "NAI", "NS", "ARem", "ARep", "LA", "LC", "LR", "MLA"]  # LS 对该种子无可换层

op_count = {op: 0 for op in OPS}
pool = [os.path.basename(SEED)]  # 种子已在 OUT 有副本? 没有——把 origin 也拷进去
import shutil
shutil.copy(SEED, os.path.join(OUT, os.path.basename(SEED)))

env = dict(os.environ)
env["PYTHONPATH"] = LEMON
env["CUDA_VISIBLE_DEVICES"] = ""
env["TF_CPP_MIN_LOG_LEVEL"] = "2"

ok = fail = 0
fail_log = []
for i in range(N):
    seed_name = random.choice(pool)
    op = random.choice(OPS)
    op_count[op] += 1
    new_name = f"{seed_name[:-3]}-{op}{op_count[op]}.h5"
    if os.path.exists(os.path.join(OUT, new_name)):
        continue
    r = subprocess.run(
        [PY36, "-u", "-m", "scripts.mutation.model_mutation_generators",
         "--model", os.path.join(OUT, seed_name),
         "--mutate_op", op,
         "--save_path", os.path.join(OUT, new_name),
         "--mutate_ratio", "0.3"],
        cwd=LEMON, env=env, capture_output=True, text=True, timeout=120)
    if r.returncode == 0 and os.path.exists(os.path.join(OUT, new_name)):
        pool.append(new_name)
        ok += 1
    else:
        last = [l for l in (r.stderr or "").splitlines() if l.strip()]
        reason = next((l for l in reversed(last) if "Error" in l or "Exception" in l or "Warning" in l), "?")
        fail_log.append(f"{seed_name} + {op} -> {reason[:100]}")
        fail += 1

print(f"chained mutation: ok={ok} fail={fail} (N={N})")
print("pool size:", len(pool))
for l in fail_log[:10]:
    print("FAIL:", l)
