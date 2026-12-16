# -*- coding: utf-8 -*-
r"""校验（零 LLM）：(1) 新 runner 的提示词与 10 月 harness 逐字一致；(2) LLM 路由件集 = 10 月走 LLM 的件集。
做法：把两边的 LLM 调用都换成捕获用假客户端（首次返回必败候选以拿到第二次尝试的反馈提示词，
第二次抛错终止）；原 harness 的输出目录（模块级 TA）重定向到临时目录，10 月候选不动。
硬判据：首次尝试的 system/user 逐字相同（契约臂与消融臂各次尝试提示词不变，故全程相同）。
自由修复臂第 2 次起的提示词含错误回溯尾（候选路径已归一化为 10 月 out_a；TF 日志时间戳每次
运行本就不同、尾窗起点随回溯长度滑动）→ 仅作信息性比对。
用法：& .\.venv\Scripts\python.exe -u e_verify_prompts.py"""
import os, sys, json, tempfile, shutil, re

sys.path.insert(0, r".\threearm")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import e_run as E
import e_llm
import harness as HK
import harness_t as HT
import harness_tf as HTF

BAD = "raise RuntimeError('e_verify_stop')"
CAP = []


def fake_mine(system, user, max_tokens=1500, temperature=0.2, timeout=600, retries=3, thinking=None, tag=None):
    CAP.append((system, user, max_tokens))
    if len(CAP) >= 2:
        raise e_llm.LLMError("stop")
    return {"text": BAD, "usage": {}, "model": "fake", "stop_reason": "end_turn",
            "thinking_chars": 0, "llm_s": 0.0}


def fake_orig(system, user, max_tokens=2000, temperature=0.2, timeout=300, retries=2):
    CAP.append((system, user, max_tokens))
    if len(CAP) >= 2:
        raise RuntimeError("stop")
    return BAD, {}, "fake"


def cap_orig(mod, arm_fn, item):
    """原 harness 捕获；oct 臂名（out_a / muffin_work/A）保留为归一化后的真实路径。"""
    tmp = tempfile.mkdtemp(prefix="e_verify_")
    old_ta, old_call = mod.TA, mod.call_llm
    mod.TA, mod.call_llm = tmp, fake_orig
    CAP.clear()
    log = {}
    try:
        arm_fn(item, log)
    finally:
        mod.TA, mod.call_llm = old_ta, old_call
        shutil.rmtree(tmp, ignore_errors=True)
    return [(s.replace(tmp, old_ta), u.replace(tmp, old_ta), m) for s, u, m in CAP]


def cap_mine(thunk):
    old = E.e_llm.call
    E.e_llm.call = fake_mine
    CAP.clear()
    try:
        thunk()
    except e_llm.LLMError:
        pass
    finally:
        E.e_llm.call = old
    return list(CAP)


def first_same(a, b):
    return bool(a and b) and a[0][0] == b[0][0] and a[0][1] == b[0][1] and a[0][2] == b[0][2]


def all_same(a, b):
    return len(a) == len(b) and all(x == y for x, y in zip(a, b))


def show_diff(x, y):
    for part, (p, q) in (("system", (x[0], y[0])), ("user", (x[1], y[1]))):
        if p != q:
            k = next((j for j, (c, d) in enumerate(zip(p, q)) if c != d), min(len(p), len(q)))
            print(f"      DIFF {part} @char {k} | new: {p[max(0, k - 30):k + 60]!r}")
            print(f"                              | oct: {q[max(0, k - 30):k + 60]!r}")


ok = True
# ---- (2) 路由件集 ----
oct_k = {k[2:] for k, v in json.load(open(HK.RESULTS, encoding="utf-8"))["records"].items()
         if k.startswith("C|cedar") and v.get("attempts")}
new_k = {i["id"] for i in E.keras_contract_items()}
print(f"keras contract items: new={len(new_k)} oct={len(oct_k)} only_new={sorted(new_k - oct_k)[:5]} "
      f"only_oct={sorted(oct_k - new_k)[:5]}")
ok &= new_k == oct_k
oct_f = {k[2:] for k, v in json.load(open(HTF.RESULTS, encoding="utf-8"))["records"].items()
         if k.startswith("C|") and v.get("attempts")}
new_f = {i["id"] for i in E.tf_contract_items()}
print(f"tf contract items: new={len(new_f)} oct={len(oct_f)} diff={sorted(new_f ^ oct_f)[:5]}")
ok &= new_f == oct_f
oct_t = {k.split("|", 1)[1] for k, v in json.load(open(HT.RESULTS, encoding="utf-8"))["records"].items()
         if k.startswith("C|") and v.get("attempts")}
new_t = {i["id"] for i in E.torch_contract_items()}
print(f"torch contract items: new={sorted(new_t)} oct={sorted(oct_t)}")
ok &= new_t == oct_t
print(f"items: keras_cedar={len(E.keras_cedar_items())} tf={len(E.tf_items())} torch={len(E.torch_items())} "
      f"muffin={len(E.muffin_items())}")

# ---- (1) 提示词 ----
kitems = sorted(E.keras_contract_items(), key=lambda i: i["id"])
for it in (kitems[0], kitems[len(kitems) // 2], kitems[-1]):
    a = cap_mine(lambda: E.run_keras(it, "EV", "v", "contract", 1500, None))
    b = cap_orig(HK, HK.arm_c, it)
    full = all_same(a, b)
    print(f"keras contract {it['id']}: attempts {len(a)}/{len(b)} all_identical={full}")
    ok &= full
for it in (kitems[0], kitems[-1]):
    a = cap_mine(lambda: E.run_keras(it, "EV", "v", "freeform", 1500, None))
    b = cap_orig(HK, HK.arm_a, it)
    x = cap_mine(lambda: E.run_keras(it, "EV", "v", "ablation", 1500, None))
    print(f"keras freeform  {it['id']}: attempts {len(a)}/{len(b)} first_identical={first_same(a, b)} "
          f"all_identical={all_same(a, b)} ablation==freeform#1: {x[0][:2] == a[0][:2]}")
    ok &= first_same(a, b) and x[0][:2] == a[0][:2]
    if not all_same(a, b):
        for p, q in zip(a, b):
            if p != q:
                show_diff(p, q)
fitems = sorted(E.tf_contract_items(), key=lambda i: i["id"])
TS = re.compile(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d+|\d+\.\d{6}(?=: I tensorflow)")
for it in (fitems[0], fitems[-1]):
    a = cap_mine(lambda: E.run_tf(it, "EV", "v", "contract", 1500, None))
    b = cap_orig(HTF, HTF.arm_c, it)
    full = all_same(a, b)
    print(f"tf contract {it['id']}: attempts {len(a)}/{len(b)} all_identical={full}")
    ok &= full
    a = cap_mine(lambda: E.run_tf(it, "EV", "v", "freeform", 1500, None))
    b = cap_orig(HTF, HTF.arm_a, it)
    x = cap_mine(lambda: E.run_tf(it, "EV", "v", "ablation", 1500, None))
    print(f"tf freeform  {it['id']}: attempts {len(a)}/{len(b)} first_identical={first_same(a, b)} "
          f"ablation==freeform#1: {x[0][:2] == a[0][:2]}")
    ok &= first_same(a, b) and x[0][:2] == a[0][:2]
titems = sorted(E.torch_items(), key=lambda i: i["id"])
for it in (titems[0], titems[-1]):
    a = cap_mine(lambda: E.run_torch(it, "EV", "v", "freeform", 1500, None))
    b = cap_orig(HT, HT.arm_a, it)
    x = cap_mine(lambda: E.run_torch(it, "EV", "v", "ablation", 1500, None))
    full = all_same(a, b)
    print(f"torch freeform {it['id']}: attempts {len(a)}/{len(b)} first_identical={first_same(a, b)} "
          f"all_identical={full} ablation==freeform#1: {x[0][:2] == a[0][:2]}")
    ok &= first_same(a, b) and x[0][:2] == a[0][:2]
    if not full:
        for p, q in zip(a, b):
            if p != q:
                show_diff(p, q)
for it in sorted(E.torch_contract_items(), key=lambda i: i["id"]):
    a = cap_mine(lambda: E.run_torch(it, "EV", "v", "contract", 1500, None))
    b = cap_orig(HT, HT.arm_c, it)
    full = all_same(a, b)
    print(f"torch contract {it['id']}: attempts {len(a)}/{len(b)} all_identical={full}")
    ok &= full
for it in E.muffin_items():
    for kind, fn in (("contract", HK.arm_c), ("freeform", HK.arm_a)):
        a = cap_mine(lambda: E.run_muffin(it, "EV", "v", kind, 12000, None, 600))
        b = cap_orig(HK, fn, it)
        full = all_same(a, b)
        print(f"muffin {kind:8s} {it['id']}: attempts {len(a)}/{len(b)} all_identical={full} "
              f"max_tokens={a[0][2] if a else None}/{b[0][2] if b else None}")
        ok &= full and a[0][2] == 12000
shutil.rmtree(os.path.join(E.OUTROOT, "EV_v"), ignore_errors=True)
print("\nALL IDENTICAL" if ok else "\nMISMATCH FOUND")
