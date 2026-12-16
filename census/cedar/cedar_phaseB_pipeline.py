# -*- coding: utf-8 -*-
r"""CEDAR Phase B：分层 150 × max_iter=30 挂夜管线（1010 晚）。
抽样：keras.layers 60 / tf.math 30 / tf.nn 30 / tf.image 20 / other 10
（keras.layers 强制含 LocallyConnected1D/2D；other 死面优先喂 R-API 类）；
排除 Phase A 已生成 14 API（CORPUS 目录按 title 命名，防混料）；
断点续跑 phaseB_manifest.json；生成完自动串 phaseA_replay（追加同一 census，
Phase A API 在 report 里自动跳过）。
跑法（托管后台）：& .\.venv\Scripts\python.exe -u cedar_phaseB_pipeline.py
冒烟：SMOKE=1 环境变量只抽 2 个 API（1 纯函数 + 1 死面）。"""
import os, sys, re, json, glob, time, subprocess

SRC = r".\tools\CEDAR\src"
CONSTR = os.path.join(SRC, "all_constr", "tf2.1")
DTYPES = os.path.join(SRC, "tensorflow", "tensorflow_dtypes.yml")
DRIVER = os.path.join(SRC, "fuzzer", "fuzzer-driver.py")
CORPUS = r".\tools\cedar_corpus\generated_input\args\tensorflow\2.1.0"
MANIFEST = r".\tools\cedar_corpus\phaseB_manifest.json"
MANIFEST_A = r".\tools\cedar_corpus\phaseA_manifest.json"
RARG = r".\tools\cedar_corpus\rarg_rule_candidates.json"
PY37 = r"<TOOLS>/py37-venv-tf21\Scripts\python.exe"
REPLAY = r".\tools\cedar_phaseA_replay.py"
QUOTA = {"keras.layers": 60, "tf.math": 30, "tf.nn": 30, "tf.image": 20, "other": 10}
MAX_ITER = 30
SMOKE = os.environ.get("SMOKE") == "1"


def cat_of(t):
    t2 = t.replace("tensorflow.", "tf.").replace("tf.keras.", "keras.")
    for k in ("keras.layers", "tf.math", "tf.nn", "tf.image"):
        if t2.startswith(k):
            return k
    return "other"


def even_take(lst, n):
    """确定性等距抽样（无随机，可复现）。"""
    lst = sorted(set(lst))
    if len(lst) <= n:
        return lst
    step = len(lst) / n
    return [lst[int(i * step)] for i in range(n)]


def select_apis():
    by_cat, title2yaml = {}, {}
    for y in sorted(glob.glob(os.path.join(CONSTR, "*.yaml"))):
        m = re.search(r"^title:\s*(\S+)", open(y, encoding="utf-8").read(), re.M)
        t = m.group(1) if m else os.path.basename(y)[:-5]
        title2yaml[t] = y
        by_cat.setdefault(cat_of(t), []).append(t)
    done_a = set(json.load(open(MANIFEST_A, encoding="utf-8"))["gen_done"])
    rc = json.load(open(RARG, encoding="utf-8"))
    def dead_key(t):
        # estimator 构造必炸（冒烟实证 30/30 .e）垫底；backend 族可生成且 K3 端白送 invalid 优先
        if t.startswith("tf.keras.backend"):
            return (0, t)
        if t.startswith("tf.estimator"):
            return (2, t)
        return (1, t)
    dead_other = sorted((t for t, v in rc.items()
                         if v.get("k3_status") != "ok" and cat_of(t) == "other" and t not in done_a),
                        key=dead_key)
    quota = {"tf.math": 1, "other": 1} if SMOKE else QUOTA
    sel = {}
    for c, q in quota.items():
        pool = sorted(set(by_cat.get(c, [])) - done_a)
        if c == "other":
            if SMOKE:
                take = [dead_other[0]] if dead_other else even_take(pool, 1)
            else:
                take = [t for t in dead_other if t in pool][:5]
                take += even_take([x for x in pool if x not in take], q - len(take))
        else:
            if SMOKE:
                take = even_take(pool, 1)
            else:
                force = [t for t in pool if "LocallyConnected" in t] if c == "keras.layers" else []
                take = force + even_take([x for x in pool if x not in force], q - len(force))
        sel[c] = take
        print(f"[quota] {c}: pool={len(pool)} taken={len(take)}", flush=True)
    return sel, title2yaml


def gen_one(api, yaml_path):
    out = os.path.join(CORPUS, api)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    cmd = [PY37, DRIVER, yaml_path, DTYPES, "--workdir", out,
           "--conform", "--save", "--mutate_p=0", "--fuzz_optional_p=0.6",
           "--max_iter", str(MAX_ITER), "--gen_script", "--timeout=10"]
    r = subprocess.run(cmd, cwd=os.path.join(SRC, "fuzzer"),
                       capture_output=True, text=True, timeout=3600)
    files = os.listdir(out)
    p = set(f[:-2] for f in files if f.endswith(".p") and "_" not in f[:-2])
    e = set(f[:-2] for f in files if f.endswith(".e"))
    rec = {"yaml": os.path.basename(yaml_path), "exit": r.returncode,
           "ok_seeds": len(p - e), "excpt_seeds": len(e),
           "wall_s": round(time.time() - t0, 1)}
    if r.returncode != 0:
        rec["stderr_tail"] = (r.stderr or "")[-400:]
    return rec


def main():
    man = {"gen_done": {}, "gen_fail": {}}
    if os.path.exists(MANIFEST):
        man = json.load(open(MANIFEST, encoding="utf-8"))
    sel, title2yaml = select_apis()
    flat = [(api, c) for c, apis in sel.items() for api in apis]
    print(f"[plan] total={len(flat)} apis to generate", flush=True)
    json.dump(sel, open(r".\tools\cedar_corpus\phaseB_apis.json", "w",
                        encoding="utf-8"), ensure_ascii=False, indent=1)
    for api, c in flat:
        if api in man["gen_done"] or api in man["gen_fail"]:
            print(f"[done-skip] {api}", flush=True)
            continue
        y = title2yaml.get(api)
        if not y:
            man["gen_fail"][api] = "no yaml found"
            continue
        try:
            rec = gen_one(api, y)
            rec["cat"] = c
            man["gen_done"][api] = rec
            print(f"[gen] {api}: exit={rec['exit']} ok={rec['ok_seeds']} "
                  f"excpt={rec['excpt_seeds']} wall={rec['wall_s']}s", flush=True)
        except subprocess.TimeoutExpired:
            man["gen_fail"][api] = "driver timeout 3600s"
            print(f"[TIMEOUT] {api}", flush=True)
        except Exception as ex:
            man["gen_fail"][api] = f"{type(ex).__name__}: {ex}"[:300]
            print(f"[ERR] {api}: {ex}", flush=True)
        json.dump(man, open(MANIFEST, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n[gen-summary] done={len(man['gen_done'])} fail={len(man['gen_fail'])}", flush=True)
    if SMOKE:
        return
    print("[replay] 串 phaseA_replay（增量，Phase A API 自动跳过）...", flush=True)
    r = subprocess.run([sys.executable, REPLAY], capture_output=True, text=True)
    open(r".\tools\cedar_corpus\phaseB_replay.log", "w",
         encoding="utf-8").write((r.stdout or "") + (r.stderr or ""))
    print("[replay] exit=", r.returncode, " log=phaseB_replay.log", flush=True)


if __name__ == "__main__":
    main()
