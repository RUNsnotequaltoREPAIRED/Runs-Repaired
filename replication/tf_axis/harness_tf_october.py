# -*- coding: utf-8 -*-
r"""① 方案二 tf 侧四臂 harness（internal notes 方案二执行，1014 用户拍板开工）：
同轴第二生成器语料=TitanFuzz codex_tf_seeds（vs Keras 轴主语料 CEDAR-fuzzer=DocTer 系）。
版本对 TF 2.10.1（docstring 锚点）→ TF 2.19.1+K3.9；判定=219 子进程。
语料装配：census_tf219 invalid ∧ census_tf210 ok = 真漂移 → 全量入池（若>150 按机制族分层抽）。
四臂/度量/posthoc 协议与 torch 轴（§24）完全对齐；B 臂规则由 invalid 机制族谱归纳
（每条双端 smoke 实锤后才进表——勿预造）。结果 threearm_tf_results.json。"""
import os, sys, json, ast, re, time, subprocess

TA = r".\threearm_tf"
sys.path.insert(0, r".\threearm")
sys.path.insert(0, r".\threearm_torch")
PY210 = r".\.venv_tf210\Scripts\python.exe"
PY219 = r".\.venv\Scripts\python.exe"
C219 = r".\torch_axis\census_tf219_tf_fix_papi2.json"
C210 = r".\torch_axis\census_tf210_tf_fix_papi2.json"
RESULTS = os.path.join(TA, "threearm_tf_results.json")

from llm import call_llm, strip_code_fence
from harness_t import save_json_atomic, torch_preserved, _call_name, _last_seg


def sub_run(py, args, timeout=120):
    t0 = time.time()
    try:
        r = subprocess.run([py] + args, capture_output=True, text=True, timeout=timeout,
                           cwd=r".", encoding="utf-8", errors="replace")
        return r.returncode, (r.stderr or r.stdout or "")[-800:], round(time.time() - t0, 1)
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT", round(time.time() - t0, 1)


SHIM = "import tensorflow as tf\nimport numpy as np\nimport os\n"


def replay_219(py_file):
    """census 同口径垫片 replay（tf 种子裸写无 import——垫 tf/np/os；自含 import 的
    候选重复 import 无害，口径统一）。"""
    src = open(py_file, encoding="utf-8").read()
    tmp = py_file + ".shim.py"
    open(tmp, "w", encoding="utf-8").write(SHIM + src)
    try:
        rc, tail, wall = sub_run(PY219, [tmp])
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass
    return ("ok" if rc == 0 else "fail"), tail, wall


def load_items():
    """真漂移语料：219 invalid ∧ 210 ok。"""
    d219 = json.load(open(C219, encoding="utf-8"))["entries"]
    d210 = json.load(open(C210, encoding="utf-8"))["entries"]
    ok210 = {e["file"] for e in d210 if e["state"] == "ok"}
    items = []
    for e in d219:
        if e["state"] != "invalid" or e["file"] not in ok210:
            continue
        api = e["api"]
        # id=全路径 slug（尾两段在 tf.keras.layers.experimental.preprocessing.X 这类
        # 深链下会跨 API 撞名——1014 实锤 AssertionError）
        slug = api.replace("tf.", "", 1).replace(".", "_") or api.replace(".", "_")
        name = e["name"]
        items.append({
            "id": f"t|{slug}|{name}", "api": api, "short": api.rsplit(".", 1)[-1],
            "src": e["file"], "err": ((e.get("err") or "") + "\n" + (e.get("tail") or "")[-600:]).strip(),
        })
    ids = [i["id"] for i in items]
    assert len(ids) == len(set(ids)), "id collision"
    return items


# ---------------- B 臂规则（tf 版；每条 219 端 smoke 实锤后才用；K3 API 面已探明） ----------------

# 模块迁移映射（探明：K3 有目标的→迁；无目标的→不在表=no_cover 诚实不覆盖）
MODULE_MIG = {
    "tf.keras.experimental.CosineDecay": "tf.keras.optimizers.schedules.CosineDecay",
    "tf.keras.experimental.CosineDecayRestarts": "tf.keras.optimizers.schedules.CosineDecayRestarts",
    "tf.keras.callbacks.experimental.BackupAndRestore": "tf.keras.callbacks.BackupAndRestore",
    "tf.keras.layers.experimental.EinsumDense": "tf.keras.layers.EinsumDense",
    "tf.keras.layers.experimental.preprocessing.CenterCrop": "tf.keras.layers.CenterCrop",
    "tf.keras.layers.experimental.preprocessing.Rescaling": "tf.keras.layers.Rescaling",
    "tf.keras.layers.experimental.preprocessing.Resizing": "tf.keras.layers.Resizing",
    "tf.keras.layers.experimental.preprocessing.Normalization": "tf.keras.layers.Normalization",
    "tf.keras.layers.experimental.preprocessing.Hashing": "tf.keras.layers.Hashing",
    "tf.keras.layers.experimental.preprocessing.Discretization": "tf.keras.layers.Discretization",
    "tf.keras.layers.experimental.preprocessing.IntegerLookup": "tf.keras.layers.IntegerLookup",
    "tf.keras.layers.experimental.preprocessing.StringLookup": "tf.keras.layers.StringLookup",
    "tf.keras.layers.experimental.preprocessing.TextVectorization": "tf.keras.layers.TextVectorization",
    "tf.keras.layers.experimental.preprocessing.CategoryEncoding": "tf.keras.layers.CategoryEncoding",
    "tf.keras.layers.experimental.preprocessing.RandomContrast": "tf.keras.layers.RandomContrast",
    "tf.keras.layers.experimental.preprocessing.RandomCrop": "tf.keras.layers.RandomCrop",
    "tf.keras.layers.experimental.preprocessing.RandomFlip": "tf.keras.layers.RandomFlip",
    "tf.keras.layers.experimental.preprocessing.RandomHeight": "tf.keras.layers.RandomHeight",
    "tf.keras.layers.experimental.preprocessing.RandomRotation": "tf.keras.layers.RandomRotation",
    "tf.keras.layers.experimental.preprocessing.RandomTranslation": "tf.keras.layers.RandomTranslation",
    "tf.keras.layers.experimental.preprocessing.RandomWidth": "tf.keras.layers.RandomWidth",
    "tf.keras.layers.experimental.preprocessing.RandomZoom": "tf.keras.layers.RandomZoom",
}


def apply_module_mig(src, api):
    """R-MODULE-MIG：API 前缀全链改写（tf.keras.experimental.X(...) → tf.keras.optimizers...）。"""
    new = MODULE_MIG.get(api)
    if not new:
        return None

    class R(ast.NodeTransformer):
        hits = 0

        def visit_Attribute(self, node):
            self.generic_visit(node)
            full = _call_name(node)
            if full and full.lower() == api.lower():
                R.hits += 1
                parts = new.split(".")
                n = ast.Name(id=parts[0], ctx=ast.Load())
                for p in parts[1:]:
                    n = ast.Attribute(value=n, attr=p, ctx=ast.Load())
                return ast.copy_location(n, node)
            return node

    tree = ast.fix_missing_locations(R().visit(ast.parse(src)))
    return ast.unparse(tree) if R.hits else None


def apply_rename_call(src, api, err):
    """R-RENAME：module 'M' has no attribute 'f'. Did you mean: 'C'? → M.f(args) → M.C(...)
    （K3 函数式 loss/metric 改名——形态分歧（函数→类）由 smoke 验证决定是否需要包调用）。"""
    m = re.search(r"module '([^']+)' has no attribute '(\w+)'\. Did you mean: '(\w+)'", err)
    if not m:
        return None
    mod, old, sug = m.group(1), m.group(2), m.group(3)
    # 报错里 mod 是 K3 内部重写路径（keras._tf_keras.keras.losses）≠ 脚本调用链
    # （tf.keras.losses）——按尾两段匹配（mod 尾段.old），替换目标=脚本链同位改尾段
    mod_tail = mod.rsplit(".", 1)[-1]
    tree = ast.parse(src)
    hits = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            full = (_call_name(node.func) or "")
            parts = full.rsplit(".", 2)
            if len(parts) >= 2 and parts[-1].lower() == old.lower() \
                    and parts[-2].lower() == mod_tail.lower():
                new_full = ".".join(parts[:-1]) + "." + sug
                n = None
                for p in new_full.split("."):
                    n = ast.Name(id=p, ctx=ast.Load()) if n is None else \
                        ast.Attribute(value=n, attr=p, ctx=ast.Load())
                node.func = ast.copy_location(n, node.func)
                # 函数→类形态（old 小写函数、sug 首字母大写类）：类构造后调用
                # （kl_divergence(y,p) → KLDivergence()(y,p)——把 y 当构造参数会炸，smoke 实锤）
                if old[:1].islower() and sug[:1].isupper():
                    node.func = ast.Call(func=node.func, args=[], keywords=[])
                hits += 1
    return ast.unparse(ast.fix_missing_locations(tree)) if hits else None


def apply_reduction_del(src, api, err):
    """R-REDUCTION-DEL：reduction=tf.keras.losses.Reduction.AUTO 被 K3 拒 → 删该 kwarg
    （2.10 的 AUTO 实际行为=K3 默认 sum_over_batch_size，删除即回默认——MSE no-reduction 探明 ok）。"""
    if "reduction" not in (err or ""):
        return None
    tree = ast.parse(src)
    hits = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for kw in list(node.keywords):
                if kw.arg == "reduction":
                    v = ast.unparse(kw.value) if hasattr(ast, "unparse") else ""
                    if "AUTO" in v or "auto" in v:
                        node.keywords.remove(kw)
                        hits += 1
    return ast.unparse(tree) if hits else None


def classify_and_fix(src, api, short, err):
    if "Did you mean" in (err or "") and "has no attribute" in (err or ""):
        fixed = apply_rename_call(src, api, err)
        if fixed:
            return ["R-RENAME"], fixed, None
    if "reduction" in (err or "") and "Invalid value" in (err or ""):
        fixed = apply_reduction_del(src, api, err)
        if fixed:
            return ["R-REDUCTION-DEL"], fixed, None
    if "has no attribute" in (err or ""):
        fixed = apply_module_mig(src, api)
        if fixed:
            return ["R-MODULE-MIG"], fixed, None
    return [], None, ("no mechanical rule covers this failure "
                      "(removed-without-replacement / method-level / data-domain family)")


# ---------------- 度量（动态白名单：Did-you-mean 建议 + MODULE_MIG 运行时构造） ----------------

def _mig_whitelist_tf(item):
    tgt = item["api"].rsplit(".", 1)[-1].lower()
    wl = {tgt: set() for _ in (0,)}
    wl[tgt] = set()
    sug = None
    m = re.search(r"Did you mean: '(\w+)'", item["err"])
    if m:
        base = item["api"].rsplit(".", 1)[0]
        sug = base + "." + m.group(1)
    mig = MODULE_MIG.get(item["api"])
    for cand in (sug, mig):
        if cand:
            wl[tgt].add(cand.lower())
    return wl


import harness_t as _HT
import harness_t as _HTMOD  # noqa: F811（torch_preserved 的 MIG_WHITELIST 动态覆盖）


def preserved_tf(orig_src, cand_src, item):
    wl = _mig_whitelist_tf(item)
    old = _HTMOD.MIG_WHITELIST
    _HTMOD.MIG_WHITELIST = wl
    try:
        m = _HTMOD.torch_preserved(orig_src, cand_src, item["api"])
    finally:
        _HTMOD.MIG_WHITELIST = old
    # R-REDUCTION-DEL 合法删除：reduction（报错点名族）由 drop_ok 兜——torch_preserved
    # 的 drop_ok 硬编码 verbose/upper/data_source，tf 版补 reduction
    if m.get("kwargs_removed") == ["reduction"] and m.get("api_ok_contract") \
            and not m.get("kwargs_added") and not m.get("value_changed"):
        m["contract_pres"] = True
        m["_tf_granted"] = "reduction-arg-named-by-error"
    return m


# ---------------- A/B/C 臂 ----------------

SYS_DELTA = ("You are a senior TensorFlow/Keras repair expert. You only return the fixed "
             "complete code. No natural language or explanation is allowed.")
MAXTOK = 1500
import time
import shutil


def _write_cand(arm, item, att, text):
    dst = os.path.join(TA, f"out_{arm.lower()}", item["id"].replace("|", "_") + f"_a{att}.py")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    open(dst, "w", encoding="utf-8").write(text)
    return dst


def _judge(orig, cand_text, item, dst):
    status, tail, wall = replay_219(dst)
    size = os.path.getsize(dst)
    m = preserved_tf(orig, cand_text, item)
    m["cand_bytes"] = size
    if size == 0:
        m["empty"] = True
    m["status"] = status
    return status, tail, m


def arm_a(item, log):
    orig = open(item["src"], encoding="utf-8").read()
    cur, err = orig, item["err"]
    for att in range(1, 4):
        user = (f"The following Python script fails when executed with TensorFlow 2.19. Fix it so "
                f"it runs successfully. Return ONLY the fixed complete script.\n\nERROR:\n{err}"
                f"\n\nSCRIPT:\n{cur}")
        t0 = time.time()
        try:
            out, usage, model = call_llm(SYS_DELTA, user, max_tokens=MAXTOK)
        except Exception as e:
            log.update({"status": "llm_error", "err": str(e)[:200]})
            return
        llm_s = round(time.time() - t0, 1)
        cand = strip_code_fence(out)
        dst = _write_cand("A", item, att, cand)
        status, tail, m = _judge(orig, cand, item, dst)
        log.setdefault("attempts", []).append(
            {"att": att, "llm_s": llm_s, "out_bytes": m["cand_bytes"], "status": status})
        if status == "ok":
            log.update({"status": "ok", "runs": True, "attempts_used": att,
                        "empty": m["empty"], "guarded": m["guarded"],
                        "api_ok_strict": m["api_ok_strict"], "api_ok_contract": m["api_ok_contract"],
                        "kwargs_removed": m["kwargs_removed"], "kwargs_added": m["kwargs_added"],
                        "value_changed": m["value_changed"],
                        "preserved_strict": m["strict_pres"], "preserved_contract": m["contract_pres"],
                        "preserved": m["strict_pres"], "llm_model": model})
            return
        err = tail
    log.update({"status": "still_invalid", "runs": False, "attempts_used": 3})


def fix_pipeline_tf(item, arm="B"):
    src = open(item["src"], encoding="utf-8").read()
    rules, fixed, _ = classify_and_fix(src, item["api"], item["short"], item["err"])
    if not rules:
        _, _, not_auto = classify_and_fix(src, item["api"], item["short"], item["err"])
        return [], None, "no_rule", not_auto, None
    dst = _write_cand(arm, item, 1, fixed)
    status, tail, wall = replay_219(dst)
    return rules, fixed, status, tail, dst


def arm_b(item, log):
    orig = open(item["src"], encoding="utf-8").read()
    rules, fixed, status, tail, dst = fix_pipeline_tf(item)
    if not rules:
        log.update({"status": "not_auto", "runs": False, "reason": tail})
        return
    m = preserved_tf(orig, fixed, item)
    log.update({"status": "ok" if status == "ok" else "still_invalid", "runs": status == "ok",
                "rules": rules, "fail_tail": "" if status == "ok" else tail[-300:],
                "api_ok_strict": m["api_ok_strict"], "api_ok_contract": m["api_ok_contract"],
                "kwargs_removed": m["kwargs_removed"], "kwargs_added": m["kwargs_added"],
                "value_changed": m["value_changed"], "guarded": m["guarded"], "empty": m["empty"],
                "preserved_strict": m["strict_pres"], "preserved_contract": m["contract_pres"],
                "preserved": m["strict_pres"] and status == "ok"})


def arm_c(item, log):
    orig = open(item["src"], encoding="utf-8").read()
    rules, fixed, status, tail, dst = fix_pipeline_tf(item, "C")
    if rules:  # 机械类：规则直接吃 + 契约验证
        m = preserved_tf(orig, fixed, item)
        pres = m["contract_pres"] and status == "ok"
        log.update({"status": "ok" if pres else ("contract_violation" if status == "ok"
                                                 else "still_invalid"),
                    "runs": status == "ok", "rules": rules, "via": "rule",
                    "preserved": pres, "preserved_contract": m["contract_pres"],
                    "preserved_strict": m["strict_pres"], "guarded": m["guarded"],
                    "empty": m["empty"], "kwargs_removed": m["kwargs_removed"],
                    "kwargs_added": m["kwargs_added"], "value_changed": m["value_changed"],
                    "fail_tail": "" if status == "ok" else tail[-300:]})
        return
    # 残渣：契约内 LLM
    sys_c = SYS_DELTA + " You are repairing under a strict contract."
    for att in range(1, 4):
        user = (f"Fix the failing TensorFlow script under this CONTRACT:\n"
                f"1. The tested API call must remain: keep the same callee and the same arguments, "
                f"except the minimal change implicated by the error (an argument named by the "
                f"error may be removed; an officially documented migration or the error message's "
                f"suggested replacement may be applied).\n"
                f"2. Do NOT replace the test with a different test: no new model, no try/except "
                f"that swallows the failure, no guard branches, no changing the test's purpose.\n"
                f"3. Return ONLY the fixed complete script.\n\nERROR:\n{item['err']}"
                f"\n\nSCRIPT:\n{orig}")
        t0 = time.time()
        try:
            out, usage, model = call_llm(sys_c, user, max_tokens=MAXTOK)
        except Exception as e:
            log.update({"status": "llm_error", "err": str(e)[:200]})
            return
        llm_s = round(time.time() - t0, 1)
        cand = strip_code_fence(out)
        dst = _write_cand("C", item, att + 1, cand)
        status, tail, m = _judge(orig, cand, item, dst)
        pres = m["contract_pres"] and status == "ok"
        log.setdefault("attempts", []).append(
            {"att": att, "llm_s": llm_s, "out_bytes": m["cand_bytes"], "status": status,
             "preserved": pres})
        if pres:
            log.update({"status": "ok", "runs": True, "preserved": True, "via": "llm_contract",
                        "attempts_used": att, "llm_model": model, "guarded": m["guarded"],
                        "empty": m["empty"]})
            return
        if status == "ok" and not pres:
            log["contract_violation_seen"] = True
    log.update({"status": "refused_after_attempts", "runs": False, "preserved": False})


ARMS = {"A": arm_a, "B": arm_b, "C": arm_c}


def main(only_arm=None, only_id=None):
    results = {"meta": {"started": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "llm_endpoint": "cc-switch 127.0.0.1:15721 (upstream glm-5.3)",
                        "axis": "tf 2.10.1 -> 2.19.1+K3.9 (TitanFuzz codex_tf_seeds)",
                        "corpus": "231 true-drift (219 invalid ∧ 210 ok)"}}
    if os.path.exists(RESULTS):
        results = json.load(open(RESULTS, encoding="utf-8"))
    results.setdefault("records", {})
    items = load_items()
    print(f"items: {len(items)}", flush=True)
    for arm in ([only_arm] if only_arm else ["B", "A", "C"]):
        for item in items:
            if only_id and only_id not in item["id"]:
                continue
            key = f"{arm}|{item['id']}"
            if key in results["records"] and results["records"][key].get("status"):
                continue
            log = {"arm": arm, "api": item["api"], "t_start": time.strftime("%H:%M:%S")}
            t0 = time.time()
            try:
                ARMS[arm](item, log)
            except Exception as e:
                import traceback
                log.update({"status": "harness_error", "err": f"{type(e).__name__}: {e}"[:300],
                            "tb": traceback.format_exc()[-500:]})
            log["wall_s"] = round(time.time() - t0, 1)
            results["records"][key] = log
            save_json_atomic(RESULTS, results)
            print(f"[{key}] {log.get('status')} runs={log.get('runs')} "
                  f"pres={log.get('preserved')} sP={log.get('preserved_strict')} "
                  f"cP={log.get('preserved_contract')} ({log['wall_s']}s)", flush=True)
    print("\n===== SUMMARY (live) =====", flush=True)
    for arm in ["A", "B", "C"]:
        recs = [r for k, r in results["records"].items() if k.startswith(arm + "|")]
        n = len(recs)
        runs = sum(1 for r in recs if r.get("runs"))
        pres = sum(1 for r in recs if r.get("preserved"))
        print(f"{arm}: n={n} runs={runs} ({runs/max(n,1)*100:.0f}%) pres={pres}", flush=True)

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ("A", "B", "C"):
        main(*(sys.argv[1:2]), *(sys.argv[2:3] or [None]))
    else:
        items = load_items()
        import collections
        print(f"真漂移 items: {len(items)}")
        print(dict(collections.Counter(i["api"] for i in items).most_common(30)))
