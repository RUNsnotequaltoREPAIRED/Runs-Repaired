# -*- coding: utf-8 -*-
r"""R-arg 候选重放验证器（两步法后半步）：sig_v2_rules.json 的 removed_args 候选
→ 源端默认值构造最小调用脚本 → K3 重放分类。
真删 = R-arg 规则实锤；ok = **kwargs 吸收假阳性；其他单列。
跑法：& .\.venv\Scripts\python.exe -u cedar_rarg_verify.py"""
import os, json, subprocess, sys, time

RULES = json.load(open(r".\tools\cedar_corpus\sig_v2_rules.json", encoding="utf-8"))
SIG21 = json.load(open(r".\tools\cedar_corpus\tf21_sig_v2.json", encoding="utf-8"))
OUTDIR = r".\tools\cedar_corpus\rarg_probe"
OUT = r".\tools\cedar_corpus\rarg_verified.json"
PY = sys.executable

# 源端无默认的必填参数典型值（构造最小调用用）
TYPICAL = {"filters": 4, "kernel_size": 3, "units": 8, "input_dim": 16, "output_dim": 8,
           "pool_size": (2, 2), "values": [1.0, 2.0], "y": [0, 1, 2], "text": "abc",
           "layer": None, "filename": "x", "rate": 0.5, "axis": -1, "num_words": 100,
           "input_shape": (16,), "shape": (4,), "dtype": "float32", "seed": 1,
           "iterations": 5, "learning_rate": 0.01, "depth": 1, "on_value": 1.0, "off_value": 0.0,
           "n": 50, "axes": (1,),
           "filepath": r"./tools/cedar_corpus/rarg_probe/_sm.keras",
           "x": "EXPR:tensorflow.constant([1.0, -2.0])",
           "cell": "EXPR:tensorflow.keras.layers.SimpleRNNCell(4)",
           "inputs": "EXPR:[tensorflow.ones((4, 8)), tensorflow.ones((4, 8))]",
           "model": "EXPR:tensorflow.keras.Sequential([tensorflow.keras.layers.Dense(4)])",
           "tensor": "EXPR:tensorflow.ones((4, 8))"}


def fmt(v):
    """EXPR: 前缀=原样代码注入；其余 repr。"""
    if isinstance(v, str) and v.startswith("EXPR:"):
        return v[5:]
    return repr(v)


def build_call(api, probe_param, probe_val):
    """构造最小调用：probe 参数用源端默认，其余必填参数用典型值兜底。"""
    params = SIG21[api]["params"]
    kwargs = []
    for name, ent in params.items():
        if name == probe_param:
            kwargs.append(f"{name}={fmt(probe_val)}")
        elif not ent.get("has_default"):
            if name in TYPICAL:
                kwargs.append(f"{name}={fmt(TYPICAL[name])}")
            else:
                return None, f"no typical for required '{name}'"
    return f"import tensorflow\ntensorflow.{api[3:]}({', '.join(kwargs)})", None


def classify(out):
    t = (out or "")[-600:]
    if "Unrecognized keyword argument" in t or "unexpected keyword argument" in t \
       or "has no attribute" in t or "got an unexpected keyword" in t:
        return "really_removed", t.strip().splitlines()[-1][:150] if t.strip() else ""
    if "__init__() missing" in t:
        return "probe_incomplete", t.strip().splitlines()[-1][:150]
    return "other_fail", (t.strip().splitlines()[-1][:150] if t.strip() else "EMPTY")


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    out = {}
    if os.path.exists(OUT):
        out = json.load(open(OUT, encoding="utf-8"))
    n = 0
    for api, r in sorted(RULES.items()):
        for param in r["removed_args"]:
            key = f"{api}::{param}"
            if key in out:
                continue
            src_def = SIG21[api]["params"].get(param, {})
            if src_def.get("has_default"):
                val = src_def.get("json", src_def.get("repr"))
                if not isinstance(val, (int, float, str, bool, type(None), tuple, list)):
                    val = TYPICAL.get(param, 1)
            else:
                val = TYPICAL.get(param, 1)
            code, err = build_call(api, param, val)
            if not code:
                out[key] = {"status": "skip", "reason": err}
                json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)  # 1215：skip 也要落账（此前漏存 1 条）
                print(f"[skip] {key} ({err})", flush=True)
                continue
            f = os.path.join(OUTDIR, key.replace("::", "__").replace(".", "_") + ".py")
            open(f, "w", encoding="utf-8").write(code)
            t0 = time.time()
            try:
                p = subprocess.run([PY, f], capture_output=True, text=True, timeout=60)
                if p.returncode == 0:
                    status, sig = "absorbed_ok", ""
                else:
                    status, sig = classify(p.stderr or p.stdout)
                out[key] = {"status": status, "sig": sig,
                            "wall_s": round(time.time() - t0, 1), "probe": code.splitlines()[1]}
            except subprocess.TimeoutExpired:
                out[key] = {"status": "timeout", "wall_s": round(time.time() - t0, 1)}
            n += 1
            print(f"[{out[key]['status']}] {key}", flush=True)
            json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    import collections
    cl = collections.Counter(v["status"] for v in out.values())
    print("\nSUMMARY:", dict(cl), "total:", len(out))


if __name__ == "__main__":
    main()
