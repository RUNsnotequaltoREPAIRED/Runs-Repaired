# -*- coding: utf-8 -*-
r"""posthoc v2.2 前置：两台机器表。
① src_defaults.json：py37-venv-tf21（TF2.1 源端）introspect 全部 36 个语料 API 的
   构造签名默认值（口径 A 锚点：被删参数值==源端默认 → 删除=语义保持）。
② k3_params.json：K3.9 各 API 有效参数集（effective_kwargs 的 valid_params 过滤用）。
API 消失族（K3 无此属性）→ k3 侧记 null（候选必然 api_ok=False，无需追踪）。"""
import os, sys, json, subprocess, inspect

TA = r".\threearm"
PY37 = r"<TOOLS>/py37-venv-tf21\Scripts\python.exe"

sys.path.insert(0, TA)
import harness

APIS = sorted({i["api"] for i in harness.load_items() if i["kind"] == "cedar"})
print("APIs:", len(APIS), flush=True)

# ---- ① 源端默认值（py37 子进程，一次跑齐）----
PY37_CODE = r"""
import json, inspect, sys
apis = json.load(sys.stdin)
out = {}
import tensorflow as tf
for api in apis:
    try:
        obj = tf
        for part in api.split(".")[1:]:
            obj = getattr(obj, part)
        sig = inspect.signature(obj.__init__ if inspect.isclass(obj) else obj)
        defs = {}
        for name, p in sig.parameters.items():
            if p.default is not inspect.Parameter.empty:
                try:
                    json.dumps(p.default)
                    defs[name] = p.default
                except TypeError:
                    defs[name] = repr(p.default)
        out[api] = defs
    except Exception as e:
        out[api] = {"__error__": f"{type(e).__name__}: {e}"[:120]}
json.dump(out, sys.stdout)
"""
r = subprocess.run([PY37, "-c", PY37_CODE], input=json.dumps(APIS),
                   capture_output=True, text=True, timeout=600, encoding="utf-8")
if r.returncode != 0:
    print("PY37 FAIL:", r.stderr[-500:], flush=True)
    src_defaults = {}
else:
    src_defaults = json.loads(r.stdout)
json.dump(src_defaults, open(os.path.join(TA, "src_defaults.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print("src_defaults:", sum(1 for v in src_defaults.values() if "__error__" not in v), "ok /",
      len(src_defaults), flush=True)

# ---- ② K3 参数集（本进程，venv K3.9）----
# 路径别名归一：tf.keras.layers.gru→GRU、experimental.preprocessing.X→layers.X
ALIAS = {
    "tf.keras.layers.gru": "keras.layers.GRU",
    "tf.keras.layers.experimental.preprocessing.Normalization": "keras.layers.Normalization",
    "tf.keras.layers.experimental.preprocessing.PreprocessingLayer": "keras.layers.PreprocessingLayer",
    "tf.keras.layers.experimental.preprocessing.TextVectorization": "keras.layers.TextVectorization",
}
k3_params = {}
import importlib
for api in APIS:
    target = ALIAS.get(api)
    if not target:
        full = api
        if full.startswith("tf."):
            full = "tensorflow." + full[3:]
        target = full
    try:
        mod_name, attr = target.rsplit(".", 1)
        if mod_name.startswith("tensorflow.keras"):
            mod_name = mod_name.replace("tensorflow.keras", "keras", 1)
        mod = importlib.import_module(mod_name)
        obj = getattr(mod, attr)
        sig = inspect.signature(obj.__init__ if inspect.isclass(obj) else obj)
        k3_params[api] = sorted(sig.parameters)
    except Exception as e:
        k3_params[api] = None  # API 消失/unresolvable
json.dump(k3_params, open(os.path.join(TA, "k3_params_v22.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
n_ok = sum(1 for v in k3_params.values() if v)
print("k3_params:", n_ok, "ok /", len(k3_params), "(null=API 消失族)", flush=True)
miss = [a for a, v in k3_params.items() if not v]
print("k3 消失:", miss, flush=True)
# src 侧 error 的 API 也点名
src_err = [a for a, v in src_defaults.items() if "__error__" in v]
print("src error:", src_err, flush=True)
