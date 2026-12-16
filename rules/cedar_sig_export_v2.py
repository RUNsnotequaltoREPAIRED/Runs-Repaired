# -*- coding: utf-8 -*-
r"""签名导出器 v2（两端可跑）：911+17 title → inspect.signature 捕参数名 + kind + default。
跑法：py37 端 → tf21_sig_v2.json；K3 端（.venv）→ k3_sig_v2.json。
R-default 规则机器源 = 源端有默认 && 目标端必填的参数集（v1 只有名字差集，漏了 default 面）。"""
import os, re, glob, json, inspect, warnings, sys
warnings.filterwarnings("ignore")

SRC = r".\tools\CEDAR\src"
OUT = sys.argv[1] if len(sys.argv) > 1 else r".\tools\cedar_corpus\tf21_sig_v2.json"
CONSTR_DIRS = [os.path.join(SRC, "all_constr", "tf2.1"),
               os.path.join(SRC, "EAGLE", "api_constraints", "tf_constr", "23")]

import tensorflow as tf


def resolve(title):
    obj = tf
    for part in title.split(".")[1:]:
        obj = getattr(obj, part, None)
        if obj is None:
            return None
    return obj


def ser_default(d):
    return {"has_default": True,
            "json": d if isinstance(d, (int, float, str, bool, type(None))) else repr(d),
            "repr": repr(d)}


seen, report = set(), {}
for d in CONSTR_DIRS:
    for y in sorted(glob.glob(os.path.join(d, "*.yaml"))):
        m = re.search(r"^title:\s*(\S+)", open(y, encoding="utf-8").read(), re.M)
        if not m:
            continue
        title = m.group(1)
        if title in seen:
            continue
        seen.add(title)
        obj = resolve(title)
        if obj is None:
            report[title] = {"status": "unresolvable"}
            continue
        try:
            sig = inspect.signature(obj)
        except (ValueError, TypeError):
            report[title] = {"status": "no_signature"}
            continue
        params = {}
        for name, p in sig.parameters.items():
            if name in ("self", "args", "kwargs"):
                continue
            ent = {"kind": str(p.kind).split(".")[0]}
            if p.default is inspect.Parameter.empty:
                ent["has_default"] = False
            else:
                try:
                    ent.update(ser_default(p.default))
                except Exception:
                    ent.update({"has_default": True, "repr": "<unserializable>"})
            params[name] = ent
        report[title] = {"status": "ok", "params": params}

n_ok = sum(1 for v in report.values() if v["status"] == "ok")
json.dump(report, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"{n_ok}/{len(report)} signatures (v2, defaults captured) -> {OUT}")
