# -*- coding: utf-8 -*-
r"""torch 轴签名导出器（CEDAR sig_export_v2 的 torch 移植）。
跑法：
  torch1 源端： & .venv_torch1\Scripts\python.exe -I torch_sig_export.py
  torch2 目标端：& .venv_torch2\Scripts\python.exe -I torch_sig_export.py
API 全集 = titanfuzz repo data/torch_apis.txt（1593，ISSTA'23 RQ1 全量轴）。
输出：torch_axis\{torch1,torch2}_sig_v2.json（参数名+kind+default）。"""
import inspect
import json
import sys

import torch

API_LIST = r"tools\titanfuzz_repo\data\torch_apis.txt"
SIDE = sys.argv[1] if len(sys.argv) > 1 else ("torch1" if "1.12" in torch.__version__ else "torch2")
OUT = rf"torch_axis\{SIDE}_sig_v2.json"


def resolve(title):
    obj = torch
    for part in title.split(".")[1:]:
        obj = getattr(obj, part, None)
        if obj is None:
            return None
    return obj


def ser_default(d):
    return {"has_default": True,
            "json": d if isinstance(d, (int, float, str, bool, type(None))) else repr(d),
            "repr": repr(d)}


def parse_docstring_sig(obj):
    """torch C++ 绑定兜底：docstring 首行 'func(a, b, *, out=None) -> Tensor' 解析参数面。"""
    doc = getattr(obj, "__doc__", None)
    if not doc:
        return None
    first = doc.strip().splitlines()[0].strip()
    if "->" in first:  # 剥返回注解（含元组返回 "(Tensor, Tensor)"，不剥会污染参数面）
        first = first.split("->")[0].strip()
    if "(" not in first or ")" not in first:
        return None
    inner = first[first.index("(") + 1: first.rindex(")")]
    if "[" in inner or "]" in inner:  # torch 重载方括号记法，难以可靠解析
        return None
    params = {}
    for raw in inner.split(","):
        raw = raw.strip()
        if not raw or raw == "*":
            continue
        if raw.startswith("*"):  # *args/**kwargs/仅关键字分隔
            raw = raw.lstrip("*")
            if not raw:
                continue
        default = None
        has_default = False
        raw = raw.split(":")[0].strip()  # torch2 docstring 带类型注解 "input: Tensor"
        raw = raw.rstrip("?").strip()  # "out: Tensor(name?)" 的可选标记
        if not raw:
            continue
        if "=" in raw:
            raw, default = raw.split("=", 1)
            raw = raw.strip()
            has_default = True
        params[raw] = ({"kind": "positional_or_keyword", "has_default": has_default,
                        "doc_default": default.strip() or None} if has_default else
                       {"kind": "positional_or_keyword", "has_default": False})
    return params


report = {}
apis = [ln.strip() for ln in open(API_LIST, encoding="utf-8") if ln.strip()]
for title in apis:
    obj = resolve(title)
    if obj is None:
        report[title] = {"status": "unresolvable"}
        continue
    source = "inspect"
    try:
        sig = inspect.signature(obj)
    except (ValueError, TypeError):
        sig = None
    params = {}
    if sig is not None:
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
    else:
        doc_params = parse_docstring_sig(obj)
        if doc_params is None:
            report[title] = {"status": "no_signature"}
            continue
        params = doc_params
        source = "docstring"
    report[title] = {"status": "ok", "params": params, "source": source}

n_ok = sum(1 for v in report.values() if v["status"] == "ok")
n_unres = sum(1 for v in report.values() if v["status"] == "unresolvable")
n_nosig = sum(1 for v in report.values() if v["status"] == "no_signature")
json.dump(report, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"torch={torch.__version__} side={SIDE}: ok={n_ok} unresolvable={n_unres} "
      f"no_signature={n_nosig} / {len(report)} -> {OUT}")
