# -*- coding: utf-8 -*-
r"""CEDAR Phase C 规则应用器 v1（1010 晚）：53 invalid → 确定性规则修复 → K3 重放验证。
规则（internal notes §2 模版 2.0）：
  R-arg    time_major=False 删 kwarg（K3 默认 batch-major，语义保持）——仅 False 自动可修
           time_major=True 需输入转置 → not_auto
  R-default pool_size 缺失 → setdefault((2,2))（K2.3 默认；v2 签名导出器跑完机器核对）
  R-type    np.uint64 → int（K3 isinstance(int) 校验）
  R-bounds  filters=0 → 拒绝即修复类（不修，如实记账）
修复=在 data 加载行后插入补丁行（最小 diff，一行一规则，带规则注释）；
原 .p 语料只读不动。产物：repaired\{api}\{script}.py + phaseC_repair_report.json。
报告 key 大小写映射：tf.keras.layers.gru 目录 = Phase A manifest 的 GRU（NTFS 不敏感坑）。"""
import os, json, subprocess, sys, time, pickle, collections

CORPUS = r".\tools\cedar_corpus\generated_input\args\tensorflow\2.1.0"
REPORT = r".\tools\cedar_corpus\phaseA_replay_report.json"
OUTDIR = r".\tools\cedar_corpus\repaired"
OUTREP = r".\tools\cedar_corpus\phaseC_repair_report.json"
PY = sys.executable

PATCH = {
    "R-arg": "data.pop('time_major', None)  # R-arg: kwarg removed in K3; False == K3 default (batch-major), semantics preserved",
    "R-type": ("def _rtype(v):\n"
               "    if isinstance(v, np.integer): return int(v)\n"
               "    if isinstance(v, tuple): return tuple(_rtype(x) for x in v)\n"
               "    return v\n"
               "data = {k: _rtype(v) for k, v in data.items()}  # R-type: K3 rejects numpy scalar args (nested)"),
}

# R-default：按 API 分派源端默认（v2 签名导出器机器核实，AvgPool 三家族）
RDEFAULT = {"AveragePooling1D": "2", "AveragePooling2D": "(2, 2)", "AveragePooling3D": "(2, 2, 2)"}


def rdefault_patch(api):
    for k, v in RDEFAULT.items():
        if k in api:
            return f"data.setdefault('pool_size', {v})  # R-default: K2.3 default, required in K3"
    return "data.setdefault('pool_size', (2, 2))  # R-default: K2.3 default, required in K3"


def load_p(script_path):
    """从脚本文本抠 .p 路径并 unpickle（.venv numpy 2.x 读 1.18 pickle，§3.5⑥ 已验证）。"""
    import re, numpy as np  # noqa
    m = re.search(r"open\('([^']+\.p)'", script_path)
    return pickle.load(open(m.group(1), "rb"))


def classify(api, script_path, sig):
    """返回 (rules:list, not_auto_reason:str|None)。"""
    import numpy as _np
    txt = open(script_path, encoding="utf-8").read()
    try:
        data = load_p(txt)
    except Exception as ex:
        return [], f"unpickle_fail: {ex}"
    keys = set(data.keys()) if isinstance(data, dict) else set()
    rules = []
    if "time_major" in keys:
        if not data["time_major"]:  # bool() 防 np.bool_
            rules.append("R-arg")
        else:
            return [], "not_auto: time_major=True needs input transpose"
    if "missing 1 required positional argument: 'pool_size'" in sig and "pool_size" not in keys:
        rules.append("R-default")
    if "pool_size" in sig and "uint64" in sig:
        ps = data.get("pool_size")
        if isinstance(ps, tuple) and any((int(x) if isinstance(x, _np.integer) else x) <= 0 for x in ps):
            return [], "reject_as_repair: pool_size contains non-positive value (K3 bounds check legitimate)"
        rules.append("R-type")
    if "strictly positive" in sig:
        return [], "reject_as_repair: K3 rejects filters=0 legitimately"
    if not rules:
        return [], f"unmatched_sig: {sig[:100]}"
    return rules, None


def make_repaired(api, base, rules):
    src = os.path.join(CORPUS, api, base + ".py")
    txt = open(src, encoding="utf-8").read()
    lines = txt.splitlines(keepends=True)
    ins_at = None
    for i, ln in enumerate(lines):
        if ln.startswith("data = pickle.load"):
            ins_at = i + 1
            break
    if ins_at is None:
        return None, "no data-load line"
    lines_map = {"R-arg": PATCH["R-arg"], "R-type": PATCH["R-type"],
                 "R-default": rdefault_patch(api)}
    patch = [l + "\n" for r in rules for l in lines_map[r].splitlines()]
    out = "".join(lines[:ins_at] + patch + lines[ins_at:])
    dst_dir = os.path.join(OUTDIR, api)
    os.makedirs(dst_dir, exist_ok=True)
    dst = os.path.join(dst_dir, base + ".py")
    open(dst, "w", encoding="utf-8").write(out)
    return dst, None


def replay(py_file, timeout=120):
    t0 = time.time()
    try:
        r = subprocess.run([PY, py_file], capture_output=True, text=True, timeout=timeout)
        return ("ok" if r.returncode == 0 else "still_invalid"), \
               (r.stderr or r.stdout or "")[-300:], round(time.time() - t0, 1)
    except subprocess.TimeoutExpired:
        return "timeout", "", round(time.time() - t0, 1)


def main():
    rep = json.load(open(REPORT, encoding="utf-8"))
    out = {"records": []}
    if os.path.exists(OUTREP):
        old = json.load(open(OUTREP, encoding="utf-8"))
        done = {r["script"] + "@" + r["api"] for r in old["records"]}
        out["records"] = [r for r in old["records"] if r["script"] + "@" + r["api"] in done]
    else:
        done = set()
    counters = collections.Counter()
    for api, rec in sorted(rep.items()):
        for s in rec["scripts"]:
            if s["status"] != "invalid" or s["script"] + "@" + api in done:
                continue
            base = s["script"]
            rules, not_auto = classify(api, os.path.join(CORPUS, api, base + ".py"), s["sig"])
            entry = {"api": api, "script": base, "sig": s["sig"][:120], "rules": rules,
                     "not_auto": not_auto, "diff_lines": len(rules)}
            try:
                data = load_p(open(os.path.join(CORPUS, api, base + ".py"), encoding="utf-8").read())
                entry["kwargs_before"] = sorted(data.keys())
                counters["kwargs_recorded"] += 1
            except Exception:
                entry["kwargs_before"] = None
            if rules:
                dst, err = make_repaired(api, base, rules)
                if dst:
                    status, tail, wall = replay(dst)
                    entry.update({"repair_status": status, "replay_tail": tail, "wall_s": wall,
                                  "repaired_path": dst})
                    counters["repair_" + status] += 1
                    # kwargs after：机械推演（R-arg 删 time_major / R-default 补 pool_size）
                    after = set(entry["kwargs_before"] or [])
                    if "R-arg" in rules:
                        after.discard("time_major")
                    if "R-default" in rules:
                        after.add("pool_size")
                    entry["kwargs_after"] = sorted(after)
                else:
                    entry["repair_status"] = "patch_fail"
                    entry["err"] = err
                    counters["repair_patch_fail"] += 1
            else:
                counters["not_auto"] += 1
            out["records"].append(entry)
            print(f"[{entry.get('repair_status', 'not_auto')}] {api}/{base[:16]} rules={rules} "
                  f"{not_auto or ''}", flush=True)
            json.dump(out, open(OUTREP, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    n = len(out["records"])
    auto = sum(1 for r in out["records"] if r["rules"])
    ok = sum(1 for r in out["records"] if r.get("repair_status") == "ok")
    out["summary"] = {"total": n, "auto_repairable": auto, "repaired_ok": ok,
                      "not_auto": sum(1 for r in out["records"] if r.get("not_auto")),
                      "counters": dict(counters)}
    json.dump(out, open(OUTREP, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\nSUMMARY: total={n} auto={auto} repaired_ok={ok} not_auto={out['summary']['not_auto']}")


if __name__ == "__main__":
    main()
