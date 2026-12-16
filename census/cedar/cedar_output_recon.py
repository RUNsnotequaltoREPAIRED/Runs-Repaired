# -*- coding: utf-8 -*-
r"""输出对账器（纯函数族，三指标③）：源端(TF2.1)观测版原调用 vs 目标端(K3)观测版。
发现 R-行为变更类隐藏失效——重放 ok 但输出漂移的脚本。
观测版改写：末行调用 → _r = <调用>; print(数值)。比对 rtol=1e-5/atol=1e-2（抄 EAGLE config）。
跑法分两步（源端/目标端各自子进程隔离，先源端后目标端避免 TF 并跑）：
  & <TOOLS>/py37-venv-tf21\Scripts\python.exe -u cedar_output_recon.py src
  & .\.venv\Scripts\python.exe  -u cedar_output_recon.py tgt
  & .\.venv\Scripts\python.exe  -u cedar_output_recon.py cmp   # 汇总比对
范围：phaseB_apis.json 的 tf.math/tf.nn/tf.image 纯函数族 ok 重放脚本。"""
import os, sys, json, glob, subprocess, re, ast

CORPUS = r".\tools\cedar_corpus\generated_input\args\tensorflow\2.1.0"
APIS_B = r".\tools\cedar_corpus\phaseB_apis.json"
REP = r".\tools\cedar_corpus\phaseA_replay_report.json"
OUTDIR = r".\tools\cedar_corpus\recon"
PY = sys.executable
MODE = sys.argv[1] if len(sys.argv) > 1 else "src"


def obs_script(src_path):
    """末行调用改观测版：_r = <call>; print 三段式（numpy 列表 / repr / 异常）。"""
    lines = open(src_path, encoding="utf-8").read().splitlines()
    call_i = None
    for i in range(len(lines) - 1, -1, -1):
        if lines[i].startswith(("tensorflow.", "tf.")) and not lines[i].startswith(("tensorflow_",)):
            call_i = i
            break
    if call_i is None:
        return None
    call = lines[call_i].rstrip()
    tail = lines[call_i + 1:]
    obs = [f"_r = {call}",
           "try:",
           "    _v = _r.numpy().tolist()",
           "    print('VAL', repr(_v))",
           "except Exception:",
           "    print('REP', repr(_r))"]
    return "\n".join(lines[:call_i] + obs + tail) + "\n"


def pure_fn_apis():
    sel = json.load(open(APIS_B, encoding="utf-8"))
    return set(sel.get("tf.math", []) + sel.get("tf.nn", []) + sel.get("tf.image", []))


def ok_scripts():
    rep = json.load(open(REP, encoding="utf-8"))
    pf = pure_fn_apis()
    out = []
    for api, rec in rep.items():
        if api not in pf:
            continue
        for s in rec["scripts"]:
            if s["status"] == "ok":
                out.append((api, s["script"]))
    return out


def run_side(side):
    sub = os.path.join(OUTDIR, side)
    os.makedirs(sub, exist_ok=True)
    outf = os.path.join(OUTDIR, f"{side}_results.json")
    done = json.load(open(outf, encoding="utf-8")) if os.path.exists(outf) else {}
    for api, base in ok_scripts():
        if api in done and base in done[api]:
            continue
        src = os.path.join(CORPUS, api, base + ".py")
        code = obs_script(src)
        if code is None:
            continue
        f = os.path.join(sub, (api + "__" + base + ".py").replace(".", "_"))
        open(f, "w", encoding="utf-8").write(code)
        try:
            r = subprocess.run([PY, f], capture_output=True, text=True, timeout=90)
            val = (r.stdout or "").strip().splitlines()
            out_line = next((l for l in val if l.startswith(("VAL", "REP"))), "")
            done.setdefault(api, {})[base] = {"out": out_line[:2000],
                                              "rc": r.returncode}
        except subprocess.TimeoutExpired:
            done.setdefault(api, {})[base] = {"out": "", "rc": -99}
        json.dump(done, open(outf, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"[{side}] done apis:", len(done), "scripts:", sum(len(v) for v in done.values()))


def parse_val(line):
    if not line.startswith("VAL "):
        return None, line[4:] if line.startswith("REP ") else None
    try:
        return ast.literal_eval(line[4:]), None
    except Exception:
        return None, line[4:]


def cmp_sides():
    import numpy as np
    src_r = json.load(open(os.path.join(OUTDIR, "src_results.json"), encoding="utf-8"))
    tgt_r = json.load(open(os.path.join(OUTDIR, "tgt_results.json"), encoding="utf-8"))
    both = [(a, b) for a in src_r for b in src_r[a] if b in tgt_r.get(a, {})]
    match, drift, fail = [], [], []
    for api, base in both:
        s, t = src_r[api][base], tgt_r[api][base]
        if not s["out"] or not t["out"]:
            fail.append((api, base, "empty_output"))
            continue
        sv, sr = parse_val(s["out"])
        tv, tr = parse_val(t["out"])
        if sv is None or tv is None:
            (match if (sr == tr and sr is not None) else drift).append(
                (api, base, f"rep {'==' if sr == tr else '!='}"))
            continue
        try:
            sa, ta = np.array(sv, dtype=object if any(isinstance(x, str) for x in str(sv)) else float), \
                     np.array(tv, dtype=object if any(isinstance(x, str) for x in str(tv)) else float)
            if sa.shape != ta.shape:
                drift.append((api, base, f"shape {sa.shape} vs {ta.shape}"))
                continue
            if np.allclose(sa.astype(float), ta.astype(float), rtol=1e-5, atol=1e-2, equal_nan=True):
                match.append((api, base, ""))
            else:
                drift.append((api, base, "numeric"))
        except (ValueError, TypeError):
            match.append((api, base, "")) if sv == tv else drift.append((api, base, "nonnum"))
    json.dump({"match": len(match), "drift": drift, "fail": fail},
              open(os.path.join(OUTDIR, "cmp_results.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"match={len(match)} drift={len(drift)} fail={len(fail)} / {len(both)}")
    for d in drift[:20]:
        print("  DRIFT", d)


if __name__ == "__main__":
    os.makedirs(OUTDIR, exist_ok=True)
    if MODE == "src" or MODE == "tgt":
        run_side(MODE)
    elif MODE == "cmp":
        cmp_sides()
