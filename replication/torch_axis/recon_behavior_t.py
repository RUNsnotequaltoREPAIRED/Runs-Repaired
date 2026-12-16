# -*- coding: utf-8 -*-
r"""② 行为级输出对账（torch 轴四臂候选）：原脚本在 torch1.12 的 stdout（seed 注入）
vs 修复候选在 torch2.14 的 stdout。保意图从 AST 代理升到行为级。
RNG 前提已实测：manual_seed(0) 下 1.12/2.14 的 randn/rand 逐位一致（Philox 稳定）。
归类：exact / numeric_close（结构同+数值容差）/ complexified（eig 族官方迁移复数化）/
struct_diff（形状/长度变）/ content_diff（结构同数值大异=换数据或真漂移）/ no_output。
产物 recon_behavior_t.json。"""
import os, sys, json, re, subprocess, glob

TA = r".\threearm_torch"
PY1 = r".\.venv_torch1\Scripts\python.exe"
PY2 = r".\.venv_torch2\Scripts\python.exe"
SEED = "import torch; torch.manual_seed(0)\n"
sys.path.insert(0, TA)
import harness_t as H


def run_capture(py, path, timeout=90):
    """跑脚本（seed 前置由调用方决定），返回 (rc, stdout)。"""
    r = subprocess.run([py, path], capture_output=True, text=True, timeout=timeout,
                       cwd=r".", encoding="utf-8", errors="replace")
    return r.returncode, (r.stdout or "")


def staged(path, seed=True):
    """带 seed 的执行副本（不动原文件）。"""
    src = open(path, encoding="utf-8").read()
    tmp = path + ".seedrun.py"
    open(tmp, "w", encoding="utf-8").write((SEED if seed else "") + src)
    return tmp


NUM = re.compile(r"-?\d+\.?\d*(?:[eE][+-]?\d+)?")


def nums_of(txt):
    return [float(x) for x in NUM.findall(txt)]


def shape_sigs(txt):
    """结构签名：Size([...]) 序列 + 每行 token 数序列 + dtype 词。"""
    sizes = re.findall(r"Size\(\[([^\]]*)\]\)", txt)
    dtypes = re.findall(r"\b(float32|float64|int64|int32|uint8|bool|complex64|complex128)\b", txt)
    lines = [len(l.split()) for l in txt.strip().splitlines() if l.strip()]
    return {"sizes": sizes, "dtypes": sorted(set(dtypes)), "line_tokens": lines[:20]}


def close(a, b, rtol=1e-4, atol=1e-6):
    if len(a) != len(b):
        return False
    return all(abs(x - y) <= atol + rtol * max(abs(x), abs(y), 1e-12) for x, y in zip(a, b))


def classify(o_out, c_out):
    if not o_out.strip() and not c_out.strip():
        return "both_empty"
    if not c_out.strip():
        return "no_output"          # 换测试后零输出（D 臂预期形态）
    if not o_out.strip():
        return "orig_no_output"
    if o_out.strip() == c_out.strip():
        return "exact"
    # 复数化（eig 族官方迁移：实数模拟 → complex dtype/带 j 后缀）
    o_cplx = "j" in re.sub(r"[a-zA-Z_]+", "", o_out.replace("e-", "").replace("e+", ""))
    c_cplx = bool(re.search(r"complex\d+|\d\.?\d*e?-?\d*j\b", c_out))
    so, sc = shape_sigs(o_out), shape_sigs(c_out)
    if sc["dtypes"] != so["dtypes"] and any("complex" in d for d in sc["dtypes"]):
        return "complexified"
    if so["sizes"] and sc["sizes"] and so["sizes"] != sc["sizes"]:
        return "struct_diff"
    if so["sizes"] != sc["sizes"] or (so["line_tokens"] and sc["line_tokens"]
                                      and len(so["line_tokens"]) != len(sc["line_tokens"])):
        return "struct_diff"
    no, nc = nums_of(o_out), nums_of(c_out)
    if not no and not nc:
        return "text_diff" if o_out.strip() != c_out.strip() else "exact"
    if close(no, nc):
        return "numeric_close"
    if len(no) != len(nc):
        return "struct_diff"
    return "content_diff"


def main():
    ph = json.load(open(os.path.join(TA, "posthoc_torch.json"), encoding="utf-8"))
    gen = json.load(open(os.path.join(TA, "d_clusters_torch.json"), encoding="utf-8"))
    res = json.load(open(os.path.join(TA, "threearm_torch_results.json"),
                         encoding="utf-8"))["records"]
    items = {i["id"]: i for i in H.load_items()}

    # ---- 原脚本基准（torch1.12 + seed）----
    base_path = os.path.join(TA, "recon_orig_base.json")
    base = json.load(open(base_path, encoding="utf-8")) if os.path.exists(base_path) else {}
    for iid, it in sorted(items.items()):
        if iid in base:
            continue
        tmp = staged(it["src"])
        rc, out = run_capture(PY1, tmp)
        base[iid] = {"rc": rc, "out": out[-3000:]}
        H.save_json_atomic(base_path, base)
        os.remove(tmp)
        print(f"base [{iid}] rc={rc} len={len(out)}", flush=True)

    # ---- 候选对账（torch2.14 + seed）----
    out_path = os.path.join(TA, "recon_behavior_t.json")
    recon = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else {}
    for key, m in sorted(ph.items()):
        if key in recon:
            continue
        arm, iid = key.split("|", 1)
        cf = m.get("cand_file")
        if not cf or not os.path.exists(cf):
            recon[key] = {"verdict": "cand_missing"}
            continue
        tmp = staged(cf)
        rc, cout = run_capture(PY2, tmp)
        os.remove(tmp)
        b = base.get(iid, {})
        verdict = "orig_fail" if b.get("rc") != 0 else classify(b.get("out", ""), cout)
        recon[key] = {"verdict": verdict,
                      "cand_out_head": cout[:200], "orig_out_head": b.get("out", "")[:200]}
        H.save_json_atomic(out_path, recon)
        print(f"[{key}] {verdict}", flush=True)
    # D 臂（簇候选套用文件=判定口径同款，带 build_fixed_model() 行）
    for key, r in sorted(res.items()):
        if not key.startswith("D|") or key in recon or not r.get("runs"):
            continue
        iid = key.split("|", 1)[1]
        runf = os.path.join(TA, "out_d", f"run_{iid.replace('|', '_')}.py")
        if not os.path.exists(runf):
            continue
        tmp = staged(runf)
        rc, cout = run_capture(PY2, tmp)
        os.remove(tmp)
        b = base.get(iid, {})
        verdict = "orig_fail" if b.get("rc") != 0 else classify(b.get("out", ""), cout)
        recon[key] = {"verdict": verdict, "cand_out_head": cout[:200],
                      "orig_out_head": b.get("out", "")[:200]}
        H.save_json_atomic(out_path, recon)
        print(f"[{key}] {verdict}", flush=True)

    # ---- 汇总 ----
    import collections
    print("\n===== 行为对账汇总 =====")
    for arm in ["A", "B", "C", "D"]:
        rs = {k: v for k, v in recon.items() if k.startswith(arm + "|")}
        c = collections.Counter(v.get("verdict") for v in rs.values())
        n = len(rs)
        ok_run = sum(1 for v in rs.values() if v.get("verdict") not in
                     ("cand_missing", "orig_fail"))
        good = c.get("exact", 0) + c.get("numeric_close", 0)
        print(f"{arm}: judged={n}  exact={c.get('exact',0)} numeric_close={c.get('numeric_close',0)} "
              f"good={good}  complexified={c.get('complexified',0)} struct={c.get('struct_diff',0)} "
              f"content={c.get('content_diff',0)} no_out={c.get('no_output',0)} "
              f"other={dict((k,v) for k,v in c.items() if k in ('both_empty','text_diff','orig_no_output','cand_missing','orig_fail'))}")


if __name__ == "__main__":
    main()
