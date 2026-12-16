# -*- coding: utf-8 -*-
r"""对账第二轮甄别（v2，对齐 §20.2 两层甄别方法学）：struct_diff/content_diff 件做
归一化重比，把"合法形态变化"与"真行为漂移"分开。归一化：
①对象地址行剥除（<... at 0x...>）②bool 字面量 True/False ↔ 1/0 归一
③linalg 返回结构变剥包装：eig 数值=复数实部、lstsq/qr namedtuple 取字段
④grad None→tensor=前置代价单列（值仍可比）⑤namedtuple 字段头剥除。
产物 recon_behavior_v2.json + 终版行为等价率。"""
import os, sys, json, re

TA = r".\threearm_torch"
sys.path.insert(0, TA)
import harness_t as H
from recon_behavior_t import nums_of, close, staged, run_capture

PY1 = r".\.venv_torch1\Scripts\python.exe"
PY2 = r".\.venv_torch2\Scripts\python.exe"
NUM = re.compile(r"-?\d+\.?\d*(?:[eE][+-]?\d+)?")


def normalize(txt):
    """形态归一（保留语义可比性）。"""
    t = txt
    t = re.sub(r"at 0x[0-9a-fA-F]+", "at <addr>", t)              # 地址
    t = re.sub(r"\bTrue\b", "1", t)                                # bool 打印
    t = re.sub(r"\bFalse\b", "0", t)
    t = re.sub(r"tensor\(([^)]*)\)", r"\1", t)                     # tensor 包装
    t = re.sub(r"torch\.return_types\.\w+\(", "", t)               # namedtuple 头
    t = re.sub(r"(eigenvalues|eigenvectors|solution|QR|residuals|rank|singular_values)=", "", t)
    # 复数 a+0.j / a-0.j → a（实数语义等价；非零虚部保留供人工看）
    t = re.sub(r"(-?\d+\.?\d*(?:[eE][+-]?\d+)?)[+-]0\.?0*[eE]?[+-]?\d*j", r"\1", t)
    t = re.sub(r"[ \t]+", " ", t)
    return t


def rejudge(key, recon, base):
    v = recon[key]
    arm, iid = key.split("|", 1)
    ph = json.load(open(os.path.join(TA, "posthoc_torch.json"), encoding="utf-8"))
    m = ph.get(key, {})
    cf = m.get("cand_file")
    verdict = v.get("verdict")
    if verdict not in ("struct_diff", "content_diff"):
        return None
    # 重新拿全量输出（recon 只存了 head 200 字符，归一化比对要全文）
    otmp, ctmp = None, None
    o_out = base.get(iid, {}).get("out", "")
    c_out = ""
    if cf and os.path.exists(cf):
        ctmp = staged(cf)
        rc, c_out = run_capture(PY2, ctmp)
        os.remove(ctmp)
    on, cn = normalize(o_out), normalize(c_out)
    if on.strip() == cn.strip():
        return "form_equivalent"                     # 归一后逐字一致（含地址剥除件）
    no, nc = nums_of(on), nums_of(cn)
    # grad 前置族：原 None 候选有值=前置代价（数值可比性另判）
    is_grad = "clip_grad" in iid.lower() and not o_out.strip().replace("None", "").strip()
    if close(no, nc):
        return "grad_precondition_ok" if is_grad else "numeric_close_norm"
    if no and nc and len(no) == len(nc):
        return "content_diff_real"
    # linalg 族：官方迁移返回结构变，只比数值多重集（字段重排/子集）
    if any(k in iid.lower() for k in ("eig", "symeig", "lstsq", "qr", "matrix_rank")):
        from collections import Counter
        if Counter(round(x, 4) for x in no) == Counter(round(x, 4) for x in nc):
            return "linalg_multiset_eq"
        if set(round(x, 4) for x in no) & set(round(x, 4) for x in nc):
            return "linalg_partial_num"
    return "content_diff_real"


def main():
    recon = json.load(open(os.path.join(TA, "recon_behavior_t.json"), encoding="utf-8"))
    base = json.load(open(os.path.join(TA, "recon_orig_base.json"), encoding="utf-8"))
    out_path = os.path.join(TA, "recon_behavior_v2.json")
    v2 = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else {}
    for key in sorted(recon):
        if key in v2 or recon[key].get("verdict") not in ("struct_diff", "content_diff"):
            continue
        v2[key] = {"v1": recon[key]["verdict"], "v2": rejudge(key, recon, base)}
        H.save_json_atomic(out_path, v2)
        print(f"[{key}] {v2[key]['v1']} -> {v2[key]['v2']}", flush=True)
    # 终表
    import collections
    print("\n===== 行为对账 v2 终表 =====")
    for arm in ["A", "B", "C", "D"]:
        c = collections.Counter()
        n = 0
        for key, v in recon.items():
            if not key.startswith(arm + "|"):
                continue
            n += 1
            ver = v.get("verdict")
            if ver in ("struct_diff", "content_diff"):
                ver = v2.get(key, {}).get("v2", "?")
            c[ver] += 1
        good = c.get("exact", 0) + c.get("numeric_close", 0) + c.get("form_equivalent", 0) \
            + c.get("numeric_close_norm", 0) + c.get("linalg_multiset_eq", 0) \
            + c.get("grad_precondition_ok", 0)
        print(f"{arm}: n={n} 行为等价={good}({good/n*100:.0f}%)  "
              f"exact={c.get('exact',0)} form_eq={c.get('form_equivalent',0)} "
              f"num={c.get('numeric_close',0)+c.get('numeric_close_norm',0)} "
              f"linalg_ms={c.get('linalg_multiset_eq',0)} grad_ok={c.get('grad_precondition_ok',0)} "
              f"linalg_partial={c.get('linalg_partial_num',0)} real_diff={c.get('content_diff_real',0)} "
              f"no_out={c.get('no_output',0)} empty={c.get('both_empty',0)}")


if __name__ == "__main__":
    main()
