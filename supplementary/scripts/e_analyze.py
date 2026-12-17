# -*- coding: utf-8 -*-
r"""补实验分析（1213）：E1 契约臂预算扫描 + 拒修三分 / E3 消融 / E7 重复运行 / E8 关思考 / muffin 块。
10 月的参照行（契约臂与自由修复臂 1,500 主条件）用与本脚本同一套审计代码重算，保证同式可比。
口径：
  Keras 事后审计 = posthoc_v22.judge_item（v4：调用点解析、不可追踪流向不算保持、删参落回默认值不算保持；
  strictA / contractB 双口径）+ posthoc_v22.guarded_call（AST 守卫）+ 文件判空；
  tf/torch = 运行时用 harness 的 preserved_tf / torch_preserved 记在每次尝试里的度量（与 agg 同式）；
  Keras 严格 331 口径 = 剔除 srcenv333_replay 里 rc!=0 的 2 个源端超时项。
产物：.\threearm\e_summary.json + 控制台 Markdown 表。
用法：& .\.venv\Scripts\python.exe -u e_analyze.py"""
import os, sys, json, collections, statistics

for _p in (r".\threearm", r".\threearm_torch", r".\threearm_tf"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import harness as HK
import harness_t as HT
import harness_tf as HTF
import posthoc_v22 as P

TA = r".\threearm"
J = lambda p: json.load(open(p, encoding="utf-8"))
CEDAR = {i["id"]: i for i in HK.load_items() if i["kind"] == "cedar"}
TFI = {i["id"]: i for i in HTF.load_items()}
TORI = {i["id"]: i for i in HT.load_items()}
TO = {k for k, v in J(os.path.join(TA, "srcenv333_replay.json"))["records"].items() if v["rc"] != 0}
OCT_C = {k[2:]: v for k, v in J(HK.RESULTS)["records"].items() if k.startswith("C|cedar") and v.get("attempts")}
OCT_CF = {k.split("|", 1)[1]: v for k, v in J(HTF.RESULTS)["records"].items() if k.startswith("C|") and v.get("attempts")}
OCT_CT = {k.split("|", 1)[1]: v for k, v in J(HT.RESULTS)["records"].items()
          if k.startswith("C|") and v.get("attempts") and not v.get("invalid")}
OCT_AF = {k.split("|", 1)[1]: v for k, v in J(HTF.RESULTS)["records"].items() if k.startswith("A|")}
OCT_AT = {k.split("|", 1)[1]: v for k, v in J(HT.RESULTS)["records"].items()
          if k.startswith("A|") and not v.get("invalid")}
SUMMARY = {}
AUDITS = {}          # f"{cond}|{item id}" → 逐件审计（自由修复臂 Keras 轴的新运行：a_r1 / a_r2 / a_nothink）
AUDITS_RUNS = {}     # cond → {items, terminal, complete}；complete 才允许进论文表
CAUDITS = {}         # f"{tag}|{item id}" → 契约臂逐件事后审计（oct1500 / c_nothink / c_b1500 / c_b8000 / x_b1500）


def is_blank(txt):
    return not any(l.strip() and not l.strip().startswith("#") for l in txt.splitlines())


def audit_k(it, path):
    if not path or not os.path.exists(path):
        return {"zero": False, "blank": False, "guard": None, "vA": "missing", "vB": "missing",
                "api_ok": None, "deldefault": False}
    txt = open(path, encoding="utf-8", errors="replace").read()
    try:
        vA, vB, det = P.judge_item(it, txt)      # 1214 v4：调用点解析 + 删参落回默认值不算保持
    except Exception as e:
        vA, vB, det = "error", "error", {"err": str(e)[:80]}
    gone = det.get("rm_gone") or {}
    return {"zero": os.path.getsize(path) == 0, "blank": is_blank(txt), "guard": bool(P.guarded_call(txt, it["api"])),  # 1214 v3：AST 守卫
            "vA": vA, "vB": vB, "api_ok": det.get("api_ok"),
            "deldefault": any(not ok for ok in gone.values())}


def empty_att(a, aud=None):
    """一次尝试是否空候选：Keras 用文件审计（0 字节或纯空白/注释）；tf/torch 用记录里的 out_bytes/empty。"""
    if aud is not None:
        return bool(aud["zero"] or aud["blank"])
    return a.get("out_bytes") == 0 or bool(a.get("empty"))


def remeasure(axis, it, att):
    """tf/torch 12 月记录里的 strict/contract/guarded 是运行时（度量 v1）记下的；
    1215 起按度量 v2（全调用、值级白名单、守卫对齐 Keras 轴）对候选文件重判，与 10 月的 posthoc 同口径。"""
    p = att.get("cand")
    if not p or not os.path.exists(p):
        return att
    try:
        cand = open(p, encoding="utf-8", errors="replace").read()
        orig = open(it["src"], encoding="utf-8").read()
        m = HTF.preserved_tf(orig, cand, it) if axis == "tf" else HT.torch_preserved(orig, cand, it["api"], err=it["err"])
    except Exception:
        return att
    att = dict(att)
    att.update({"strict_pres": bool(m.get("strict_pres")), "contract_pres": bool(m.get("contract_pres")),
                "guarded": bool(m.get("guarded")), "empty": bool(m.get("empty")) or bool(att.get("empty"))})
    return att


def load(exp):
    p = os.path.join(TA, f"e_results_{exp}.json")
    if not os.path.exists(p):
        return {}
    return J(p)["records"]


def by_cond(records, axis):
    out = collections.defaultdict(dict)
    for k, v in records.items():
        if v.get("axis") == axis:
            out[v["cond"]][v["id"]] = v
    return out


# ============ 契约臂（Keras）：预算扫描 + 拒修三分 ============

def keras_contract_rows(table, idset=None):
    """table: {iid: rec}。返回 {iid: {rec, audits}}；10 月记录补候选路径。"""
    rows = {}
    for iid, rec in table.items():
        if idset is not None and iid not in idset:
            continue
        it = CEDAR.get(iid)
        if not it:
            continue
        audits = []
        for a in rec.get("attempts", []):
            path = a.get("cand") or os.path.join(TA, "out_c", iid.replace("|", "_") + f"_a{a.get('att')}.py")
            audits.append(audit_k(it, path))
        rows[iid] = {"rec": rec, "audits": audits}
    return rows


def keras_contract_stats(rows, tag=None):
    """tag 给出时把逐件事后审计记入 CAUDITS（键 f"{tag}|{iid}"）：论文 §8.4 干净池（10 月 42 / 关思考 52 / 消融 33）
    的逐件可复算材料（V2 核验：此前只有聚合数，12 月契约臂条件的逐件判定未落盘）。"""
    s = collections.Counter({k: 0 for k in (
        "n", "attempts", "empty_att", "zero_att", "maxtok_calls", "out_tok", "accepted", "acc_contract",
        "acc_strict", "acc_guard", "false_success", "refused", "ref_any_empty", "ref_gate_strict",
        "ref_nothing", "ref_no_admissible", "ref_no_admissible_sawempty", "ref_no_admissible_ranok")})
    cls = {}
    for iid, r in rows.items():
        if iid in TO:
            continue
        rec, audits, atts = r["rec"], r["audits"], r["rec"].get("attempts", [])
        s["n"] += 1
        s["attempts"] += len(atts)
        s["empty_att"] += sum(empty_att(a, x) for a, x in zip(atts, audits))
        s["zero_att"] += sum(1 for x in audits if x["zero"])
        s["maxtok_calls"] += sum(1 for a in atts if a.get("stop_reason") == "max_tokens")
        s["think_leak"] += sum(1 for a in atts if (a.get("thinking_chars") or 0) > 0)
        s["out_tok"] += sum((a.get("out") or 0) for a in atts)
        accepted = bool(rec.get("runs"))  # 论文口径：契约臂"接受"=runs True（10 月含 17 件旧版 contract_violation 状态）
        run_ok = [x for a, x in zip(atts, audits) if a.get("status") == "ok"]
        gate_strict = bool(run_ok and run_ok[-1]["vB"] == "preserved" and not run_ok[-1]["guard"])
        if tag:
            last_run = run_ok[-1] if run_ok else None
            CAUDITS[f"{tag}|{iid}"] = {
                "accepted": accepted, "gate_strict": (not accepted) and gate_strict,
                "attempts": [{"att": a.get("att"), "ran": a.get("status") == "ok", "zero": x["zero"],
                              "blank": x["blank"], "guard": bool(x["guard"]), "vA": x["vA"], "vB": x["vB"],
                              "deldefault": bool(x.get("deldefault"))}
                             for a, x in zip(atts, audits)],
                "last_run": (None if last_run is None else
                             {"vA": last_run["vA"], "vB": last_run["vB"], "guard": bool(last_run["guard"]),
                              "deldefault": bool(last_run.get("deldefault"))})}
        if accepted:
            s["accepted"] += 1
            last = audits[max(len(atts) - 1, 0)] if audits else {"vB": "missing", "vA": "missing", "guard": None}
            s["acc_contract"] += last["vB"] == "preserved"
            s["acc_strict"] += last["vA"] == "preserved"
            s["acc_guard"] += bool(last["guard"])
            s["false_success"] += last["vB"] != "preserved"
            cls[iid] = "accepted"
            continue
        s["refused"] += 1
        saw_empty = any(empty_att(a, x) for a, x in zip(atts, audits))
        s["ref_any_empty"] += saw_empty
        # 闸门过严 = 最后一次跑通的候选事后判契约干净且无守卫（与 posthoc v2.2 的候选取法同式：论文的干净池；
        # 1214 v4：与第五臂 a_stats 同口径扣除守卫——此前漏扣，c_nothink / E3 的干净池混入 Type-4 守卫空操作）
        if gate_strict:
            s["ref_gate_strict"] += 1
            cls[iid] = "gate_strict"
        elif all(empty_att(a, x) for a, x in zip(atts, audits)):
            s["ref_nothing"] += 1
            cls[iid] = "proposer_nothing"
        else:
            s["ref_no_admissible"] += 1
            cls[iid] = "no_admissible"
            s["ref_no_admissible_sawempty"] += saw_empty
            s["ref_no_admissible_ranok"] += bool(run_ok)
    return dict(s), cls


def tf_contract_stats(table, oct_mode=False, axis="tf"):
    s = collections.Counter({k: 0 for k in (
        "n", "attempts", "empty_att", "maxtok_calls", "out_tok", "accepted", "acc_contract", "acc_strict",
        "acc_guard", "false_success", "refused", "ref_nothing", "ref_no_admissible",
        "ref_no_admissible_sawempty", "ref_no_admissible_ranok")})
    cls = {}
    for iid, rec in table.items():
        atts = rec.get("attempts", [])
        if not oct_mode:
            it = (TFI if axis == "tf" else TORI).get(iid)
            if it:
                atts = [remeasure(axis, it, a) for a in atts]
        s["n"] += 1
        s["attempts"] += len(atts)
        s["empty_att"] += sum(empty_att(a) for a in atts)
        s["maxtok_calls"] += sum(1 for a in atts if a.get("stop_reason") == "max_tokens")
        s["think_leak"] += sum(1 for a in atts if (a.get("thinking_chars") or 0) > 0)
        s["out_tok"] += sum((a.get("out") or 0) for a in atts)
        accepted = bool(rec.get("runs"))
        if accepted:
            s["accepted"] += 1
            last = atts[len(atts) - 1] if atts else {}
            if oct_mode:
                s["acc_contract"] += 1
            else:
                s["acc_contract"] += bool(last.get("contract_pres"))
                s["acc_strict"] += bool(last.get("strict_pres"))
                s["acc_guard"] += bool(last.get("guarded"))
                s["false_success"] += not last.get("contract_pres")
            cls[iid] = "accepted"
            continue
        s["refused"] += 1
        if all(empty_att(a) for a in atts):
            s["ref_nothing"] += 1
            cls[iid] = "proposer_nothing"
        else:
            s["ref_no_admissible"] += 1
            cls[iid] = "no_admissible"
            s["ref_no_admissible_sawempty"] += any(empty_att(a) for a in atts)
            s["ref_no_admissible_ranok"] += any(a.get("status") == "ok" for a in atts)
    return dict(s), cls


def pct(a, b):
    return f"{a} ({a / b * 100:.0f}%)" if b else f"{a}"


def a_stats(idset, get):
    """自由修复臂在给定件集上的审计（严格 331 口径）。get(iid) → None(未接受) 或
    dict(empty, guard, contract, strict)。clean = 契约干净 ∧ 非空 ∧ 无守卫。"""
    c = collections.Counter()
    clean = set()
    for iid in idset:
        if iid in TO:
            continue
        c["n"] += 1
        g = get(iid)
        if g is None:
            continue
        c["runs"] += 1
        c["empty"] += bool(g["empty"])
        c["guard"] += bool(g["guard"])
        if g["empty"] or g["guard"]:
            continue
        c["net"] += 1
        c["strict"] += bool(g["strict"])
        if g["contract"]:
            c["clean"] += 1
            clean.add(iid)
        else:
            c["violating"] += 1
    return c, clean


def get_keras_oct(ph_main):
    def get(iid):
        v = ph_main.get(iid)
        if not v:
            return None
        return {"empty": v["empty"], "guard": bool(v["guard"]),
                "contract": v["verdictB"] == "preserved", "strict": v["verdictA"] == "preserved"}
    return get


def get_keras_new(tab):
    def get(iid):
        v = tab.get(iid)
        if not v or not v.get("runs"):
            return None
        x = audit_k(CEDAR[iid], v["attempts"][-1]["cand"])
        return {"empty": x["zero"] or x["blank"], "guard": bool(x["guard"]),
                "contract": x["vB"] == "preserved", "strict": x["vA"] == "preserved"}
    return get


def get_tf_oct():
    rows = J(r".\threearm_tf\agg_tf.json")["A"]["rows"]

    def get(iid):
        r = rows.get("A|" + iid)
        if not r or not r.get("runs"):
            return None
        return {"empty": r["empty"], "guard": r["guarded"], "contract": r["contract"], "strict": r["strict"]}
    return get


def get_torch_oct():
    rows = J(r".\threearm_torch\agg_torch.json")["A"]["rows"]

    def get(iid):
        r = rows.get("A|" + iid)
        if not r or not r.get("runs"):
            return None
        return {"empty": r["empty"], "guard": r["guarded"], "contract": r["contract"], "strict": r["strict"]}
    return get


def get_new(tab, axis="tf"):
    def get(iid):
        v = tab.get(iid)
        if not v or not v.get("runs") or not v.get("attempts"):
            return None
        it = (TFI if axis == "tf" else TORI).get(iid)
        f = remeasure(axis, it, v["attempts"][-1]) if it else v["attempts"][-1]
        return {"empty": bool(f.get("empty")), "guard": bool(f.get("guarded")),
                "contract": bool(f.get("contract_pres")), "strict": bool(f.get("strict_pres"))}
    return get


def main():
    e1, e3, e7, e8 = load("E1"), load("E3"), load("E7"), load("E8")
    E1k, E1f, E1t = by_cond(e1, "keras"), by_cond(e1, "tf"), by_cond(e1, "torch")
    E3k, E3f, E3t = by_cond(e3, "keras"), by_cond(e3, "tf"), by_cond(e3, "torch")
    E7k, E7f, E7t = by_cond(e7, "keras"), by_cond(e7, "tf"), by_cond(e7, "torch")
    E8k, E8f, E8t = by_cond(e8, "keras"), by_cond(e8, "tf"), by_cond(e8, "torch")

    print("\n## E1-a 契约臂 Keras 轴：预算扫描 + 拒修三分（严格 331 口径）\n")
    hdr = ("| 条件 | LLM 路由件 | 尝试 | 空尝试 | 预算打满 | 接受(闸门) | 接受·契约干净 | 接受·Strict | 闸门漏守卫 | 假成功 "
           "| 拒修 | ├闸门过严 | ├提议器零产出 | └无可采纳候选 |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
    print(hdr, end="")
    rows_all = {}
    rows_oct = keras_contract_rows(OCT_C)
    s_oct, cls_oct = keras_contract_stats(rows_oct, tag="oct1500")
    rows_all["oct1500"] = (s_oct, cls_oct, rows_oct)
    conds = [("oct1500", "1,500 思考开（10 月主条件）", s_oct)]
    for cond, label in (("c_b1500", "1,500 思考开（12 月对照样本）"), ("c_b8000", "8,000 思考开"),
                        ("c_nothink", "1,500 关思考")):
        if cond not in E1k:
            continue
        rows = keras_contract_rows(E1k[cond])
        s, cls = keras_contract_stats(rows, tag=cond)
        rows_all[cond] = (s, cls, rows)
        conds.append((cond, label, s))
    for cond, label, s in conds:
        print(f"| {label} | {s['n']} | {s['attempts']} | {pct(s['empty_att'], s['attempts'])} | {s['maxtok_calls']} "
              f"| {s['accepted']} | {pct(s['acc_contract'], s['accepted'])} | {s['acc_strict']} | {s['acc_guard']} "
              f"| {s['false_success']} | {s['refused']} | {s['ref_gate_strict']} | {s['ref_nothing']} "
              f"| {s['ref_no_admissible']} |")
    SUMMARY["E1_keras"] = {k: v[0] for k, v in rows_all.items()}

    # 对照样本 vs 10 月同件
    if "c_b1500" in rows_all:
        ids = set(rows_all["c_b1500"][2])
        s_oct_same, _ = keras_contract_stats({k: v for k, v in rows_oct.items() if k in ids})
        s_new = rows_all["c_b1500"][0]
        print(f"\n对照样本同件比较（n={s_new['n']}）：10 月 接受 {s_oct_same['accepted']} / 空尝试 "
              f"{s_oct_same['empty_att']}/{s_oct_same['attempts']} / 零产出 {s_oct_same['ref_nothing']} / 闸门过严 "
              f"{s_oct_same['ref_gate_strict']}  ←→  12 月 接受 {s_new['accepted']} / 空尝试 {s_new['empty_att']}/"
              f"{s_new['attempts']} / 零产出 {s_new['ref_nothing']} / 闸门过严 {s_new['ref_gate_strict']}")
        SUMMARY["E1_control_same_items"] = {"oct": s_oct_same, "dec": s_new}

    # 逐件转移：10 月三类 → 各条件结局
    print("\n逐件转移（10 月拒修三类 → 新条件结局）：\n")
    print("| 10 月拒修类 | n | → 8K 接受 | → 8K 仍拒(零产出/闸门过严/无候选) | → 关思考 接受 | → 关思考 仍拒(零产出/闸门过严/无候选) |\n|---|---|---|---|---|---|")
    SUMMARY["E1_transitions"] = {}
    for cat, ids in (("闸门过严", {i for i, c in cls_oct.items() if c == "gate_strict"}),
                     ("提议器零产出", {i for i, c in cls_oct.items() if c == "proposer_nothing"}),
                     ("无可采纳候选", {i for i, c in cls_oct.items() if c == "no_admissible"}),
                     ("(10 月已接受)", {i for i, c in cls_oct.items() if c == "accepted"})):
        cells, tr = [], {}
        for cond in ("c_b8000", "c_nothink"):
            if cond not in rows_all:
                cells += ["—", "—"]
                continue
            s_c, cls_c, rows_c = rows_all[cond]
            sub = {i: rows_c[i] for i in ids if i in rows_c}
            s_sub, cls_sub = keras_contract_stats(sub)
            tr[cond] = {"n": s_sub["n"], "accepted": s_sub["accepted"], "gate_strict": s_sub["ref_gate_strict"],
                        "nothing": s_sub["ref_nothing"], "no_admissible": s_sub["ref_no_admissible"],
                        "acc_contract": s_sub["acc_contract"], "false_success": s_sub["false_success"]}
            cells += [str(s_sub["accepted"]),
                      f"{s_sub['refused']} ({s_sub['ref_nothing']}/{s_sub['ref_gate_strict']}/{s_sub['ref_no_admissible']})"]
        SUMMARY["E1_transitions"][cat] = tr
        print(f"| {cat} | {len(ids)} | " + " | ".join(cells) + " |")
    # 10 月已接受件在新条件下是否仍被接受
    if "c_b8000" in rows_all:
        acc_oct = {i for i, c in cls_oct.items() if c == "accepted"}
        for cond in ("c_b8000", "c_nothink"):
            if cond in rows_all:
                cls_c = rows_all[cond][1]
                print(f"10 月已接受 {len(acc_oct)} 件在 {cond}：接受 {sum(1 for i in acc_oct if cls_c.get(i) == 'accepted')}，"
                      f"拒修 {sum(1 for i in acc_oct if cls_c.get(i) and cls_c[i] != 'accepted')}，"
                      f"未跑 {sum(1 for i in acc_oct if i not in cls_c)}")
    # 按 API 家族看新增接受
    if "c_b8000" in rows_all:
        cls8 = rows_all["c_b8000"][1]
        clsn = rows_all["c_nothink"][1] if "c_nothink" in rows_all else {}
        new8 = collections.Counter(CEDAR[i]["api"].split(".")[-1] for i, c in cls8.items()
                                   if c == "accepted" and cls_oct.get(i) != "accepted")
        newn = collections.Counter(CEDAR[i]["api"].split(".")[-1] for i, c in clsn.items()
                                   if c == "accepted" and cls_oct.get(i) != "accepted")
        print(f"\n新接受的 API 家族：8K {dict(new8.most_common(12))}\n                 关思考 {dict(newn.most_common(12))}")
        lost = collections.Counter(CEDAR[i]["api"].split(".")[-1] for i, c in cls_oct.items()
                                   if c == "accepted" and i in cls8 and cls8[i] != "accepted")
        print(f"10 月接受→8K 不再接受：{dict(lost)}")
        SUMMARY["E1_new_accept_by_api"] = {"b8000": dict(new8), "nothink": dict(newn)}

    # ---- E9 契约臂换提议器（GLM-4.6；1216；条件 c_m2，Keras 轴 LLM 路由全量；提示词/闸门/重放/预算与 10 月逐字相同）----
    SUMMARY["E9_keras"] = {}
    e9 = by_cond(load("E9"), "keras").get("c_m2")
    if e9:
        rows9 = keras_contract_rows(e9)
        s9, cls9 = keras_contract_stats(rows9, tag="c_m2")
        acc_oct = {i for i, c in cls_oct.items() if c == "accepted"}
        acc9 = {i for i, c in cls9.items() if c == "accepted"}
        pool_oct = {i for i, c in cls_oct.items() if c in ("accepted", "gate_strict")}
        pool9 = {i for i, c in cls9.items() if c in ("accepted", "gate_strict")}
        print("\n## E9 契约臂换提议器（glm-4.6，c_m2，严格 331 口径；提示词/闸门/重放/预算与 10 月逐字相同）\n")
        print(f"n={s9['n']} 尝试 {s9['attempts']} 空尝试 {s9['empty_att']} 预算打满 {s9['maxtok_calls']} "
              f"接受 {s9['accepted']}（契约干净 {s9['acc_contract']}，Strict {s9['acc_strict']}，假成功 {s9['false_success']}）"
              f"拒修 {s9['refused']} = 闸门过严 {s9['ref_gate_strict']} + 提议器零产出 {s9['ref_nothing']} + 无可采纳 {s9['ref_no_admissible']}"
              f" → 干净池（接受且干净 + 闸门过严）{s9['acc_contract'] + s9['ref_gate_strict']}"
              f"（10 月主条件同口径 {s_oct['acc_contract'] + s_oct['ref_gate_strict']}）；"
              f"接受集与 10 月重合 {len(acc_oct & acc9)}/{len(acc_oct)}，干净池重合 {len(pool_oct & pool9)}/{len(pool_oct)}")
        SUMMARY["E9_keras"] = {"c_m2": s9, "clean_pool": s9["acc_contract"] + s9["ref_gate_strict"],
                               "oct_clean_pool": s_oct["acc_contract"] + s_oct["ref_gate_strict"],
                               "accept_overlap": len(acc_oct & acc9), "oct_accepted": len(acc_oct),
                               "pool_overlap": len(pool_oct & pool9), "oct_pool": len(pool_oct),
                               "proposer": "glm-4.6"}

    # ---- E13 契约臂跨厂商提议器（DeepSeek-Flash；1217；条件 c_ds，Keras 轴 LLM 路由全量；其余与 E9 同）----
    SUMMARY["E13_keras"] = {}
    e13 = by_cond(load("E13"), "keras").get("c_ds")
    if e13:
        rows13 = keras_contract_rows(e13)
        s13, cls13 = keras_contract_stats(rows13, tag="c_ds")
        acc_oct = {i for i, c in cls_oct.items() if c == "accepted"}
        acc13 = {i for i, c in cls13.items() if c == "accepted"}
        pool_oct = {i for i, c in cls_oct.items() if c in ("accepted", "gate_strict")}
        pool13 = {i for i, c in cls13.items() if c in ("accepted", "gate_strict")}
        print("\n## E13 契约臂跨厂商提议器（deepseek-flash，c_ds，严格 331 口径；提示词/闸门/重放/预算与 10 月逐字相同）\n")
        print(f"n={s13['n']} 尝试 {s13['attempts']} 空尝试 {s13['empty_att']} 预算打满 {s13['maxtok_calls']} "
              f"接受 {s13['accepted']}（契约干净 {s13['acc_contract']}，Strict {s13['acc_strict']}，假成功 {s13['false_success']}）"
              f"拒修 {s13['refused']} = 闸门过严 {s13['ref_gate_strict']} + 提议器零产出 {s13['ref_nothing']} + 无可采纳 {s13['ref_no_admissible']}"
              f" → 干净池（接受且干净 + 闸门过严）{s13['acc_contract'] + s13['ref_gate_strict']}"
              f"（10 月主条件同口径 {s_oct['acc_contract'] + s_oct['ref_gate_strict']}）；"
              f"接受集与 10 月重合 {len(acc_oct & acc13)}/{len(acc_oct)}，干净池重合 {len(pool_oct & pool13)}/{len(pool_oct)}")
        SUMMARY["E13_keras"] = {"c_ds": s13, "clean_pool": s13["acc_contract"] + s13["ref_gate_strict"],
                                "oct_clean_pool": s_oct["acc_contract"] + s_oct["ref_gate_strict"],
                                "accept_overlap": len(acc_oct & acc13), "oct_accepted": len(acc_oct),
                                "pool_overlap": len(pool_oct & pool13), "oct_pool": len(pool_oct),
                                "proposer": "deepseek-flash"}

    # ---- tf / torch ----
    print("\n## E1-b 契约臂 tf / torch 轴\n")
    print("| 轴 | 条件 | LLM 路由件 | 尝试 | 空尝试 | 预算打满 | 接受 | 接受·契约干净 | 接受·Strict | 拒修 | ├提议器零产出 | └无可采纳 |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
    SUMMARY["E1_tf"], SUMMARY["E1_torch"] = {}, {}
    for axis, oct_tab, new_tabs, key in (("tf", OCT_CF, E1f, "E1_tf"), ("torch", OCT_CT, E1t, "E1_torch")):
        s0, _ = tf_contract_stats(oct_tab, oct_mode=True)
        SUMMARY[key]["oct1500"] = s0
        print(f"| {axis} | 1,500 思考开（10 月） | {s0['n']} | {s0['attempts']} | {pct(s0['empty_att'], s0['attempts'])} "
              f"| — | {s0['accepted']} | {s0['accepted']} | — | {s0['refused']} | {s0['ref_nothing']} | {s0['ref_no_admissible']} |")
        for cond, label in (("c_b1500", "1,500 思考开（12 月对照）"), ("c_b8000", "8,000 思考开"), ("c_nothink", "1,500 关思考")):
            if cond not in new_tabs:
                continue
            s, _ = tf_contract_stats(new_tabs[cond], axis=axis)
            SUMMARY[key][cond] = s
            print(f"| {axis} | {label} | {s['n']} | {s['attempts']} | {pct(s['empty_att'], s['attempts'])} | {s['maxtok_calls']} "
                  f"| {s['accepted']} | {s['acc_contract']} | {s['acc_strict']} | {s['refused']} | {s['ref_nothing']} "
                  f"| {s['ref_no_admissible']} |")

    # ============ E3 消融 ============
    print("\n## E3 消融：自由修复提示词 + 契约审计留在重试环内（1,500 思考开）\n")
    print("| 轴 | 条件 | LLM 路由件 | 尝试 | 空尝试 | 接受(审计干净) | 出现过跑通但违约候选的件 | 拒修 | ├零产出 | └无可采纳 |\n|---|---|---|---|---|---|---|---|---|---|")
    SUMMARY["E3"] = {}
    if E3k:
        rows = keras_contract_rows(E3k["x_b1500"])
        s, cls = keras_contract_stats(rows, tag="x_b1500")
        viol = sum(1 for r in rows.values() if r["rec"].get("contract_violation_seen"))
        SUMMARY["E3"]["keras"] = {**s, "violation_seen_items": viol}
        print(f"| Keras | 契约提示词（10 月 C 臂） | {s_oct['n']} | {s_oct['attempts']} | {s_oct['empty_att']} | {s_oct['accepted']} "
              f"| — | {s_oct['refused']} | {s_oct['ref_nothing']} | {s_oct['ref_no_admissible']} |")
        print(f"| Keras | 自由修复提示词（消融） | {s['n']} | {s['attempts']} | {s['empty_att']} | {s['accepted']} | {viol} "
              f"| {s['refused']} | {s['ref_nothing']} | {s['ref_no_admissible']} |")
        # 同件集对照：接受集重叠、首发即过闸、消融拒修件在 10 月契约臂的类别（论文 §8.4 用）
        oct_acc = {i for i, c in cls_oct.items() if c == "accepted"}
        abl_acc = {i for i, c in cls.items() if c == "accepted"}
        x_of_oct = collections.Counter(cls_oct.get(i, "?") for i in set(cls) - abl_acc)
        first_c = sum(1 for i in oct_acc if len(rows_oct[i]["rec"].get("attempts", [])) == 1)
        first_x = sum(1 for i in abl_acc if len(rows[i]["rec"].get("attempts", [])) == 1)
        tok_c = sum((a.get("out") or 0) for r in rows_oct.values() for a in r["rec"].get("attempts", []))
        tok_x = s["out_tok"]
        print(f"  同件集对照（n={s['n']}）：接受集交集 {len(oct_acc & abl_acc)}，仅契约提示词接受 {sorted(oct_acc - abl_acc)}，"
              f"仅消融接受 {sorted(abl_acc - oct_acc)}；首发即过闸 契约 {first_c}/{len(oct_acc)} vs 消融 {first_x}/{len(abl_acc)}；"
              f"输出 token 契约 {tok_c:,} vs 消融 {tok_x:,}；消融拒修件在 10 月的类别 {dict(x_of_oct)}")
        SUMMARY["E3"]["keras_overlap"] = {
            "both": len(oct_acc & abl_acc), "only_contract_prompt": sorted(oct_acc - abl_acc),
            "only_ablation": sorted(abl_acc - oct_acc), "first_attempt_contract": first_c,
            "first_attempt_ablation": first_x, "out_tok_contract": tok_c, "out_tok_ablation": tok_x,
            "ablation_refused_by_oct_class": dict(x_of_oct)}
    for axis, tab, key in (("tf", E3f, "tf"), ("torch", E3t, "torch")):
        if "x_b1500" not in tab:
            continue
        s, _ = tf_contract_stats(tab["x_b1500"], axis=axis)
        viol = sum(1 for r in tab["x_b1500"].values() if r.get("contract_violation_seen"))
        SUMMARY["E3"][key] = {**s, "violation_seen_items": viol}
        print(f"| {axis} | 自由修复提示词（消融） | {s['n']} | {s['attempts']} | {s['empty_att']} | {s['accepted']} | {viol} "
              f"| {s['refused']} | {s['ref_nothing']} | {s['ref_no_admissible']} |")

    # ============ E7 / E8：自由修复臂 ============
    print("\n## E7/E8 自由修复臂：重复运行（思考开 1,500）与关思考（1,500）\n")
    ph = J(os.path.join(TA, "posthoc_am2ads.json"))
    SUMMARY["A_runs"] = {}
    print("| 轴 | 运行 | N | the published baseline runs(接受) | 空文件 | 守卫 | 净跑通 | Strict | Contract | 首次尝试即接受 |\n|---|---|---|---|---|---|---|---|---|---|")
    m0 = {k: v for k, v in ph["GLM-5.3x1500(main)"]["records"].items() if k not in TO}
    r0 = {"n": len(m0), "runs": len(m0), "empty": sum(1 for v in m0.values() if v["empty"]),
          "guard": sum(1 for v in m0.values() if v["guard"]),
          "strict": sum(1 for v in m0.values() if v["verdictA"] == "preserved"),
          "contract": sum(1 for v in m0.values() if v["verdictB"] == "preserved")}
    r0["net"] = r0["runs"] - r0["empty"] - r0["guard"]
    r0["net_strict"] = sum(1 for v in m0.values() if v["verdictA"] == "preserved" and not v["empty"] and not v["guard"])
    r0["net_contract"] = sum(1 for v in m0.values() if v["verdictB"] == "preserved" and not v["empty"] and not v["guard"])
    SUMMARY["A_runs"]["keras_oct"] = r0
    print(f"| Keras | 10 月主条件 r0 | 331 | {r0['runs']} | {r0['empty']} | {r0['guard']} | {r0['net']} | {r0['strict']} | {r0['contract']} | — |")
    for cond, label in (("a_r1", "重复 r1（思考开）"), ("a_r2", "重复 r2（思考开）"), ("a_nothink", "关思考")):
        tab = E7k.get(cond) or E8k.get(cond)
        if not tab:
            continue
        rows = {i: v for i, v in tab.items() if i in CEDAR and i not in TO}
        runs = {i: v for i, v in rows.items() if v.get("runs")}
        au = [audit_k(CEDAR[i], v["attempts"][-1]["cand"]) for i, v in runs.items()]
        # 逐件审计落盘（论文表 4 的补充行由 gen_tables.py 读它机生；check_numbers.py 从原始记录独立复算）
        for i, x in zip(runs, au):
            # Empty = 0 字节或纯空白/注释候选（1215：与 tf/torch 的 torch_preserved 同口径；10 月四个条件无纯注释候选，数字不变）
            AUDITS[f"{cond}|{i}"] = {"empty": x["zero"] or x["blank"], "blank": x["blank"], "guard": bool(x["guard"]),
                                     "verdictA": x["vA"], "verdictB": x["vB"], "deldefault": bool(x.get("deldefault"))}
        AUDITS_RUNS[cond] = {"items": len(rows),
                             "terminal": sum(1 for v in rows.values()
                                             if v.get("status") in ("ok", "still_invalid", "refused_after_attempts",
                                                                    "excluded_resource")),
                             "complete": all(v.get("status") in ("ok", "still_invalid", "refused_after_attempts",
                                                                  "excluded_resource") for v in rows.values())
                             and len(rows) == 331}
        _emp = lambda x: x["zero"] or x["blank"]      # Empty = 0 字节或纯空白/注释候选
        s = {"n": len(rows), "runs": len(au), "empty": sum(1 for x in au if _emp(x)),
             "guard": sum(1 for x in au if x["guard"]),
             "strict": sum(1 for x in au if x["vA"] == "preserved"),
             "contract": sum(1 for x in au if x["vB"] == "preserved"),
             "first": sum(1 for v in runs.values() if v.get("attempts_used") == 1)}
        s["net"] = s["runs"] - s["empty"] - s["guard"]
        s["net_strict"] = sum(1 for x in au if x["vA"] == "preserved" and not _emp(x) and not x["guard"])
        s["net_contract"] = sum(1 for x in au if x["vB"] == "preserved" and not _emp(x) and not x["guard"])
        s["status"] = dict(collections.Counter(v.get("status") for v in rows.values()))
        SUMMARY["A_runs"][f"keras_{cond}"] = s
        print(f"| Keras | {label} | {s['n']} | {s['runs']} | {s['empty']} | {s['guard']} | {s['net']} | {s['strict']} "
              f"| {s['contract']} | {s['first']} |")
    # tf/torch
    def arm_stats_tf(tab, oct_rows=None):
        if oct_rows is not None:
            agg = J(r".\threearm_tf\agg_tf.json")["A"]
            return {"n": agg["n"], "runs": agg["runs"], "empty": agg["empty"], "guarded": agg["guarded"],
                    "net_runs": agg["net_runs"], "net_strict": agg["net_strict"], "net_contract": agg["net_contract"]}
        n = len(tab)
        runs = {i: v for i, v in tab.items() if v.get("runs")}
        f = [remeasure("tf", TFI[i], v["attempts"][-1]) for i, v in runs.items()]
        emp = sum(1 for x in f if x.get("empty"))
        gd = sum(1 for x in f if x.get("guarded"))
        net = len(f) - emp - gd
        return {"n": n, "runs": len(f), "empty": emp, "guarded": gd, "net_runs": net,
                "net_strict": sum(1 for x in f if x.get("strict_pres") and not x.get("empty") and not x.get("guarded")),
                "net_contract": sum(1 for x in f if x.get("contract_pres") and not x.get("empty") and not x.get("guarded")),
                "first": sum(1 for v in runs.values() if v.get("attempts_used") == 1),
                "status": dict(collections.Counter(v.get("status") for v in tab.values()))}

    def arm_stats_torch(tab, oct_rows=None):
        if oct_rows is not None:
            agg = J(r".\threearm_torch\agg_torch.json")["A"]
            return {"n": agg["n"], "runs": agg["runs"], "empty": agg["empty"], "guarded": agg["guarded"],
                    "net_runs": agg["net_runs"], "net_strict": agg["net_strict"], "net_contract": agg["net_contract"]}
        n = len(tab)
        runs = {i: v for i, v in tab.items() if v.get("runs")}
        f = [remeasure("torch", TORI[i], v["attempts"][-1]) for i, v in runs.items()]
        emp = sum(1 for x in f if x.get("empty"))
        gd = sum(1 for x in f if x.get("guarded"))

        def strict(x):  # agg_torch 的 v2.1 改判：仅加 return_complex 且无删参/改值
            if x.get("strict_pres"):
                return True
            return bool(x.get("kwargs_added") == ["return_complex"] and not x.get("kwargs_removed")
                        and not x.get("value_changed"))
        net = len(f) - emp - gd
        return {"n": n, "runs": len(f), "empty": emp, "guarded": gd, "net_runs": net,
                "net_strict": sum(1 for x in f if strict(x) and not x.get("empty") and not x.get("guarded")),
                "net_contract": sum(1 for x in f if x.get("contract_pres") and not x.get("empty") and not x.get("guarded")),
                "first": sum(1 for v in runs.values() if v.get("attempts_used") == 1),
                "status": dict(collections.Counter(v.get("status") for v in tab.values()))}
    for axis, E7x, E8x, fn in (("tf", E7f, E8f, arm_stats_tf), ("torch", E7t, E8t, arm_stats_torch)):
        s0 = fn(None, oct_rows=True)
        SUMMARY["A_runs"][f"{axis}_oct"] = s0
        print(f"| {axis} | 10 月主条件 r0 | {s0['n']} | {s0['runs']} | {s0['empty']} | {s0['guarded']} | {s0['net_runs']} "
              f"| {s0['net_strict']} | {s0['net_contract']} | — |")
        for cond, label in (("a_r1", "重复 r1（思考开）"), ("a_nothink", "关思考")):
            tab = E7x.get(cond) or E8x.get(cond)
            if not tab:
                continue
            s = fn(tab)
            SUMMARY["A_runs"][f"{axis}_{cond}"] = s
            print(f"| {axis} | {label} | {s['n']} | {s['runs']} | {s['empty']} | {s['guarded']} | {s['net_runs']} "
                  f"| {s['net_strict']} | {s['net_contract']} | {s['first']} |")

    # 关思考是否真关：逐调用复核 thinking_chars（上游的 thinking=disabled 是软约束，会有短推理泄漏）
    print("\n关思考条件逐调用复核（上游对 thinking=disabled 只是软约束）：")
    SUMMARY["nothink_honored"] = {}
    for name, recs in (("E1", e1), ("E8", e8)):
        for cond in sorted({v["cond"] for v in recs.values() if v.get("thinking") == "disabled"}):
            for axis in sorted({v["axis"] for v in recs.values() if v.get("cond") == cond}):
                rs = [v for v in recs.values() if v.get("cond") == cond and v.get("axis") == axis]
                atts = [a for v in rs for a in v.get("attempts", [])]
                th = [(a.get("thinking_chars") or 0) for a in atts]
                leak = [x for x in th if x > 0]
                acc = [v for v in rs if v.get("runs")]
                acc_leak = sum(1 for v in acc if (v["attempts"][-1].get("thinking_chars") or 0) > 0) if acc else 0
                SUMMARY["nothink_honored"][f"{name}:{cond}:{axis}"] = {
                    "items": len(rs), "calls": len(atts), "with_thinking": len(leak),
                    "median_leak_chars": statistics.median(leak) if leak else 0, "max_leak_chars": max(th or [0]),
                    "maxtok": sum(1 for a in atts if a.get("stop_reason") == "max_tokens"),
                    "accepted": len(acc), "accepted_final_call_with_thinking": acc_leak}
                print(f"  {name}:{cond}:{axis}: items={len(rs)} calls={len(atts)} 带推理={len(leak)} "
                      f"({len(leak) / max(len(atts), 1) * 100:.0f}%) 泄漏中位字符={statistics.median(leak) if leak else 0:.0f} "
                      f"最大={max(th or [0])} 打满预算={SUMMARY['nothink_honored'][f'{name}:{cond}:{axis}']['maxtok']} "
                      f"接受={len(acc)}（其中末次调用带推理 {acc_leak}）")
    # 逐件稳定性（Keras 思考开三次运行）
    runs_by_item = collections.defaultdict(list)
    for i, v in m0.items():
        runs_by_item[i].append(bool(v.get("verdictB") == "preserved"))
    for cond in ("a_r1", "a_r2"):
        for i, v in (E7k.get(cond) or {}).items():
            if i in CEDAR and i not in TO:
                runs_by_item[i].append(v.get("runs") and audit_k(CEDAR[i], v["attempts"][-1]["cand"])["vB"] == "preserved")
    stab = collections.Counter(sum(bool(x) for x in v) for v in runs_by_item.values() if len(v) == 3)
    acc = collections.Counter()
    for i in runs_by_item:
        if len(runs_by_item[i]) == 3:
            acc[sum(1 for cond in ("a_r1", "a_r2") if (E7k.get(cond) or {}).get(i, {}).get("runs"))] += 1
    print(f"\nKeras 逐件稳定性（10 月 r0 + r1 + r2）：契约干净次数分布 {{0次:{stab[0]}, 1次:{stab[1]}, 2次:{stab[2]}, 3次:{stab[3]}}}；"
          f"r1/r2 中被接受次数分布 {dict(sorted(acc.items()))}")
    SUMMARY["A_stability_keras"] = {"contract_clean_count_dist": dict(stab)}
    # 三次运行的头条指标极差（论文 §7.3 / §10 用：runs / empty / guard / contract / strict）
    runs3 = {"r0": SUMMARY["A_runs"].get("keras_oct")}
    for cond in ("a_r1", "a_r2"):
        runs3[cond] = SUMMARY["A_runs"].get(f"keras_{cond}")
    have3 = {k: v for k, v in runs3.items() if v}
    if len(have3) >= 2:
        rng = {m: (min(v[m] for v in have3.values()), max(v[m] for v in have3.values()))
               for m in ("runs", "empty", "guard", "net", "strict", "contract") if all(m in v for v in have3.values())}
        print(f"Keras 自由修复臂 {len(have3)} 次运行头条指标极差：{rng}；逐次 "
              + " | ".join(f"{k}: runs={v['runs']} empty={v['empty']} guard={v['guard']} strict={v['strict']} contract={v['contract']}"
                           for k, v in have3.items()))
        SUMMARY["A_range_keras"] = rng

    # ============ E2 第五臂：规则 → 自由修复处理残差 → 同一套事后审计作验收 ============
    print("\n## E2 第五臂：规则 → 自由修复处理残差 → 同一套事后审计（含守卫检测器）作验收\n")
    E2 = by_cond(load("E2"), "keras") if os.path.exists(os.path.join(TA, "e_results_E2.json")) else {}
    E2all = load("E2") if os.path.exists(os.path.join(TA, "e_results_E2.json")) else {}
    e2k = {k: v for k, v in E2all.items() if v.get("axis") == "keras"}
    e2f = {k: v for k, v in E2all.items() if v.get("axis") == "tf"}
    SUMMARY["E2"] = {}
    # 规则层干净件（与契约臂规则路径同一批规则候选）
    oct_c_all = {k[2:]: v for k, v in J(HK.RESULTS)["records"].items() if k.startswith("C|cedar")}
    ph22 = J(os.path.join(TA, "threearm_posthoc_v22.json"))
    k_rule = {i for i, v in oct_c_all.items() if v.get("rules") and i not in TO and v.get("runs")
              and ph22.get("C|" + i, {}).get("verdictB") == "preserved"}
    k_rule_fail = [i for i, v in oct_c_all.items() if v.get("rules") and not v.get("runs") and i not in TO]
    agg_f, agg_t = J(r".\threearm_tf\agg_tf.json"), J(r".\threearm_torch\agg_torch.json")
    f_rule = {k[2:] for k, v in agg_f["B"]["rows"].items() if v["contract"]}
    t_rule = {k[2:] for k, v in agg_t["B"]["rows"].items() if v["contract"]}
    k_res = {i for i in OCT_C if i not in TO}
    f_res = set(OCT_CF)
    t_res = set(OCT_CT)
    print(f"规则层契约干净件：Keras {len(k_rule)}（规则候选重放仍失败 {len(k_rule_fail)} 件）| tf {len(f_rule)} | torch {len(t_rule)}")
    print(f"残差件（走 LLM 的件，严格口径）：Keras {len(k_res)} | tf {len(f_res)} | torch {len(t_res)}")

    def seq_stats(tab, get, idset):
        c, clean = a_stats(idset, get)
        return c["n"], c["runs"], c["clean"]

    rows_e2 = [("10 月主条件 r0（思考开）", None, None, None),
               ("重复 r1（思考开）", E7k.get("a_r1", {}), E7f.get("a_r1", {}), E7t.get("a_r1", {})),
               ("重复 r2（思考开）", E7k.get("a_r2", {}), None, None),
               ("关思考", E8k.get("a_nothink", {}), E8f.get("a_nothink", {}), E8t.get("a_nothink", {}))]
    oct_gets = (get_keras_oct(ph["GLM-5.3x1500(main)"]["records"]), get_tf_oct(), get_torch_oct())
    print("\n| 轴 | 自由修复臂运行 | 规则干净 | 顺序段 接受/干净 | 残差已跑/应跑 | 残差 the published baseline runs | 残差·空文件 | 残差·守卫 | 残差·跑通但违约 | 残差·审计干净 | 第五臂合计干净 | 契约臂对照 |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
    for ai, (axis, rule, res, cmp_label) in enumerate((
            ("keras", k_rule, k_res, "接受 61（=38 规则+23 LLM）；含闸门拒绝后追认的干净池 103"),
            ("tf", f_rule, f_res, "接受 158（=119 规则+39 LLM）"),
            ("torch", t_rule, t_res, "接受 65（=64 规则+1 LLM）"))):
        seq_tab = {"keras": e2k, "tf": e2f}.get(axis, {})
        # 1214 修 bug：记录键是 "<cond>|<axis>|<id>"，逐件取数前必须按 id 重新索引（原先直接拿 id 查全键恒 None → 顺序段恒报 0）
        seq_tab = {v["id"]: v for v in seq_tab.values()}
        seq_ids = set(seq_tab)
        sq = seq_stats(seq_tab, get_keras_new(seq_tab) if axis == "keras" else get_new(seq_tab, axis), seq_ids) if seq_tab else (0, 0, 0)
        for label, tk, tf_, tt in rows_e2:
            tab = (tk, tf_, tt)[ai]
            if tab is None:
                if not label.startswith("10 月"):
                    continue
                g = oct_gets[ai]
                cover = len(res)
            else:
                cover = sum(1 for i in res if i in tab)
                if not cover:
                    continue
                g = get_keras_new(tab) if axis == "keras" else get_new(tab, axis)
            c, clean = a_stats(res, g)
            total = len(rule) + sq[2] + c["clean"]
            SUMMARY["E2"][f"{axis}:{label}"] = {"rule_clean": len(rule), "seq": sq, "coverage": cover, **dict(c),
                                                "fifth_total_clean": total}
            print(f"| {axis} | {label} | {len(rule)} | {sq[0]}/{sq[1]}/{sq[2]} | {cover}/{len(res)} | {c['runs']} | {c['empty']} "
                  f"| {c['guard']} | {c['violating']} | {c['clean']} | {total} | {cmp_label} |")
    SUMMARY["E2"]["rule_sets"] = {"keras_rule": len(k_rule), "keras_rule_fail": k_rule_fail, "tf_rule": len(f_rule),
                                  "torch_rule": len(t_rule)}

    # ============ 调用台账（成本/错误/服务 key/关思考泄漏） ============
    print("\n## 调用台账（按 实验:条件:轴；pilot/probe/calib 不计）\n")
    print("| 实验:条件:轴 | 成功调用 | 错误(重试前) | 输出 token | 打满预算 | 关思考条件泄漏推理 | 服务 key(掩码) |\n|---|---|---|---|---|---|---|")
    SUMMARY["ledger"] = {}
    rows = [json.loads(l) for l in open(os.path.join(TA, "e_calls_1213.jsonl"), encoding="utf-8") if l.strip()]
    agg = collections.defaultdict(collections.Counter)
    keys = collections.defaultdict(set)
    for r in rows:
        tag = (r.get("tag") or "?").split(":")
        if tag[0] in ("pilot", "probe_think", "probe_think3", "calib", "preflight", "probe_now"):
            continue
        k = ":".join(tag[:3])
        a = agg[k]
        if r.get("http") == 200:
            a["ok"] += 1
            a["out_tok"] += (r.get("usage") or {}).get("output_tokens", 0)
            a["maxtok"] += r.get("stop_reason") == "max_tokens"
            a["leak"] += (r.get("thinking_chars") or 0) > 0
        else:
            a[f"err:{r.get('http')}:{r.get('api_code')}"] += 1
        if r.get("served_key"):
            keys[k].add(r["served_key"])
    tot = collections.Counter()
    for k in sorted(agg):
        a = agg[k]
        errs = {x[4:]: v for x, v in a.items() if x.startswith("err:")}
        SUMMARY["ledger"][k] = {"ok": a["ok"], "errors": errs, "out_tok": a["out_tok"],
                                "maxtok": a["maxtok"], "leak": a["leak"], "keys": sorted(keys[k])}
        tot["ok"] += a["ok"]
        tot["out_tok"] += a["out_tok"]
        tot["errs"] += sum(errs.values())
        print(f"| {k} | {a['ok']} | {sum(errs.values())} {errs if errs else ''} | {a['out_tok']:,} | {a['maxtok']} "
              f"| {a['leak']} | {', '.join(sorted(keys[k])) or '（换 key 前未记录）'} |")
    SUMMARY["ledger_total"] = dict(tot)
    print(f"| **合计** | {tot['ok']} | {tot['errs']} | {tot['out_tok']:,} | | | |")

    # ============ muffin ============
    print("\n## muffin 意图级 4 件（JSON；预算条件重跑）\n")
    print("| 类型 | 条件 | 件 | 尝试 | 完整 JSON 候选 | 前向失败 | 被接受 | 层多重集保持的候选 |\n|---|---|---|---|---|---|---|---|")
    SUMMARY["muffin"] = {}
    for exp, recs in (("E1", e1), ("E8", e8)):
        for cond in sorted({v["cond"] for v in recs.values() if v.get("axis") == "muffin"}):
            tab = {k: v for k, v in recs.items() if v.get("cond") == cond}
            atts = [a for v in tab.values() for a in v.get("attempts", [])]
            s = {"items": len(tab), "attempts": len(atts),
                 "complete_json": sum(1 for a in atts if a.get("status") != "json_parse_fail"),
                 "forward_fail": sum(1 for a in atts if a.get("status") == "forward_fail"),
                 "build_fail": sum(1 for a in atts if a.get("status") == "build_fail"),
                 "accepted": sum(1 for v in tab.values() if v.get("runs")),
                 "multiset_kept": sum(1 for a in atts if a.get("layer_multiset_preserved")),
                 "maxtok": sum(1 for a in atts if a.get("stop_reason") == "max_tokens"),
                 "per_item": {v["id"]: v.get("status") for v in tab.values()}}
            SUMMARY["muffin"][f"{exp}:{cond}"] = s
            print(f"| {'契约' if tab and list(tab.values())[0]['kind'] == 'contract' else '自由修复'} | {cond} | {s['items']} | {s['attempts']} "
                  f"| {s['complete_json']} | {s['forward_fail']} | {s['accepted']} | {s['multiset_kept']} |")
    json.dump(SUMMARY, open(os.path.join(TA, "e_summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\nsaved:", os.path.join(TA, "e_summary.json"))
    json.dump({"_runs": AUDITS_RUNS, "items": AUDITS},
              open(os.path.join(TA, "e_audit_keras.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved:", os.path.join(TA, "e_audit_keras.json"),
          {k: (v["items"], v["terminal"], v["complete"]) for k, v in AUDITS_RUNS.items()})
    # 契约臂逐件事后审计（论文 §8.4 干净池的逐件材料：10 月 42 / 关思考 52 / 消融 33 的追认件逐条可数）
    _ctag = {}
    for key, v in CAUDITS.items():
        t = key.split("|", 1)[0]
        a = _ctag.setdefault(t, {"items": 0, "accepted": 0, "gate_strict": 0})
        a["items"] += 1
        a["accepted"] += bool(v["accepted"])
        a["gate_strict"] += bool(v["gate_strict"])
    json.dump({"_doc": "contract arm (Keras axis), per-item post-hoc audit of every attempt's candidate: "
                       "accepted = the arm's live decision (runs); gate_strict = refused by the live gate although "
                       "the last runnable candidate is contract-preserved and unguarded under the final calibers "
                       "(posthoc_v22 v4). The paper's clean pool per condition = accepted + gate_strict "
                       "(+ 38 rule-layer items, not routed to the LLM).",
               "_runs": _ctag, "items": CAUDITS},
              open(os.path.join(TA, "e_audit_contract.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved:", os.path.join(TA, "e_audit_contract.json"), _ctag)


if __name__ == "__main__":
    main()
