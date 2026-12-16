# -*- coding: utf-8 -*-
r"""约束质量归因表（1015，分析类①）：DocTer 约束严度 × K3 invalid 率，per-API/per-category/两档。
论点：dtype 类约束机器可抽取→生成器遵守→无 invalid；值域约束（0..1 / >=0 / non-negative）
只活在 descp 自由文本→DocTer 丢弃→生成器产域外值→TF2.1 不验→K3 构造期拒绝。
数据：phaseB_manifest（per-API 源端 ok_seeds）+ phaseB_census（K3 invalid_by_api）
     + all_constr\tf2.1\*.yaml（DocTer 约束）+ tf21_signatures.json（签名参数面）
     + EAGLE api_constraints\tf_constr\23（人工精选档）。
运行环境：<TOOLS>/py37-venv-tf21（yaml 6.0.1）。
输出：constraint_quality_attribution.json + 控制台表。"""
import json, os, re, yaml, collections

CC = r".\tools\cedar_corpus"
CONSTR = r".\tools\CEDAR\src\all_constr\tf2.1"
EAGLE23_DIR = r".\tools\CEDAR\src\EAGLE\api_constraints\tf_constr\23"

RANGE_PAT = re.compile(
    r"between\s+0|>=\s*0|non-?negative|must be positive|larger than 0|0\s*and\s*1|"
    r"positive(?!.*padding)|float\s+in\s*\[|in\s*the\s+range", re.I)
ENUM_PAT = re.compile(r"one of|either|\"valid\"|'valid'", re.I)

manifest = json.load(open(os.path.join(CC, "phaseB_manifest.json"), encoding="utf-8"))["gen_done"]
census = json.load(open(os.path.join(CC, "phaseB_census.json"), encoding="utf-8"))
invalid_by_api = census["invalid_by_api"]
sigs = json.load(open(os.path.join(CC, "tf21_signatures.json"), encoding="utf-8"))
eagle23 = {f[:-5].lower() for f in os.listdir(EAGLE23_DIR) if f.endswith(".yaml")}  # EAGLE yaml 全小写（lstm/gru），NTFS 大小写坑：按 lower 匹配


def constr_stats(api):
    y = os.path.join(CONSTR, api + ".yaml")
    if not os.path.exists(y):
        return None
    d = yaml.safe_load(open(y, encoding="utf-8"))
    cs = d.get("constraints") or {}
    n = len([k for k in cs if k != "**kwargs"])
    dtype_n = sum(1 for k, v in cs.items() if k != "**kwargs" and (v or {}).get("dtype"))
    mach_range_n = sum(1 for k, v in cs.items()
                       if k != "**kwargs" and any(f in (v or {}) for f in ("range", "bounds", "enum", "choices", "values")))
    range_n = enum_n = 0
    for k, v in cs.items():
        if k == "**kwargs":
            continue
        desc = (v or {}).get("descp") or ""
        if RANGE_PAT.search(desc):
            range_n += 1
        if ENUM_PAT.search(desc):
            enum_n += 1
    return {"constr_params": n, "dtype_n": dtype_n, "mach_range_n": mach_range_n,
            "range_descp_n": range_n, "enum_descp_n": enum_n}


rows = []
row_apis = set()
for api, rec in manifest.items():
    ok = rec.get("ok_seeds", 0)
    inv = len(invalid_by_api.get(api, []))
    sig = sigs.get(api, {})
    sig_params = sig.get("params") or []
    cs = constr_stats(api)
    if cs is None:
        continue
    row_apis.add(api)
    sp_n = len([p for p in sig_params if p != "**kwargs"]) or cs["constr_params"]
    rows.append({
        "api": api, "cat": rec.get("cat", "other"), "eagle23": api.lower() in eagle23,
        "ok_seeds": ok, "k3_invalid": inv,
        "invalid_rate": round(inv / ok, 3) if ok else None,
        "sig_params": sp_n,
        "constr_cov": round(cs["constr_params"] / sp_n, 2) if sp_n else None,
        "dtype_cov": round(cs["dtype_n"] / sp_n, 2) if sp_n else None,
        "range_descp_n": cs["range_descp_n"], "enum_descp_n": cs["enum_descp_n"],
        "mach_range_n": cs["mach_range_n"],
    })

# per-category 聚合
cat = collections.defaultdict(lambda: {"apis": 0, "ok": 0, "inv": 0, "range_apis": 0, "dtype_cov": []})
for r in rows:
    c = cat[r["cat"]]
    c["apis"] += 1
    c["ok"] += r["ok_seeds"]
    c["inv"] += r["k3_invalid"]
    c["range_apis"] += 1 if r["range_descp_n"] > 0 else 0
    if r["dtype_cov"] is not None:
        c["dtype_cov"].append(r["dtype_cov"])
cat_out = {k: {"apis": v["apis"], "ok_seeds": v["ok"], "k3_invalid": v["inv"],
               "invalid_rate": round(v["inv"] / v["ok"], 3) if v["ok"] else None,
               "apis_with_range_descp": v["range_apis"],
               "mean_dtype_cov": round(sum(v["dtype_cov"]) / len(v["dtype_cov"]), 2) if v["dtype_cov"] else None}
           for k, v in cat.items()}

# 两档对比 = Phase A（EAGLE 人工精选 yaml，17 个）vs Phase B（all_constr 151 API）——两批 API 刻意不相交（交集=0 实测）
RANGE_WORDS = re.compile(r"between|>=|non-?negative|positive|0\s*and\s*1|range|must be", re.I)


def yaml_density(yaml_path):
    d = yaml.safe_load(open(yaml_path, encoding="utf-8"))
    cs = d.get("constraints") or {}
    ps = [k for k in cs if k != "**kwargs"]
    n = len(ps)
    dtype_n = sum(1 for k in ps if (cs[k] or {}).get("dtype"))
    # 机器可执行值域字段（range/bounds/enum/choices/values 任一）
    mach_range_n = sum(1 for k in ps if any(f in (cs[k] or {}) for f in ("range", "bounds", "enum", "choices", "values")))
    enum_listed = sum(1 for k in ps if isinstance((cs[k] or {}).get("enum") or (cs[k] or {}).get("choices"), list))
    return {"params": n, "dtype_cov": round(dtype_n / n, 2) if n else None,
            "machine_range_cov": round(mach_range_n / n, 2) if n else None}


def dir_density(d):
    fs = [os.path.join(d, f) for f in os.listdir(d) if f.endswith(".yaml")]
    sts = [yaml_density(f) for f in fs]
    return {"yamls": len(fs),
            "mean_dtype_cov": round(sum(s["dtype_cov"] or 0 for s in sts) / len(sts), 2),
            "mean_machine_range_cov": round(sum(s["machine_range_cov"] or 0 for s in sts) / len(sts), 2)}


# Phase A invalid/ok 从 replay 报告实算
pa = json.load(open(os.path.join(CC, "phaseA_replay_report.json"), encoding="utf-8"))
pa_ok = pa_inv = 0
for api, rec in pa.items():
    for s in rec.get("scripts", []):
        if s["status"] == "invalid":
            pa_inv += 1
        elif s["status"] == "ok":
            pa_ok += 1
pb_ok = sum(r["ok_seeds"] for r in rows)
pb_inv = sum(r["k3_invalid"] for r in rows)
pb_dt = round(sum(r["dtype_cov"] or 0 for r in rows) / len(rows), 2)
pb_mr = round(sum(r["mach_range_n"] for r in rows) / max(1, sum(r["sig_params"] for r in rows)), 3)

# Phase A/B invalid 率用已定案口径（§19/§24）：A=53/489（EAGLE 精选语料）；B=333/1472 全口径（含 53 件 A），
# 纯 B=280 件（本表 rows 实算，与 not_in_manifest 53 件互证）。phaseA_replay_report 的 ok/invalid 计数
# 与 census totals 混叠，不作率来源。
tiers = [
    {"tier": "PhaseA_eagle17_curated", **dir_density(EAGLE23_DIR),
     "invalid": 53, "corpus_n": 489, "invalid_rate": 0.108,
     "note": "53/489（§19 定案）；53 件=LSTM22+gru22+AvgPool8+SepConv1（not_in_manifest 精确互证）"},
    {"tier": "PhaseB_all_constr_auto", "yamls": len(rows), "mean_dtype_cov": pb_dt,
     "mean_machine_range_cov": pb_mr,
     "invalid": pb_inv, "corpus_n": pb_ok + pb_inv,
     "invalid_rate": round(pb_inv / (pb_ok + pb_inv), 3),
     "note": f"纯 Phase B {pb_inv} 件（本表 {len(rows)} API 实算）；全口径 333/1472=22.6%（§19）"},
]

# 值垃圾族 case 核对：invalid 大户的肇事参数是否 range-in-descp-only
cases = {}
for api in sorted(invalid_by_api, key=lambda a: -len(invalid_by_api[a]))[:8]:
    y = os.path.join(CONSTR, api + ".yaml")
    if not os.path.exists(y):
        continue
    d = yaml.safe_load(open(y, encoding="utf-8"))
    cs = d.get("constraints") or {}
    det = {k: {"descp_range": bool(RANGE_PAT.search((v or {}).get("descp") or "")),
               "machine_dtype": bool((v or {}).get("dtype")),
               "machine_range_field": bool((v or {}).get("range") or (v or {}).get("bounds"))}
           for k, v in cs.items() if k != "**kwargs"}
    cases[api] = {"k3_invalid": len(invalid_by_api[api]), "params": det}

# 对账：invalid_by_api 里不在 manifest 行的 API（Phase A 段等）
not_in_manifest = {api: len(v) for api, v in invalid_by_api.items() if api not in row_apis}

out = {"per_api": rows, "per_category": cat_out, "tiers": tiers,
       "invalid_apis_not_in_manifest": not_in_manifest,
       "top_invalid_case_studies": cases,
       "totals": census.get("totals"),
       "thesis": ("dtype 机器可抽→生成器遵守；值域只在 descp 自由文本→DocTer 丢弃→域外值→K3 拒。"
                  "预测：invalid 率与 range_descp 密度正相关、与 dtype_cov 无关。")}
json.dump(out, open(os.path.join(CC, "constraint_quality_attribution.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)

print("===== per-category：约束密度 × K3 invalid 率 =====")
for k, v in sorted(cat_out.items(), key=lambda kv: -(kv[1]["invalid_rate"] or 0)):
    print(f"{k:<14} apis={v['apis']:<3} ok={v['ok_seeds']:<5} invalid={v['k3_invalid']:<4} "
          f"rate={v['invalid_rate']!s:<6} range_descp_apis={v['apis_with_range_descp']:<3} dtype_cov={v['mean_dtype_cov']}")
print("\n===== 两档（Phase A EAGLE 精选 vs Phase B all_constr 自动抽取）=====")
for t in tiers:
    print(f"{t['tier']:<26} yamls={t['yamls']:<4} dtype_cov={t['mean_dtype_cov']!s:<6} "
          f"machine_range_cov={t['mean_machine_range_cov']!s:<6} invalid={t['invalid']}/{t['corpus_n']}"
          f"={t['invalid_rate']}")
nm = out.get("invalid_apis_not_in_manifest") or {}
if nm:
    print("\n===== invalid_by_api 不在 phaseB manifest 的 API（=Phase A 段）=====")
    for a, n in sorted(nm.items(), key=lambda kv: -kv[1]):
        print(f"  {a}: {n}")
print("\n===== invalid 大户 case：肇事参数值域是否只在 descp =====")
for api, d in cases.items():
    print(f"{api} (invalid={d['k3_invalid']})")
    for p, v in d["params"].items():
        if v["descp_range"] or v["machine_range_field"]:
            print(f"   {p}: descp_range={v['descp_range']} machine_range_field={v['machine_range_field']}")
print("\nsaved:", os.path.join(CC, "constraint_quality_attribution.json"))
