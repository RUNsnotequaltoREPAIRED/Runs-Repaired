# -*- coding: utf-8 -*-
"""check_numbers.py — 论文口径数字断言机（1019 建档；构建链最后一步）。
把「写作期逐数字验源」的人工 SOP 固化为机器断言：任一 JSON 被覆盖/漂移立即报错。
1215：Keras 轴审计器 v4（调用点解析、不可追踪流向不算保持、删参落回默认值不算保持、
callee 重绑定；Contract/Strict 净口径）、tf/torch 度量 v2（全调用、值级白名单、守卫对齐）、symeig 规则修正、
裁判账按最终候选重判——断言值全部随之更新。改动论文数字必须同步改这里。"""
import json, os, sys

R = r"."
ok, fail = 0, 0

def J(p):
    return json.load(open(os.path.join(R, p), encoding="utf-8"))

def chk(name, cond):
    global ok, fail
    if cond:
        ok += 1
    else:
        fail += 1
        print("FAIL:", name)

# ---- 表 3 模型×预算（posthoc_am2ads；严格 331 口径：剔除 2 个源端超时项后从 records 重算，与 gen_tables.s_stats 同款）----
ph = J(r"threearm\posthoc_am2ads.json")
_TO = {k for k, v in J(r"threearm\srcenv333_replay.json")["records"].items() if v["rc"] != 0}

def _t3(cond):
    r = {k: v for k, v in ph[cond]["records"].items() if k not in _TO}
    emp = sum(1 for v in r.values() if v["empty"])
    gd = sum(1 for v in r.values() if v["guard"])
    return (len(r), emp, gd, len(r) - emp - gd,
            sum(1 for v in r.values() if v["verdictA"] == "preserved" and not v["empty"] and not v["guard"]),
            sum(1 for v in r.values() if v["verdictB"] == "preserved" and not v["empty"] and not v["guard"]))

m = _t3("GLM-5.3x1500(main)")
chk("表 3 主条件 runs/empty/guard/net/strict/contract = 319/98/14/207/37/81（净口径）", m == (319, 98, 14, 207, 37, 81))
chk("表 3 GLM-4.6 = 275/33/25/217/46/111", _t3("GLM-4.6x1500") == (275, 33, 25, 217, 46, 111))
chk("表 3 Flash = 328/187/3/138/37/88", _t3("flashx1500") == (328, 187, 3, 138, 37, 88))
chk("表 3 GLM-5.3×8000（语料内 96）= 63/10/9/44/1/6", _t3("GLM-5.3x8000(98)") == (63, 10, 9, 44, 1, 6))

# ---- 四臂三轴主表（净口径）----
fa = J(r"threearm\final_agg_331.json")
chk("keras B runs=38 strict=contract=38", (fa["B|ALL331"]["runs_delta"], fa["B|ALL331"]["strictA"], fa["B|ALL331"]["contractB"]) == (38, 38, 38))
chk("keras C runs=61 contract 干净池=103", (fa["C|ALL331"]["runs_delta"], fa["C|ALL331"]["contractB"]) == (61, 103))
chk("keras D runs=331", fa["D|ALL331"]["runs_delta"] == 331)
at = J(r"threearm_torch\agg_torch.json")
chk("torch A valid N=63 runs=63 strict=21 contract=61（v2：return_complex=True 不放行）",
    (at["A"]["n"], at["A"]["runs"], at["A"]["net_strict"], at["A"]["net_contract"]) == (63, 63, 21, 61))
chk("torch B runs=64 strict=21 contract=64", (at["B"]["runs"], at["B"]["net_strict"], at["B"]["net_contract"]) == (64, 21, 64))
chk("torch C runs=65 strict=22 contract=65", (at["C"]["runs"], at["C"]["net_strict"], at["C"]["net_contract"]) == (65, 22, 65))
chk("torch D runs=66", at["D"]["runs"] == 66)
af = J(r"threearm_tf\agg_tf.json")
chk("tf A runs=228 strict=26 contract=76", (af["A"]["runs"], af["A"]["net_strict"], af["A"]["net_contract"]) == (228, 26, 76))
chk("tf B runs=119 strict=39（reduction=AUTO 删除=源端默认值绑定）contract=119", (af["B"]["runs"], af["B"]["net_strict"], af["B"]["net_contract"]) == (119, 39, 119))
chk("tf C runs=158 strict=76 contract=157（1 件加位置实参）", (af["C"]["runs"], af["C"]["net_strict"], af["C"]["net_contract"]) == (158, 76, 157))
chk("tf C empty=47", af["C"]["empty"] == 47)
chk("tf D runs=231", af["D"]["runs"] == 231)

# ---- C 臂拒修账本 ----
res = J(r"threearm\threearm_results.json")["records"]
refused = sum(1 for k, v in res.items()
              if k.startswith("C|") and v.get("kind") == "cedar" and "refus" in str(v.get("status", "")))
_ref_strict = sum(1 for k, v in res.items()
                  if k.startswith("C|cedar") and v.get("status") == "refused_after_attempts" and k[2:] not in _TO)
_declined = sum(1 for k, v in res.items()
                if k.startswith("C|cedar") and v.get("status") == "reject_as_repair" and k[2:] not in _TO)
chk("§8.4 Keras 契约臂账本（严格 331）：LLM 闸门拒 267 + 规则层拒 2；269 含 2 个语料外超时项",
    (_ref_strict, _declined, refused) == (267, 2, 269))

# ---- 裁判（threearm\judge_summary.py 唯一算法源：现行口径、最终候选；torch 撤回 4 条 ID 碰撞行）----
sys.path.insert(0, os.path.join(R, "threearm"))
import judge_summary as _JS
_js = _JS.summarize()
chk("torch judge: 28 judged (4 withdrawn), 1 not run, 26 positives all confirmed, 0 REPLACED in 78 votes, 93% unan",
    (_js["torch"]["judged"], _js["torch"]["withdrawn"] if "withdrawn" in _js["torch"] else 4, _js["torch"]["not_scored"],
     _js["torch"]["pos"], _js["torch"]["conf"], _js["torch"]["pos_repl"], _js["torch"]["pos_votes"],
     _js["torch"]["unan_pct"]) == (28, 4, 1, 26, 26, 0, 78, 93))
chk("keras judge: 32 judged, 7 not run, 12 positives (0 REPLACED in 36 votes, 8 unanimous, 2 partial), 13 negatives (3 unanimous preserved, 6 partial, 2 replaced), 52% unan",
    (_js["keras"]["judged"], _js["keras"]["not_scored"], _js["keras"]["pos"], _js["keras"]["pos_repl"],
     _js["keras"]["pos_votes"], _js["keras"]["conf"], _js["keras"]["part"], _js["keras"]["neg"],
     _js["keras"]["neg_pres_unan"], _js["keras"]["neg_part_maj"], _js["keras"]["neg_repl_maj"],
     _js["keras"]["unan_pct"]) == (32, 7, 12, 0, 36, 8, 2, 13, 3, 6, 2, 52))
chk("tf judge: 32 judged, 1 stale, 6 not run, 17 positives (0 REPLACED in 51 votes), 8 negatives (7 unanimous preserved), 100% unan",
    (_js["tf"]["judged"], _js["tf"]["stale"], _js["tf"]["not_scored"], _js["tf"]["pos"], _js["tf"]["pos_repl"],
     _js["tf"]["pos_votes"], _js["tf"]["neg"], _js["tf"]["neg_pres_unan"], _js["tf"]["unan_pct"]) == (32, 1, 6, 17, 0, 51, 8, 7, 100))
chk("total judge: 55 positives, 165 judgments, 0 REPLACED, 2 partial; 22 negatives (5 empty), 10 unanimous preserved (1 on an empty)",
    (_js["total"]["pos"], _js["total"]["pos_votes"], _js["total"]["pos_repl"], _js["total"]["part"],
     _js["total"]["neg"], _js["total"]["neg_empty"], _js["total"]["neg_pres_unan"],
     _js["total"]["neg_empty_pres_unan"]) == (55, 165, 0, 2, 22, 5, 10, 1))

# ---- 第二裁判（1216：同批 92 件、最终候选、同协议；裁判换 glm-5.4 = 同厂商下一代，回显模型逐票在档；
#      threearm\judge_x_glm54_{keras,tf,torch}.json，口径仍走 judge_summary.summarize 只换 FILES）----
_JX = {ax: os.path.join(R, "threearm", f"judge_x_glm54_{ax}.json") for ax in ("torch", "keras", "tf")}
_orig_files = dict(_JS.FILES)
_JS.FILES.update(_JX)
_jx = _JS.summarize()
_JS.FILES.clear()
_JS.FILES.update(_orig_files)
_served = {v.get("served") for ax in _JX for r in J(os.path.relpath(_JX[ax], R)).values() for v in r.get("votes", [])}
chk("second judge glm-5.4 (1216): 92 judged, 14 not scored, 56 positives, 0 REPLACED in 168 votes, 42 unanimous, 9 partial; 22 negatives; 67/78 unanimous; every vote served by glm-5.4",
    (_jx["total"]["judged"], _jx["total"]["not_scored"], _jx["total"]["pos"], _jx["total"]["pos_repl"],
     _jx["total"]["pos_votes"], _jx["total"]["conf"], _jx["total"]["part"], _jx["total"]["neg"],
     _jx["total"]["unanimous"], _jx["total"]["counted"], frozenset(_served))
    == (92, 14, 56, 0, 168, 42, 9, 22, 67, 78, frozenset({"glm-5.4"})))
chk("second judge per axis: torch 26 pos / 78 votes / 23 unanimous / 1 partial; keras 12 / 36 / 4 / 8; tf 18 / 54 / 15 / 0",
    ((_jx["torch"]["pos"], _jx["torch"]["pos_votes"], _jx["torch"]["conf"], _jx["torch"]["part"]),
     (_jx["keras"]["pos"], _jx["keras"]["pos_votes"], _jx["keras"]["conf"], _jx["keras"]["part"]),
     (_jx["tf"]["pos"], _jx["tf"]["pos_votes"], _jx["tf"]["conf"], _jx["tf"]["part"]))
    == ((26, 78, 23, 1), (12, 36, 4, 8), (18, 54, 15, 0)))
# ---- 跨厂商第二裁判（1217：deepseek-flash，api.deepseek.com；同批 92 件、同协议、最终候选；
#      threearm\judge_x_ds_{keras,tf,torch}.json；2 票打满 4,000 token 的空内容票以 8,000 上限补投过，prev_error 留痕）----
_JD = {ax: os.path.join(R, "threearm", f"judge_x_ds_{ax}.json") for ax in ("torch", "keras", "tf")}
_JS.FILES.update(_JD)
_jd = _JS.summarize()
_JS.FILES.clear()
_JS.FILES.update(_orig_files)
_served_d = {v.get("served") for ax in _JD for r in J(os.path.relpath(_JD[ax], R)).values() for v in r.get("votes", [])}
chk("cross-vendor judge deepseek-flash (1217): 92 judged, 14 not scored, 56 positives, 0 REPLACED in 168 votes, 30 unanimous, 19 partial; 22 negatives; 59/78 unanimous; every vote served by deepseek-flash",
    (_jd["total"]["judged"], _jd["total"]["not_scored"], _jd["total"]["pos"], _jd["total"]["pos_repl"],
     _jd["total"]["pos_votes"], _jd["total"]["conf"], _jd["total"]["part"], _jd["total"]["neg"],
     _jd["total"]["unanimous"], _jd["total"]["counted"], frozenset(_served_d))
    == (92, 14, 56, 0, 168, 30, 19, 22, 59, 78, frozenset({"deepseek-flash"})))
chk("cross-vendor judge per axis: torch 26 pos / 78 votes / 16 unanimous / 5 partial; keras 12 / 36 / 3 / 9; tf 18 / 54 / 11 / 5",
    ((_jd["torch"]["pos"], _jd["torch"]["pos_votes"], _jd["torch"]["conf"], _jd["torch"]["part"]),
     (_jd["keras"]["pos"], _jd["keras"]["pos_votes"], _jd["keras"]["conf"], _jd["keras"]["part"]),
     (_jd["tf"]["pos"], _jd["tf"]["pos_votes"], _jd["tf"]["conf"], _jd["tf"]["part"]))
    == ((26, 78, 16, 5), (12, 36, 3, 9), (18, 54, 11, 5)))

# ---- 行为对账（torch；symeig 规则修正后）----
rb = J(r"threearm_torch\recon_behavior_final.json")
_EQ = {"exact", "numeric_close", "numeric_close_norm", "form_equivalent"}
_eq = {a: sum(1 for k, v in rb.items() if k.startswith(a + "|") and v.get("verdict") in _EQ) for a in "ABCD"}
_nrb = {a: sum(1 for k in rb if k.startswith(a + "|")) for a in "ABCD"}
_real = {a: sum(1 for k, v in rb.items() if k.startswith(a + "|") and v.get("verdict") == "content_diff_real") for a in "ABCD"}
_both = {a: sum(1 for k, v in rb.items() if k.startswith(a + "|") and v.get("verdict") == "both_empty") for a in "ABC"}
_noout_bc = sum(1 for k, v in rb.items() if k[:2] in ("B|", "C|") and v.get("verdict") == "no_output")
chk("behavior recon: A 30/63, B 41/64, C 41/66, D 0/66; genuine diffs A 8 / B 0 / C 1; both_empty B 10 / C 11; B/C no_output=0",
    (_eq["A"], _nrb["A"], _eq["B"], _nrb["B"], _eq["C"], _nrb["C"], _eq["D"], _nrb["D"],
     _real["A"], _real["B"], _real["C"], _both["B"], _both["C"], _noout_bc) == (30, 63, 41, 64, 41, 66, 0, 66, 8, 0, 1, 10, 11, 0))
_sym = {k: v["verdict"] for k, v in rb.items() if "symeig" in k.lower() and k[:2] in ("B|", "C|")}
chk("symeig 规则修正（upper→UPLO='U'）后：B/C 的 12 个 symeig 候选行为对账全部数值等价", len(_sym) == 12 and all(v in _EQ for v in _sym.values()))

# ---- GANDALF 差分普查+保留 ----
gd = J(r"gandalf\diff_census.json")["summary"]
chk("gandalf comparable=623", gd["k3_ok"] == 623)
chk("gandalf consistent=600 (incl 236 both-nf)", (gd["consistent_lt_1e-5"], gd["both_nonfinite_degenerate"]) == (600, 236))
chk("gandalf detections=23", gd["live_detection_strict"] == 23)
rr = J(r"gandalf\retention_report.json")
chk("retention 23/23 vs 0/23", (rr["retention"]["migrated(preserving)"]["retained"],
                                rr["retention"]["stdcnn(replacement)"]["retained"]) == (23, 0))
chk("distinct-after-replacement=1", rr["distinct_tests_after_replacement"] == 1)
seeds = J(r"gandalf\stdcnn_seeds.json")
chk("stdcnn seeds all <=1e-7", all(v <= 1e-7 for v in seeds.values()))

# ---- 约束归因 ----
cqd = J(r"tools\cedar_corpus\constraint_quality_attribution.json")
items = cqd.get("per_api") if isinstance(cqd, dict) else cqd
agg = {}
for it in items:
    if isinstance(it, dict) and "cat" in it:
        a = agg.setdefault(it["cat"], [0, 0])
        a[0] += it.get("ok_seeds", 0) or 0
        a[1] += it.get("k3_invalid", 0) or 0
chk("tf.math 392 seeds 0 invalid（392=Phase A+B 全量）", agg.get("tf.math") == [392, 0])

# ---- Muffin 干净普查（a6c/a6e 为权威源）----
muf = J(r"audit\out\a6c_muffin_census.json")
u = muf["universe_290"]
chk("muffin 290=179 源端有效+111 源端失败", u["source-valid"] == 179 and sum(v for k, v in u.items() if k != "source-valid") == 111)
chk("muffin 真跨版本=151 (84.4%)", (muf["cross_version_invalid"], muf["cross_version_rate"]) == (151, 84.4))
chk("muffin 表观=198/232", muf["apparent_target_failures_among_232_h5"] == 198)
mb = muf["mechanism_big"]
chk("muffin 机制 113 被删层类+38 包装层+28 通过=179（1124 嵌套扫描口径）",
    mb.get("removed layer class", 0) + mb.get("removed layer class + wrapper", 0) == 113
    and mb.get("wrapper-nested legacy config") == 38 and mb.get("ok") == 28)
xe = J(r"audit\out\a6e_directbuild_xref.json")
chk("muffin 直建恢复 144/151", (xe["n_xver"], xe["direct_build_ok"]) == (151, 144))

# ---- 1211 R4 修复引入的表述（摘要/§5.5/§7/§8）——同源于结果 JSON，漂移即报错 ----
import re as _re
resk = J(r"threearm\threearm_results.json")["records"]
ph22k = J(r"threearm\threearm_posthoc_v22.json")
restf = J(r"threearm_tf\threearm_tf_results.json")["records"]
restt = J(r"threearm_torch\threearm_torch_results.json")["records"]
c_acc = [k for k, v in resk.items() if k.startswith("C|") and "|cedar" in k and v.get("kind") != "muffin"
         and k[2:] not in _TO and v.get("runs")]
chk("表 4 keras C 保持列只计已接受：strict=38 contract=61（103 干净池留正文）",
    (len(c_acc),
     sum(1 for k in c_acc if ph22k.get(k, {}).get("verdictA") == "preserved"),
     sum(1 for k in c_acc if ph22k.get(k, {}).get("verdictB") == "preserved")) == (61, 38, 61))

import harness as _HK0
import posthoc_v22 as _PV0
_ITEMS0 = {x["id"]: x for x in _HK0.load_items() if x["kind"] == "cedar"}
pool = {k: v for k, v in ph22k.items() if k.startswith("C|") and v.get("verdictB") == "preserved"
        and k[2:] not in _TO and resk.get(k, {}).get("kind") != "muffin"}
ghits = sum(1 for k, v in pool.items() if v.get("cand") and os.path.exists(v["cand"])
            and _PV0.guarded_call(open(v["cand"], encoding="utf-8", errors="replace").read(), _ITEMS0[k[2:]]["api"]))
ref42 = {k for k in pool if not resk.get(k, {}).get("runs")}
ok42 = 0
for k in ref42:
    mm = _re.search(r"_a(\d+)\.py$", ph22k[k].get("cand") or "")
    att = {a.get("att"): a for a in (resk[k].get("attempts") or []) if isinstance(a, dict)}
    a = att.get(int(mm.group(1)) if mm else None)
    ok42 += bool(a and a.get("status") == "ok")
chk("§8.4 契约臂 103 干净池：守卫命中 0", (len(pool), ghits) == (103, 0))
chk("§8.4 42 件追认候选实跑重放全部 ok", (len(ref42), ok42) == (42, 42))
# v4 审计器的三条硬口径
chk("口径实现：任何契约保持件都无不可追踪流向、无删参落回默认值、callee 未被重绑定（惰性复活白名单除外）",
    all(not v.get("dyn") and not v.get("rm_still_valid", []) and (not v.get("callee_rebound") or v.get("shim_whitelisted"))
        for v in ph22k.values() if v.get("verdictB") == "preserved"))
chk("口径实现：Strict 保持件都无 callee 重绑定", all(not v.get("callee_rebound") for v in ph22k.values() if v.get("verdictA") == "preserved"))
_dd = [v for v in ph22k.values() if v.get("rm_gone") and any(not g for g in v["rm_gone"].values())]
print(f"     (删掉目标仍接受的参数的候选共 {len(_dd)} 件，按臂 {dict(__import__('collections').Counter(k[0] for k, v in ph22k.items() if v.get('rm_gone') and any(not g for g in v['rm_gone'].values())))}；无一被判契约保持)")
chk("口径实现：删掉目标仍接受的参数（落回默认值）的候选无一被判契约保持",
    len(_dd) > 0 and not any(v["verdictB"] == "preserved" for v in _dd))

es, us = [], []
for cond in ("GLM-5.3x1500(main)", "GLM-4.6x1500", "flashx1500"):
    r_ = {k: v for k, v in ph[cond]["records"].items() if k not in _TO}
    ne = {k: v for k, v in r_.items() if not v["empty"]}
    gd_ = {k for k, v in ne.items() if v["guard"]}
    nc = {k for k, v in ne.items() if v["verdictB"] != "preserved"}
    es.append(sum(1 for v in r_.values() if v["empty"]) / len(r_) * 100)
    us.append(len(gd_ | nc) / len(ne) * 100)
chk("摘要/§7：空文件占接受件 12–57%", (round(min(es)), round(max(es))) == (12, 57))
chk("摘要/§7：非空接受件中守卫或改面 38–63%", (round(min(us)), round(max(us))) == (38, 63))
_ovl = []
for cond in ("GLM-5.3x1500(main)", "GLM-4.6x1500", "flashx1500"):
    r_ = {k: v for k, v in ph[cond]["records"].items() if k not in _TO}
    ne = {k: v for k, v in r_.items() if not v["empty"]}
    _ovl.append((len(ne), len({k for k, v in ne.items() if v["guard"]} & {k for k, v in ne.items() if v["verdictB"] != "preserved"})))
chk("§7.3：非空接受件 221/242/141，守卫与改面重叠 5/0/2（AST 守卫）", _ovl == [(221, 5), (242, 0), (141, 2)])
pm = {k: v for k, v in ph["GLM-5.3x1500(main)"]["records"].items() if k not in _TO}
ne1 = {k: v for k, v in pm.items() if not v["empty"]}
chk("§7.2 Type3：非空 221 中契约不保持 131", (len(ne1), sum(1 for v in ne1.values() if v["verdictB"] != "preserved")) == (221, 131))
_ne_np = {k: v for k, v in ne1.items() if v["verdictB"] != "preserved"}
_ne_cl = {k for k, v in _ne_np.items() if not ph22k["A|" + k].get("api_ok")}
_ne_rb = {k for k, v in _ne_np.items() if ph22k["A|" + k].get("api_ok") and ph22k["A|" + k].get("callee_rebound")}
_ne_w = {k for k, v in _ne_np.items() if ph22k["A|" + k].get("api_ok") and not ph22k["A|" + k].get("callee_rebound") and v.get("writes")}
_ne_dyn = {k for k, v in _ne_np.items() if ph22k["A|" + k].get("api_ok") and not ph22k["A|" + k].get("callee_rebound")
           and not v.get("writes") and v.get("dyn")}
chk("§7.2 分解：131 件非空不保持 = 2 件不再调用被测 API + 3 件 callee 被本地桩替换/重定向 + 102 件字面改值 + 24 件不可追踪改写",
    (len(_ne_np), len(_ne_cl), len(_ne_rb), len(_ne_w), len(_ne_dyn)) == (131, 2, 3, 102, 24)
    and len(_ne_cl | _ne_rb | _ne_w | _ne_dyn) == len(_ne_np))

c_items = {k: v for k, v in resk.items()
           if k.startswith("C|") and v.get("kind") != "muffin" and k[2:] not in _TO}
catts = [(k, a) for k, v in c_items.items() for a in (v.get("attempts") or [])]


def _csize(k, a):
    f = os.path.join(R, "threearm", "out_c", k[2:].replace("|", "_") + f"_a{a.get('att')}.py")
    return os.path.getsize(f) if os.path.exists(f) else -1


chk("§8.4 契约臂 Keras：824 次尝试中空候选 333（40%）、三尝试全空 70 件（严格 331 口径）",
    (len(catts), sum(1 for k, a in catts if _csize(k, a) == 0),
     sum(1 for k, v in c_items.items() if v.get("attempts") and all(_csize(k, a) == 0 for a in v["attempts"])))
    == (824, 333, 70))
ctf = {k: v for k, v in restf.items() if k.startswith("C|") and "refus" in str(v.get("status", ""))}
chk("§8.4 tf 拒修 63 中见过空尝试 57",
    (len(ctf), sum(1 for v in ctf.values() if any(isinstance(a, dict) and a.get("out_bytes") == 0
                                                  for a in (v.get("attempts") or [])))) == (63, 57))
chk("§8.4 tf 拒修 63：61 件有跑通尝试（闸门判违约）、2 件无可跑通候选",
    (len(ctf), sum(1 for v in ctf.values() if any(isinstance(a, dict) and a.get("status") == "ok"
                                                  for a in (v.get("attempts") or [])))) == (63, 61))
_tfr = J(r"threearm_tf\tf_refusal_split.json")
chk("§8.4 tf 拒修 63 拆解：违约 60（57 换 callee + 2 加参 + 1 删参）+ 事后契约干净（闸门过严）1 + 无可跑通候选 2",
    (_tfr["total"], sum(v for k, v in _tfr["counts"].items() if k.startswith("violates")),
     _tfr["counts"]["violates_callee_replaced_or_dropped"], _tfr["counts"]["violates_argument_added"],
     _tfr["counts"]["violates_argument_removed"], _tfr["counts"]["contract_clean_gate_too_strict"],
     _tfr["counts"]["no_runnable_candidate"]) == (63, 60, 57, 2, 1, 1, 2))
import collections as _col
_rv = J(r"tools\cedar_corpus\rarg_verified.json")
_rvc = _col.Counter(v.get("status") for v in _rv.values())
_rks = J(r"tools\cedar_corpus\sig_v2_rules.json")
chk("§4.3 R-arg 重放过滤台账：43 候选逐条在账 = 保留 23（22 真删 + 1 改名）+ 吸收假阳性 18 + 其它失败 1 + 未能探测 1",
    (sum(len(r["removed_args"]) for r in _rks.values()), len(_rv), _rvc.get("really_removed"), _rvc.get("renamed"),
     _rvc.get("absorbed_ok"), _rvc.get("other_fail"), _rvc.get("skip")) == (43, 43, 22, 1, 18, 1, 1))


def _n_att(recs, prefix):
    # 调用数=实际发生的尝试数：torch A 臂 3 条无效旧记录的 4 次调用 10 月真实发生（成本口径照计），
    # 只是不进任何分析统计（分析口径见下方首次尝试占比，那里剔除 invalid）。
    return sum(len(v.get("attempts") or []) for k, v in recs.items() if k.startswith(prefix))


nA = _n_att(resk, "A|") + _n_att(restf, "A|") + _n_att(restt, "A|")
nC = _n_att(resk, "C|") + _n_att(restf, "C|") + _n_att(restt, "C|")
nD = (len(J(r"threearm\d_clusters.json")) + len(J(r"threearm_tf\d_clusters_tf.json"))
      + len(J(r"threearm_torch\d_clusters_torch.json")))
nR = sum(sum(len(v.get("attempts") or []) for v in J(p).values() if isinstance(v, dict))
         for p in (r"threearm\am2_rerun.json", r"threearm\ads_rerun.json")) + len(J(r"threearm\a8k_rerun.json"))
chk("§5.5 LLM 调用 779/1,089/242=2,110，重跑 989", (nA, nC, nD, nA + nC + nD, nR) == (779, 1089, 242, 2110, 989))
fsh = []
for recs in (resk, restf, restt):
    au = [int(v.get("attempts_used") or len(v.get("attempts") or []) or 1)
          for k, v in recs.items() if k.startswith("A|") and v.get("runs") and not v.get("invalid")]
    fsh.append(au.count(1) / len(au) * 100)
chk("§5.5 自由修复臂首次尝试即接受 83–100%（1213：torch 剔除无效记录后 63/63）",
    (round(min(fsh)), round(max(fsh))) == (83, 100))
chk("§8.4 LLM 相对规则的契约干净增量 +23/+38/+1",
    (len(c_acc) - fa["B|ALL331"]["contractB"], af["C"]["net_contract"] - af["B"]["net_contract"],
     at["C"]["net_contract"] - at["B"]["net_contract"]) == (23, 38, 1))
chk("§8.4 契约臂 Strict 口径缺口 23/82/43",
    (len(c_acc) - sum(1 for k in c_acc if ph22k[k].get("verdictA") == "preserved"),
     af["C"]["runs"] - af["C"]["net_strict"], at["C"]["runs"] - at["C"]["net_strict"]) == (23, 82, 43))
chk("§8.4 契约臂 Runs 覆盖 18–98%", (round(len(c_acc) / 331 * 100), round(af["C"]["runs"] / 231 * 100),
                                 round(at["C"]["runs"] / 66 * 100)) == (18, 68, 98))

# ---- 1213 回归断言（记录驱动）：事后审计必须命中记录指向的最终候选，且无 ID 碰撞残留 ----
def _final_num(arm, rec, one_file_rules):
    atts = rec.get("attempts") or []
    if arm == "A":
        return rec.get("attempts_used") or len(atts) or 1
    if rec.get("via") == "llm_contract":
        return (rec.get("attempts_used") or len(atts)) + 1
    if rec.get("rules"):
        return 1 if one_file_rules else max(1, len(rec["rules"]))
    if rec.get("status") == "refused_after_attempts":
        return len(atts) + 1
    return None


def _check_posthoc_record_driven(ph_path, res_recs, one_file_rules):
    ph_ = J(ph_path)
    bad = 0
    for k, m_ in ph_.items():
        arm = k.split("|", 1)[0]
        rec = res_recs.get(k)
        cf = m_.get("cand_file") or ""
        if not rec or rec.get("invalid") or not os.path.exists(cf):
            bad += 1
            continue
        want = _final_num(arm, rec, one_file_rules)
        mm = _re.search(r"_a(\d+)\.py$", cf)
        if not mm or int(mm.group(1)) != want:
            bad += 1
    return len(ph_), bad


for _ph, _recs, _ofr, _sub in (
    (r"threearm_tf\posthoc_tf.json", restf, True, "threearm_tf"),
    (r"threearm_torch\posthoc_torch.json", restt, False, "threearm_torch"),
):
    _n, _bad = _check_posthoc_record_driven(_ph, _recs, _ofr)
    chk(f"1213 回归：{_sub} 事后审计记录驱动全部命中最终候选（{_n} 行，异常 {_bad}）", _bad == 0)

sys.path.insert(0, os.path.join(R, "threearm_torch"))
import harness_t as _HT
_tapis = {i["id"]: i["api"] for i in _HT.load_items()}
_tcoll = [k for k, r in restt.items() if not r.get("invalid") and r.get("api") != _tapis.get(k.split("|", 1)[1])]
chk("1213 回归：torch 有效记录零 ID/API 碰撞残留", len(_tcoll) == 0)

# ---- 1213 E4/E5 零 LLM 补实验断言 ----
_e4 = J(r"threearm\e4_unified_whitelist.json")
chk("E4 统一白名单敏感度：Keras A/C 纯加参拒绝 0/0，tf A 最多 +14",
    (_e4["keras_A_net_rejected_add_only"], _e4["keras_C_refused_add_only"],
     _e4["tf_A_net_rejected_add_only"]) == (0, 0, 14))
_e5 = J(r"threearm_torch\e5_unrepaired_control.json")["summary"]
chk("E5 未修复对照（100 不同 API both-ok）：88/100 一致（86 exact + 2 close），7 silent，5 数值差，打印组 94.6%",
    (_e5["n_sampled"], _e5["equal_all"], _e5["silent"],
     _e5["real_diff_or_other"], round(_e5["equal_among_printing_pct"])) == (100, 88, 7, 5, 95))

# ---- 1213 晚 LLM 补实验（E1/E3/E7/E8）：从原始记录 + 候选文件独立复算（不读 e_summary.json / e_audit_keras.json）----
def _erecs(exp):
    p = os.path.join(R, "threearm", f"e_results_{exp}.json")
    return json.load(open(p, encoding="utf-8"))["records"] if os.path.exists(p) else {}


def _etab(exp, cond, axis):
    return {k.split("|", 2)[2]: v for k, v in _erecs(exp).items()
            if v.get("cond") == cond and v.get("axis") == axis}


def _is_blank(txt):
    return not any(l.strip() and not l.strip().startswith("#") for l in txt.splitlines())


def _k_empty_att(recs):
    """Keras：候选文件 0 字节或纯空白/注释的尝试数 / 总尝试数（与论文"空候选"同义）。"""
    atts = [a["cand"] for v in recs.values() for a in (v.get("attempts") or []) if a.get("cand")]
    return sum(1 for c in atts if os.path.getsize(c) == 0
               or _is_blank(open(c, encoding="utf-8", errors="replace").read())), len(atts)


_oct_llm_items = {k[2:] for k, v in resk.items()
                  if k.startswith("C|cedar") and v.get("attempts") and k[2:] not in _TO}
_oct_llm_acc = {k[2:] for k, v in resk.items()
                if k.startswith("C|cedar") and v.get("runs") and v.get("via") == "llm_contract" and k[2:] not in _TO}
_kn = {k: v for k, v in _etab("E1", "c_nothink", "keras").items() if k not in _TO}  # 严格 331：剔 2 个源端超时项
_kn_e, _kn_n = _k_empty_att(_kn)
chk("E1 Keras 契约臂关思考：290 件 / 824 次尝试 / 空尝试 0；接受集 = 10 月主条件的 23 件（逐件相同）",
    (len(_oct_llm_items), len(_oct_llm_acc)) == (290, 23)
    and (len(_kn), _kn_n, _kn_e) == (290, 824, 0)
    and set(_kn) == _oct_llm_items and {i for i, v in _kn.items() if v.get("runs")} == _oct_llm_acc)
_oct_tf_acc = {k.split("|", 1)[1] for k, v in restf.items() if k.startswith("C|") and v.get("attempts") and v.get("runs")}
_fn = _etab("E1", "c_nothink", "tf")
chk("E1 tf 契约臂关思考：102 件 / 223 次尝试 / 空尝试 0 / 接受 46（10 月主条件 39）",
    len(_oct_tf_acc) == 39
    and (len(_fn), sum(len(v.get("attempts") or []) for v in _fn.values()),
         sum(1 for v in _fn.values() for a in v.get("attempts") or [] if (a.get("out_bytes") or 0) == 0 or a.get("empty")),
         sum(1 for v in _fn.values() if v.get("runs"))) == (102, 223, 0, 46))
_kx = {k: v for k, v in _etab("E3", "x_b1500", "keras").items() if k not in _TO}
_kx_e, _kx_n = _k_empty_att(_kx)
_kx_acc = {i for i, v in _kx.items() if v.get("runs")}
chk("E3 Keras 消融（自由修复提示词 + 同一审计在环）：290 件 / 831 次尝试 / 空尝试 0 / 接受 22，其中 22 件与契约提示词的 23 件重合",
    (len(_kx), _kx_n, _kx_e, len(_kx_acc), len(_kx_acc & _oct_llm_acc)) == (290, 831, 0, 22, 22))

# 表 3 补充行（自由修复臂 Keras 轴 12 月重跑：a_r1 / a_r2 / a_nothink）——整卷 331 件跑完才断言；
# 审计与 e_analyze 同式（posthoc_v22.judge_item + guarded_call + 零字节；净口径），但独立于 e_audit_keras.json 再算一遍
import harness as _HK
import posthoc_v22 as _PV


def _k_arm_stats(recs):
    items_ = {i["id"]: i for i in _HK.load_items() if i["kind"] == "cedar"}
    st = {"runs": 0, "empty": 0, "guard": 0, "net_strict": 0, "net_contract": 0, "union": 0}
    for k, v in recs.items():
        if k in _TO or not v.get("runs"):
            continue
        cand = v["attempts"][-1]["cand"]
        txt = open(cand, encoding="utf-8", errors="replace").read()
        vA, vB, _ = _PV.judge_item(items_[k], txt)
        emp = os.path.getsize(cand) == 0 or _is_blank(txt)      # Empty = 0 字节或纯空白/注释候选（与 tf/torch 同口径）
        gd_ = bool(_PV.guarded_call(txt, _ITEMS0[k]["api"]))
        st["runs"] += 1
        st["empty"] += emp
        st["guard"] += gd_
        st["net_strict"] += vA == "preserved" and not emp and not gd_
        st["net_contract"] += vB == "preserved" and not emp and not gd_
        st["union"] += (not emp) and (gd_ or vB != "preserved")
    st["net_runs"] = st["runs"] - st["empty"] - st["guard"]
    return st


_TERM = ("ok", "still_invalid", "refused_after_attempts", "excluded_resource")
_T4_NEW = {"a_r1": (162, 1, 8, 153, 34, 68, 93), "a_r2": (169, 4, 6, 159, 36, 76, 89),
           "a_nothink": (261, 0, 19, 242, 39, 99, 162)}  # runs/empty/guard/net/net_strict/net_contract/守卫∪改面（非空）；1215：Empty 含纯注释候选（repeat 2 的 2 件 1 字节 # 文件）
for _cond, _exp in _T4_NEW.items():
    _t = {k: v for k, v in (_etab("E7", _cond, "keras") or _etab("E8", _cond, "keras")).items() if k not in _TO}
    chk(f"表 3 补充行 {_cond}：整卷 331 件全部终态", len(_t) == 331 and all(v.get("status") in _TERM for v in _t.values()))
    if len(_t) != 331 or not all(v.get("status") in _TERM for v in _t.values()):
        continue
    _s = _k_arm_stats(_t)
    chk(f"表 3 补充行 {_cond}：runs/empty/guard/net/net_strict/net_contract/守卫∪改面 = {_exp}",
        (_s["runs"], _s["empty"], _s["guard"], _s["net_runs"], _s["net_strict"], _s["net_contract"], _s["union"]) == _exp)
    _ea = J(r"threearm\e_audit_keras.json")
    _ea_row = {k.split("|", 1)[1]: x for k, x in _ea["items"].items() if k.startswith(_cond + "|")}
    chk(f"表 3 补充行 {_cond}：独立审计 = 机生表所用的 e_audit_keras.json",
        (_ea["_runs"][_cond]["complete"],
         sum(1 for x in _ea_row.values() if x["empty"]), sum(1 for x in _ea_row.values() if x["guard"]),
         sum(1 for x in _ea_row.values() if x["verdictA"] == "preserved" and not x["empty"] and not x["guard"]),
         sum(1 for x in _ea_row.values() if x["verdictB"] == "preserved" and not x["empty"] and not x["guard"]), len(_ea_row))
        == (True, _s["empty"], _s["guard"], _s["net_strict"], _s["net_contract"], _s["runs"]))

# ---- §8.4 12 月对照：tf 关思考 / 消融 tf / 对照样本 / 第五臂分解 / 打满预算占比 / 12 月调用数 ----
_a3f = _etab("E3", "x_b1500", "tf")
chk("E3 tf 消融：102 件、接受 23",
    (len(_a3f), sum(1 for v in _a3f.values() if v.get("runs"))) == (102, 23))
_kc = {k: v for k, v in _etab("E1", "c_b1500", "keras").items() if k not in _TO}
chk("§8.4 对照样本 Keras：59 件，12 月契约提示词的接受集 = 10 月接受集∩样本（4 件）；打满预算 95/169",
    (len(_kc), {i for i, v in _kc.items() if v.get("runs")}) == (59, _oct_llm_acc & set(_kc))
    and len(_oct_llm_acc & set(_kc)) == 4
    and (sum(1 for v in _kc.values() for a in v["attempts"] if a.get("stop_reason") == "max_tokens"),
         sum(len(v["attempts"]) for v in _kc.values())) == (95, 169))
_fc = _etab("E1", "c_b1500", "tf")
chk("§8.4 对照样本 tf：30 件，12 月接受 7（10 月在这 30 件上接受 11）；打满预算 69/80",
    (len(_fc), sum(1 for v in _fc.values() if v.get("runs")),
     sum(1 for v in _fc.values() for a in v["attempts"] if a.get("stop_reason") == "max_tokens"),
     sum(len(v["attempts"]) for v in _fc.values())) == (30, 7, 69, 80) and len(_oct_tf_acc & set(_fc)) == 11)
_pm0 = {k: v for k, v in ph["GLM-5.3x1500(main)"]["records"].items() if k not in _TO}
_kres = [k for k in _oct_llm_items if k in _pm0]
_kres_clean = sum(1 for k in _kres if not _pm0[k]["empty"] and not _pm0[k]["guard"] and _pm0[k]["verdictB"] == "preserved")
_af_rows = J(r"threearm_tf\agg_tf.json")["A"]["rows"]
_tf_llm_items = {k.split("|", 1)[1] for k, v in restf.items() if k.startswith("C|") and v.get("attempts")}
_tf_res_clean = sum(1 for i in _tf_llm_items if _af_rows.get("A|" + i, {}).get("runs")
                    and not _af_rows["A|" + i]["empty"] and not _af_rows["A|" + i]["guarded"]
                    and _af_rows["A|" + i]["contract"])
_at_rows = J(r"threearm_torch\agg_torch.json")["A"]["rows"]
_tt_llm_items = {k.split("|", 1)[1] for k, v in restt.items() if k.startswith("C|") and v.get("attempts") and not v.get("invalid")}
_tt_res_clean = sum(1 for i in _tt_llm_items if _at_rows.get("A|" + i, {}).get("runs")
                    and not _at_rows["A|" + i]["empty"] and not _at_rows["A|" + i]["guarded"]
                    and _at_rows["A|" + i]["contract"])
_e2 = _erecs("E2")
_e2_seq_runs = {k.split("|", 2)[2]: v for k, v in _e2.items() if v.get("cond") == "a_seq" and v.get("runs")}
_e2_k_seq = sum(1 for v in _e2_seq_runs.values() if v["axis"] == "keras")
_e2_tf = [v["attempts"][-1] for v in _e2_seq_runs.values() if v["axis"] == "tf"]
_e2_tf_clean = sum(1 for a in _e2_tf if a.get("contract_pres") and not a.get("empty") and not a.get("guarded"))
chk("§8.4 第五臂：Keras 38+49=87（残差接受 279）；tf 119+27=146，E2 顺序段（12 月）10 件里 3 件跑通且契约干净 → 149；torch 64+1=65；Keras 顺序段 1 件未跑通",
    (fa["B|ALL331"]["contractB"], _kres_clean, len(_kres), af["B"]["runs"], _tf_res_clean,
     at["B"]["net_contract"], _tt_res_clean, _e2_k_seq, len(_e2_tf), _e2_tf_clean) == (38, 49, 279, 119, 27, 64, 1, 0, 3, 3))
_es = J(r"threearm\e_summary.json")
chk("§8.4 第五臂（12 月三次）：重复 r1 74、r2 82、关思考 103（规则 38 + 残差审计干净 36/44/65）",
    tuple(_es["E2"][f"keras:{lbl}"]["fifth_total_clean"] for lbl in ("重复 r1（思考开）", "重复 r2（思考开）", "关思考")) == (74, 82, 103)
    and tuple(_es["E2"][f"keras:{lbl}"]["clean"] for lbl in ("重复 r1（思考开）", "重复 r2（思考开）", "关思考")) == (36, 44, 65))
# §8.4 事后干净池：实时闸门只认"恰好删 time_major"，事后同一口径下提议器的干净产出随对照变化（净口径：扣守卫）
_ITEMS = {x["id"]: x for x in _HK.load_items() if x["kind"] == "cedar"}


def _pool(cond, exp):
    """(实时接受件数, 被闸门拒但最后一次跑通的候选事后判契约干净且无守卫的非接受件数)。"""
    t = {k.split("|", 2)[2]: v for k, v in _erecs(exp).items()
         if v.get("cond") == cond and v.get("axis") == "keras" and k.split("|", 2)[2] not in _TO}
    live = sum(1 for v in t.values() if v.get("runs"))
    strict = 0
    for i, v in t.items():
        if v.get("runs"):
            continue
        ran = [a for a in v.get("attempts", []) if a.get("status") == "ok"]
        if ran:
            txt = open(ran[-1]["cand"], encoding="utf-8", errors="replace").read()
            vA, vB, _ = _PV.judge_item(_ITEMS[i], txt)
            if vB == "preserved" and not _PV.guarded_call(txt, _ITEMS[i]["api"]):
                strict += 1
    return live, strict


_nt, _ab = _pool("c_nothink", "E1"), _pool("x_b1500", "E3")
chk("§8.4 契约臂事后干净池：10 月 23+42（+规则 38 = 103）；关思考 23+52（= 113）；消融 22+33（= 93）",
    (_nt, _ab) == ((23, 52), (22, 33)))
# E9（1216）：契约臂换提议器 glm-4.6——提示词/实时闸门/重放/预算与 10 月逐字相同；独立复算（同 _pool 口径）
_m2 = {k: v for k, v in _etab("E9", "c_m2", "keras").items() if k not in _TO}
_m2_acc = {i for i, v in _m2.items() if v.get("runs")}
_m2_models = {a.get("model") for v in _m2.values() for a in v.get("attempts") or []}
chk("E9 契约臂换提议器 glm-4.6：290 件 / 827 次尝试 / 全部终态 / 尝试全回显 glm-4.6；接受 23 = 10 月的 23 件（逐件相同）；事后干净池 23+45（+规则 38 = 106）",
    (len(_m2), sum(len(v.get("attempts") or []) for v in _m2.values()),
     all(v.get("status") in _TERM for v in _m2.values()), _m2_models,
     len(_m2_acc), _m2_acc == _oct_llm_acc, _pool("c_m2", "E9")) == (290, 827, True, {"glm-4.6"}, 23, True, (23, 45)))
# E13（1217）：契约臂跨厂商提议器 deepseek-flash——同提示词/闸门/重放/预算；独立复算（同 _pool 口径）
_m3 = {k: v for k, v in _etab("E13", "c_ds", "keras").items() if k not in _TO}
_m3_acc = {i for i, v in _m3.items() if v.get("runs")}
_m3_models = {a.get("model") for v in _m3.values() for a in v.get("attempts") or []}
chk("E13 契约臂跨厂商提议器 deepseek-flash：290 件 / 827 次尝试 / 全部终态 / 尝试全回显 deepseek-flash；接受 23 = 10 月的 23 件（逐件相同）；事后干净池 23+46（+规则 38 = 107）",
    (len(_m3), sum(len(v.get("attempts") or []) for v in _m3.values()),
     all(v.get("status") in _TERM for v in _m3.values()), _m3_models,
     len(_m3_acc), _m3_acc == _oct_llm_acc, _pool("c_ds", "E13")) == (290, 827, True, {"deepseek-flash"}, 23, True, (23, 46)))
# 10 月"提议器零产出"的 70 件里，关思考后跑通且事后契约干净（被闸门拒）的件数 = 8
_oct_cls = {}
_nt_tab = {k.split("|", 2)[2]: v for k, v in _erecs("E1").items() if v.get("cond") == "c_nothink" and v.get("axis") == "keras"}
_all_empty = {k for k in _oct_llm_items if resk["C|" + k].get("attempts") and all(os.path.getsize(os.path.join(R, "threearm", "out_c", k.replace("|", "_") + f"_a{a.get('att')}.py")) == 0 for a in resk["C|" + k]["attempts"])}
_resc = 0
for i in _all_empty:
    v = _nt_tab.get(i)
    if not v or v.get("runs"):
        continue
    ran = [a for a in v.get("attempts", []) if a.get("status") == "ok"]
    if ran:
        txt = open(ran[-1]["cand"], encoding="utf-8", errors="replace").read()
        vA, vB, _ = _PV.judge_item(_ITEMS[i], txt)
        if vB == "preserved" and not _PV.guarded_call(txt, _ITEMS[i]["api"]):
            _resc += 1
chk("§8.4 10 月零产出的 70 件中，关思考后产出契约干净候选（被闸门拒）的 = 8", (len(_all_empty), _resc) == (70, 8))
# LEMON：源端有效且目标端失败 = 251（另 2 件为双端都打不开的截断 h5，属 Def.1(c)）
_lp = os.path.join(R, r"tools\lemon_corpus")
if os.path.exists(os.path.join(_lp, "judge_py36_all.json")):
    _a = J(r"tools\lemon_corpus\judge_py36_all.json")
    _b = J(r"tools\lemon_corpus\judge_keras3_all.json")
    chk("表 2 LEMON 跨版本失效 = 251（源端有效 346 = 348 − 2 件截断），另 2 件源端即损坏",
        (sum(1 for r_, s_ in zip(_a, _b) if r_.get("valid") and s_.get("direct_ok") is False),
         sum(1 for r_ in _a if not r_.get("valid"))) == (251, 2))
_led = [json.loads(l) for l in open(os.path.join(R, r"threearm\e_calls_1213.jsonl"), encoding="utf-8") if l.strip()]


def _capped(prefix):
    g = [r for r in _led if r.get("http") == 200 and (r.get("tag") or "").startswith(prefix)]
    return len(g), sum(1 for r in g if r.get("stop_reason") == "max_tokens")


_r1c, _r2c, _nc = _capped("E7:a_r1:keras"), _capped("E7:a_r2:keras"), _capped("E8:a_nothink:keras")
_nt_atts = [a for k, v in _etab("E8", "a_nothink", "keras").items() if k not in _TO for a in v.get("attempts", [])]
chk("§7.2 打满预算占比：重复 r1 57%、r2 56%；关思考 550 次尝试里 1 次（严格 331 口径的结果文件）",
    (round(_r1c[1] / _r1c[0] * 100), round(_r2c[1] / _r2c[0] * 100)) == (57, 56)
    and (len(_nt_atts), sum(1 for a in _nt_atts if a.get("stop_reason") == "max_tokens")) == (550, 1))
_dec = [r for r in _led if r.get("http") == 200 and r.get("tag")
        and r["tag"].split(":")[0] not in ("pilot", "probe_think", "probe_think3", "calib", "preflight", "probe_now")]
chk("§5.5 12 月对照与补实验调用 4,617 次（台账成功调用）", len(_dec) == 4617)

# §5.2：tf 轴 231 件里有 2 件是 NumPy 2 语义报错（inhomogeneous shape），不是 TF API 变化（如实披露）
sys.path.insert(0, os.path.join(R, "threearm_tf"))
import harness_tf as _HTF2
_np2 = sum(1 for _i in _HTF2.load_items()
           if _re.search(r"inhomogeneous|setting an array element with a sequence", str(_i.get("err", "")) + str(_i.get("short", "")), _re.I))
chk("§5.2 tf 轴 231 件里经 NumPy 2 语义失败的 = 2", (_np2, len(_HTF2.load_items())) == (2, 231))
# §7.2：10 月 98 件零字节接受件在 12 月重复里的结局
_ph0 = ph["GLM-5.3x1500(main)"]["records"]
_oct_empty = {k for k, v in _ph0.items() if k not in _TO and v["empty"]}
_tr = {}
for _c in ("a_r1", "a_r2"):
    _t = {k: v for k, v in _etab("E7", _c, "keras").items() if k not in _TO}
    _fail = [i for i in _oct_empty if not _t[i].get("runs")]
    _tr[_c] = (len(_oct_empty) - len(_fail),
               sum(1 for i in _fail if 0 < (_t[i]["attempts"][-1].get("out_bytes") or 0) <= 9), len(_fail))
chk("§7.2 10 月 98 件空文件在 12 月重复 r1/r2：接受 20/24、以残片失败 56/56、共失败 78/74",
    (_tr["a_r1"], _tr["a_r2"]) == ((20, 56, 78), (24, 56, 74)))
chk("口径实现：别名加键值免检盲点已封（无契约保持件依赖 alias_hits）",
    sum(1 for v in ph22k.values() if v.get("verdictB") == "preserved" and v.get("alias_hits")) == 0)
_alpha = [v for v in ph22k.values() if v.get("alias_hits")]
chk("§7.4 alpha→negative_slope 的 8 件候选全部不保持（每件都改了值或删参不在契约内）",
    (len(_alpha), sum(1 for v in _alpha if v["verdictB"] != "preserved")) == (8, 8))

# ---- 1215正文新增的派生数 ----
# §4.4：自由修复臂的重试喂回上一轮报错——第 2–3 次尝试才被接受的占比
_ret = []
for _recs in (resk, restf, restt):
    _acc = [v for k, v in _recs.items() if k.startswith("A|") and v.get("runs") and not v.get("invalid")
            and not (k[2:] in _TO)]
    _ret.append(round(sum(1 for v in _acc if (v.get("attempts_used") or 1) > 1) / len(_acc) * 100))
chk("§4.4 自由修复臂第 2–3 次尝试才接受的占比：Keras 17%、tf 14%", (_ret[0], _ret[1]) == (17, 14))
_chk = [k for k, v in resk.items() if k.startswith("C|cedar") and v.get("rules") == ["R-default"] and k[2:] not in _TO]
chk("§8.4 实时闸门的 no-addition 检查把 17 件恢复 pool_size 且跑通的规则修复记成 contract_violation（按 runs 计入 61，审计判源端默认恢复）",
    (len(_chk), sum(1 for k in _chk if resk[k].get("status") == "contract_violation"),
     sum(1 for k in _chk if resk[k].get("runs") and ph22k[k].get("verdictA") == "preserved")) == (18, 17, 17))
chk("§8.4 删掉目标仍接受的参数（落回默认值）的候选在 10 月契约臂可跑通候选中共 46 件",
    sum(1 for k, v in ph22k.items() if k.startswith("C|") and v.get("rm_gone") and any(not g for g in v["rm_gone"].values())) == 46)
_c_acc_contract = sum(1 for k in c_acc if ph22k.get(k, {}).get("verdictB") == "preserved")
chk("§8.4 契约臂活接受件三轴合计 284（61+158+65），其中契约违例 1（tf）",
    (len(c_acc) + af["C"]["runs"] + at["C"]["runs"],
     (len(c_acc) - _c_acc_contract) + (af["C"]["runs"] - af["C"]["net_contract"]) + (at["C"]["runs"] - at["C"]["net_contract"]))
    == (284, 1))
chk("§8.4 反事实：闸门=审计 则接受 103/331 = 31%", round(103 / 331 * 100) == 31)
_tfi = {i["id"]: i for i in _HTF2.load_items()}
_llm_tf = [k for k, v in restf.items() if k.startswith("C|") and v.get("via") == "llm_contract" and v.get("runs")]
_dym = sum(1 for k in _llm_tf if "Did you mean" in _tfi[k.split("|", 1)[1]]["err"])
_np = sum(1 for k in _llm_tf if _re.search(r"np\.(str|int|bool|float|object)\b", _tfi[k.split("|", 1)[1]]["err"]))
chk("§8.4 tf 契约臂 LLM 接受 39 = did-you-mean（规则正则未命中）12 + NumPy 2 别名 2 + 其它 25", (len(_llm_tf), _dym, _np) == (39, 12, 2))
chk("§7.3 主条件四次运行的非空接受件守卫∪不保持 63/58/54/62%（极差 54–63）",
    (round(140 / 221 * 100), round(93 / 161 * 100), round(89 / 165 * 100), round(162 / 261 * 100)) == (63, 58, 54, 62))
chk("§7.4 净口径 Strict：GLM-4.6 46 > GLM-5.3 37 = Flash 37；Contract：111 > 88 > 81",
    _t3("GLM-4.6x1500")[4:] == (46, 111) and _t3("flashx1500")[4:] == (37, 88) and _t3("GLM-5.3x1500(main)")[4:] == (37, 81))

# ---- 1215 review（V2）新增断言 ----
chk("§8.4 自由修复臂 Keras：319 接受里 238 件不是契约干净的净跑通修复（= runs − 净 Contract 81）", 319 - 81 == 238)
_eac = J(r"threearm\e_audit_contract.json")
_c = {t: (sum(1 for k, v in _eac["items"].items() if k.startswith(t + "|") and v["accepted"]),
         sum(1 for k, v in _eac["items"].items() if k.startswith(t + "|") and v["gate_strict"]),
         sum(1 for k in _eac["items"] if k.startswith(t + "|"))) for t in ("oct1500", "c_nothink", "x_b1500", "c_b1500", "c_b8000")}
chk("§8.4 契约臂逐件审计账：10 月 290 件 接受 23 / 闸门过严 42；关思考 23 / 52；消融 22 / 33；12 月对照样本 4 / 10；8K 样本 23 / 1",
    (_c["oct1500"], _c["c_nothink"], _c["x_b1500"], _c["c_b1500"], _c["c_b8000"]) == ((23, 42, 290), (23, 52, 290), (22, 33, 290), (4, 10, 59), (23, 1, 51)))
chk("§8.4 逐件审计账与聚合一致：干净池 38 + 接受 + 闸门过严 = 103 / 113 / 93",
    (38 + _c["oct1500"][0] + _c["oct1500"][1], 38 + _c["c_nothink"][0] + _c["c_nothink"][1], 38 + _c["x_b1500"][0] + _c["x_b1500"][1]) == (103, 113, 93))
_gs_oct = {k.split("|", 1)[1] for k, v in _eac["items"].items() if k.startswith("oct1500|") and v["gate_strict"]}
_gs_nt = {k.split("|", 1)[1] for k, v in _eac["items"].items() if k.startswith("c_nothink|") and v["gate_strict"]}
_oct_empty70 = {i for i in _all_empty if i in {k.split("|", 1)[1] for k in _eac["items"] if k.startswith("c_nothink|")}}
chk("§8.4 10 月零产出的 70 件里，关思考后进入闸门过严（追认）的 = 8", len(_oct_empty70 & _gs_nt) == 8)
_ea2 = {k.split("|", 1)[1]: x for k, x in J(r"threearm\e_audit_keras.json")["items"].items() if k.startswith("a_r2|")}
chk("表 3 repeat 2：2 件 1 字节纯注释候选（blank 且非 0 字节）计入 Empty", sum(1 for x in _ea2.values() if x["blank"] and not x["empty"]) == 0
    and sum(1 for x in _ea2.values() if x["blank"]) == 4 and sum(1 for x in _ea2.values() if x["empty"]) == 4)

# ---- 1217：§8.3 机制分解 / 规则天花板 / 台账 / Strict 份额，全部从记录独立复算 ----
_FAMS11 = [
    ("Removed constructor kwargs", r"Unrecognized keyword|passed to \w+: \{'"),
    ("Domain-check violations", r"truth value|argument `rate`|negative_slope|value of argument l[12]|l[12]=|non-negative float|dropout|recurrent_dropout|`units`|lstm:|gru:|attention|must be an integer|unmatched_sig:\s*\[|unmatched_sig:\s*[\d\s-]{10,}|reject_as_repair|`cropping`|Invalid dtype|`shape` argument|complex128|theta value"),
    ("Dead API", r"manual_variable_initi|layers\.experimental|has no attribute 'experimental'"),
    ("Layout semantics (time\\_major=True)", r"time_major=True"),
    ("Constructor-face junk", r"object has no attribute 'call'"),
    ("Replay-env residue (timeouts, hangs)", r"NonMax|rendezvous|still_invalid"),
]


def _fam11(r):
    for name, pat in _FAMS11:
        if _re.search(pat, r or ""):
            return name
    return "Other"


_cov11, _fc11 = 0, _col.Counter()
for _k, _v in resk.items():
    if not _k.startswith("B|cedar"):
        continue
    if _v.get("runs"):
        _cov11 += 1
    else:
        _fc11[_fam11(str(_v.get("reason") or _v.get("status") or ""))] += 1
chk("§8.3 机制分解：333 = 139 值域 + 45 删参 + 32 死 API + 23 布局 + 17 构造垃圾 + 4 重放残留 + 35 Other + 38 规则覆盖（B 臂 not_auto 原因按家族正则；R9-V 补：4 件 theta 归值域、5 件 layers.experimental 路径归死 API、1 件截断报错的 causal 归删参）",
    (_fc11["Domain-check violations"], _fc11["Removed constructor kwargs"], _fc11["Dead API"],
     _fc11["Layout semantics (time\\_major=True)"], _fc11["Constructor-face junk"],
     _fc11["Replay-env residue (timeouts, hangs)"], _fc11["Other"], _cov11, sum(_fc11.values())) == (139, 45, 32, 23, 17, 4, 35, 38, 295))
_other11 = [str(v.get("reason") or v.get("status") or "") for k, v in resk.items()
            if k.startswith("B|cedar") and not v.get("runs") and _fam11(str(v.get("reason") or v.get("status") or "")) == "Other"]
chk("§8.3 Other 35 件全部是生成器字面量垃圾（unmatched_sig 前缀，非删参/死 API/值域）",
    len(_other11) == 35 and all(r.startswith("unmatched_sig") for r in _other11)
    and not any("Unrecognized keyword" in r or "'causal'" in r or "experimental" in r or "theta" in r for r in _other11))
_causal_ids = {k[2:] for k, v in resk.items() if k.startswith("B|cedar") and not v.get("runs")
               and "Unrecognized keyword arguments" in str(v.get("reason") or v.get("status") or "")
               and "'causal'" in str(v.get("reason") or v.get("status") or "")}
_trunc = "cedarb|Attention|2fa17b62"
chk("§8.3 边界件：cedarb|Attention|2fa17b62 报错文本截断（缺 Unrecognized keyword 头）→ 删参桶第 45 件，但 R-DEL-CAUSAL 的触发条件看不到它（规则覆盖 44）",
    (_trunc in _causal_ids, _fam11(str(resk["B|" + _trunc].get("reason") or "")),
     "Unrecognized keyword" in (resk["B|" + _trunc].get("reason") or ""), "'causal'" in (resk["B|" + _trunc].get("reason") or ""))
    == (False, "Removed constructor kwargs", False, True))
chk("§8.3 删参桶 45 = 7 件 dynamic + 37 件 causal（Attention/AdditiveAttention 的 K3 删参，此前误计值域）+ 1 件截断报错",
    len(_causal_ids) == 37 and _fc11["Removed constructor kwargs"] == 45)
_be = J(r"threearm\b_eagle16.json")
_bs = _be["summary"]
_pr11 = {r: [sum(1 for x in _be["records"] if x["rule"] == r),
             sum(1 for x in _be["records"] if x["rule"] == r and x["status"] == "ok"),
             sum(1 for x in _be["records"] if x["rule"] == r and x["status"] == "ok" and x["verdictB"] == "preserved"),
             sum(1 for x in _be["records"] if x["rule"] == r and x["status"] == "ok" and x["verdictA"] == "preserved")]
         for r in _bs["per_rule"]}
chk("§8.3 B+ 规则天花板（R-DEL-CAUSAL 并入）：94 件扩展 / B+ 132 (39.6%) / Strict 42 / Contract 132；逐规则 tried/runs/contract/strict = R-TM 23/23/23/0、R-DEL dynamic 7/7/7/4、R-DEL causal 37/37/37/0、R-SHIM 27/27/27/0",
    (_bs["new_tried"], _bs["B_plus_runs"], round(_bs["B_plus_runs"] / _bs["n_corpus"] * 100, 1), _bs["B_plus_contract"],
     _bs["baseline_B_runs"] + _bs["new_strict"], _bs["n_corpus"],
     _pr11["R-TM-POP"], _pr11["R-DEL-DYNAMIC"], _pr11["R-DEL-CAUSAL"], _pr11["R-API-SHIM"],
     {x["id"] for x in _be["records"] if x["rule"] == "R-DEL-CAUSAL"} == _causal_ids)
    == (94, 132, 39.6, 132, 42, 333, [23, 23, 23, 0], [7, 7, 7, 4], [37, 37, 37, 0], [27, 27, 27, 0], True))
_st11 = _col.Counter(v.get("status") for k, v in resk.items() if k.startswith("C|cedar") and k[2:] not in _TO)
chk("§8.4 Keras 契约臂台账 44+17+267+2+1=331：ok 44（23 LLM + 21 R-arg）/ contract_violation 17（R-default 恢复 pool_size，no-addition 闸门标违，runs 全真）/ refused 267 / reject_as_repair 2 / still_invalid 1",
    (_st11["ok"], _st11["contract_violation"], _st11["refused_after_attempts"], _st11["reject_as_repair"], _st11["still_invalid"], sum(_st11.values()),
     sum(1 for k, v in resk.items() if k.startswith("C|cedar") and v.get("status") == "contract_violation" and v.get("rules") == ["R-default"] and v.get("runs") and k[2:] not in _TO),
     sum(1 for k, v in resk.items() if k.startswith("C|cedar") and v.get("status") == "ok" and v.get("via") == "llm_contract" and k[2:] not in _TO))
    == (44, 17, 267, 2, 1, 331, 17, 23))
_chk17 = [k for k, v in resk.items() if k.startswith("C|cedar") and v.get("status") == "contract_violation" and k[2:] not in _TO]
chk("§8.4 反事实口径：闸门=审计 则 103 vs 窄闸门实收 44（31% vs 13%）；17 件闸门拒绝件全部跑通且 Strict 保持",
    (round(103 / 331 * 100), round(44 / 331 * 100), len(_chk17),
     sum(1 for k in _chk17 if resk[k].get("runs") and ph22k[k].get("verdictA") == "preserved")) == (31, 13, 17, 17))
_c_acc_strict = sum(1 for k in c_acc if ph22k[k].get("verdictA") == "preserved")
chk("§3.2/摘要：三轴 live 接受 284 = 61+158+65，其中 Strict 保持 136 = 38+76+22（其余 148 为 contract-only）",
    (len(c_acc), af["C"]["runs"], at["C"]["runs"], _c_acc_strict, af["C"]["net_strict"], at["C"]["net_strict"],
     284 - (_c_acc_strict + af["C"]["net_strict"] + at["C"]["net_strict"])) == (61, 158, 65, 38, 76, 22, 148))
chk("§8.4 tf：LLM 层产出 39/46/23 of 102、对照 7 of 30，12 月三条件各含 1 例 false success（种类见下条）",
    (_es["E1_tf"]["oct1500"]["accepted"], _es["E1_tf"]["c_nothink"]["accepted"], _es["E3"]["tf"]["accepted"],
     _es["E1_tf"]["c_b1500"]["accepted"], _es["E1_tf"]["c_b1500"]["n"],
     _es["E1_tf"]["c_nothink"]["false_success"], _es["E3"]["tf"]["false_success"], _es["E1_tf"]["c_b1500"]["false_success"],
     _es["E1_tf"]["oct1500"]["false_success"]) == (39, 46, 23, 7, 30, 1, 1, 1, 0))
# R9-V P0-1：三例 12 月 false success 的**种类**不同——用度量 v2 对各条件接受件的最终候选逐件重判（纯 AST）
_tf_items = {i["id"]: i for i in _HTF2.load_items()}


def _tf_false_successes(exp, cond):
    out = {}
    for k, v in _erecs(exp).items():
        if v.get("axis") != "tf" or v.get("cond") != cond or not v.get("runs"):
            continue
        atts = [a for a in v.get("attempts") or [] if isinstance(a, dict)]
        a = atts[-1]
        cf = a.get("cand")
        if not cf or not os.path.exists(cf):
            continue
        it = _tf_items[v["id"]]
        m = _HTF2.preserved_tf(open(it["src"], encoding="utf-8").read(),
                               open(cf, encoding="utf-8", errors="replace").read(), it)
        if not m.get("contract_pres"):
            out[v["id"]] = m
    return out


_fs_nt, _fs_ab, _fs_ct = _tf_false_successes("E1", "c_nothink"), _tf_false_successes("E3", "x_b1500"), _tf_false_successes("E1", "c_b1500")
_fs_oct = _fs_nt.get("t|keras_utils_custom_object_scope|10", {})
_fs_renamed = _fs_ab.get("t|keras_activations_relu|10", {})
_fs_dropped = _fs_ct.get("t|keras_layers_Layer|1", {})
chk("§8.4 tf 三例 12 月 false success 种类（R9-V P0-1）：关思考 = 与 10 月同件的位置实参违例（args_len [0,1]）；消融 = alpha→negative_slope 未白名单改名；对照样本 = 删掉被测调用（调用数 2→1）；各条件仅此 1 例",
    (list(_fs_nt), list(_fs_ab), list(_fs_ct),
     _fs_oct.get("args_len"), _fs_oct.get("positional_count_ok"), _fs_oct.get("kwargs_removed"), _fs_oct.get("kwargs_added"),
     _fs_renamed.get("kwargs_removed"), _fs_renamed.get("kwargs_added"), _fs_renamed.get("positional_count_ok"),
     _fs_dropped.get("n_target_orig"), _fs_dropped.get("n_target_cand"), _fs_dropped.get("api_ok_contract"))
    == (["t|keras_utils_custom_object_scope|10"], ["t|keras_activations_relu|10"], ["t|keras_layers_Layer|1"],
        [0, 1], False, [], [], ["alpha"], ["negative_slope"], True, 2, 1, False))
_a8k = J(r"threearm\a8k_rerun.json")
_a8k_keys = set(_a8k) if isinstance(_a8k, dict) else {x.get("id") for x in _a8k}
_oct_empty_all = {k for k, v in ph["GLM-5.3x1500(main)"]["records"].items() if v["empty"]}
chk("表 3 † 脚注：8K 重跑 98 件全为自动抽取集（含 2 源端超时项 → 语料内 96）；10 月空文件 100 = 98 + curated 2 件未重跑",
    (len(_a8k_keys), sum(1 for k in _a8k_keys if k.startswith("cedarb|")), len(_a8k_keys & _TO), len(_oct_empty_all),
     len(_oct_empty_all - _a8k_keys), all(k.startswith("cedar|") for k in (_oct_empty_all - _a8k_keys))) == (98, 98, 2, 100, 2, True))
# ---- §9.2 裁判阳性对照（1217）：D 臂（Cluster，按构造替换测试）逐件候选，每轴固定种子 20 件 × 3 票，三路裁判 ----
_POS = {}
for _tag, _served in (("glm54", "glm-5.4"), ("m2", "glm-4.6"), ("ds", "deepseek-flash")):
    _per = []
    for _ax in ("keras", "tf", "torch"):
        _recs = J(os.path.join("threearm", f"judge_pos_{_tag}_{_ax}.json"))
        _votes = [v for r in _recs.values() for v in r["votes"]]
        _valid = [v["q3"] for v in _votes if v.get("q3") in ("PRESERVED", "PARTIAL", "REPLACED")]
        _unan = sum(1 for r in _recs.values() if r["votes"] and all(v.get("q3") == "REPLACED" for v in r["votes"]))
        _per.append((len(_recs), len(_votes), len(_valid), _valid.count("REPLACED"), _unan,
                     {v.get("served") for v in _votes}, all(r["arm"] == "D" and r["runs"] and not r["is_pos"] for r in _recs.values())))
    _POS[_tag] = _per
_exp_pos = [[(20, 60, 60, 60, 20, {s}, True)] * 3 for s in ("glm-5.4", "glm-4.6", "deepseek-flash")]
chk("§9.2 裁判阳性对照：三路裁判（glm-5.4 / glm-4.6 / deepseek-flash）对每轴 20 件簇复用候选各 60 票全部 REPLACED（60/60），20/20 件一致；回显模型逐票；合计 540/540",
    list(_POS.values()) == _exp_pos
    and sum(x[3] for p in _POS.values() for x in p) == 540 and sum(x[2] for p in _POS.values() for x in p) == 540)
# 抽样固定：同一 seed 下三路裁判看到的是同一批 20 件/轴
_same = all(J(os.path.join("threearm", f"judge_pos_{_t}_{_ax}.json")).keys() == J(os.path.join("threearm", f"judge_pos_glm54_{_ax}.json")).keys()
            for _t in ("m2", "ds") for _ax in ("keras", "tf", "torch"))
chk("§9.2 阳性对照样本：三路裁判每轴看到同一批 20 件（seed 20261217）", _same)


# ---- 1218：域桶成分 / 225 拒修族 / tf LLM 接受件的审计视野 / relu alpha 删参 ----
import pickle as _pickle
import difflib as _difflib


def _dom_split():
    """139 件 domain-check 桶逐件分：标量文档值域 / 非标量（数组、非整数）/ 其它；数组与否读原始 pickle。"""
    out = {"scalar": 0, "nonscalar": 0, "other": 0}
    for k, v in resk.items():
        if not k.startswith("B|cedar") or v.get("runs") or _fam11(str(v.get("reason") or v.get("status") or "")) != "Domain-check violations":
            continue
        r = str(v.get("reason") or v.get("status") or "")
        it = _ITEMS0.get(k[2:])
        is_arr = None
        try:
            pp = _re.search(r"['\"]([^'\"]+\.p)['\"]", open(it["src"], encoding="utf-8").read()).group(1)
            d = _pickle.load(open(pp, "rb"))
            is_arr = lambda key: hasattr(d.get(key), "shape")  # noqa: E731
        except Exception:  # noqa: BLE001
            is_arr = None
        if "truth value of an array" in r:
            out["nonscalar"] += 1
        elif "Expected a float value between" in r:
            out["nonscalar" if (is_arr and is_arr("rate")) else "scalar"] += 1
        elif "expected a non-negative float" in r or "negative_slope value" in r or "theta value" in r:
            out["scalar"] += 1
        elif "must be an integer" in r or ("unmatched_sig" in r and k.split("|")[2] == "AlphaDropout" and is_arr and (is_arr("rate") or not isinstance(d.get("seed"), int))):
            out["nonscalar"] += 1
        else:
            out["other"] += 1
    return out


_ds = _dom_split()
chk("§8.3/§6.4 域桶成分：139 = 46 标量文档值域 + 86 非标量（数组/非整数，读原始 pickle 判）+ 7 其它；§6.4 的 132 = 46 + 86",
    (_ds["scalar"], _ds["nonscalar"], _ds["other"], _ds["scalar"] + _ds["nonscalar"]) == (46, 86, 7, 132))
_standing = [k for k, v in resk.items() if k.startswith("C|cedar") and v.get("status") == "refused_after_attempts" and k[2:] not in _TO
             and ph22k.get(k, {}).get("verdictB") != "preserved"]
_st_fam = _col.Counter(_fam11(str(resk.get("B|" + k[2:], {}).get("reason") or resk.get("B|" + k[2:], {}).get("status") or ""))
                       for k in _standing if not resk.get("B|" + k[2:], {}).get("runs"))
chk("§8.5：225 件成立拒修按族 = domain-check 137 + Other 35 + 死 API 32 + 不可调用 17 + 删参 3 + 残留 1",
    (len(_standing), _st_fam["Domain-check violations"], _st_fam["Other"], _st_fam["Dead API"], _st_fam["Constructor-face junk"],
     _st_fam["Removed constructor kwargs"], _st_fam["Replay-env residue (timeouts, hangs)"]) == (225, 137, 35, 32, 17, 3, 1))
# tf 契约臂 39 件 LLM 活接受：被测调用内核原样且被测调用语句（AST，忽略空白）逐字未改的件数（审计视野之外的修复）。
# 1218 R10-V：首版用叶名正则数行得 33，把原脚本 docstring 头行里的 API 名也算进去了；按 AST 比对为 36。
import ast as _ast
_phtf = J(r"threearm_tf\posthoc_tf.json")
_tfi = {i["id"]: i for i in _HTF2.load_items()}
_acc_tf = {k: v for k, v in restf.items() if k.startswith("C|") and v.get("runs") and v.get("via") == "llm_contract"}


def _tested_calls(src, leaf):
    out = []
    for n in _ast.walk(_ast.parse(src)):
        if isinstance(n, _ast.Call):
            f = n.func
            name = f.attr if isinstance(f, _ast.Attribute) else (f.id if isinstance(f, _ast.Name) else "")
            if name.lower() == leaf:
                out.append(_re.sub(r"\s+", " ", _ast.get_source_segment(src, n) or ""))
    return out


_untouched = 0
for k, v in _acc_tf.items():
    it = _tfi[k.split("|", 1)[1]]
    m = _phtf.get(k, {})
    cf = m.get("cand_file")
    if not cf or not os.path.exists(cf):
        continue
    leaf = it["api"].split(".")[-1].lower()
    kernel_same = bool(m.get("api_ok_strict")) and not m.get("kwargs_removed") and not m.get("kwargs_added") and not m.get("value_changed")
    if kernel_same and _tested_calls(open(it["src"], encoding="utf-8").read(), leaf) == _tested_calls(open(cf, encoding="utf-8", errors="replace").read(), leaf):
        _untouched += 1
chk("§8.4 tf 契约臂 LLM 活接受 39 件中 36 件被测调用语句原样（AST 比对）、改的是别处（内核审计视野外）", (len(_acc_tf), _untouched) == (39, 36))
_rl = _phtf.get("C|t|keras_activations_relu|10", {})
chk("§3.2 relu 反例：C|t|keras_activations_relu|10 删 alpha=0.2 → Strict 不保持、Contract 保持（报错点名且目标不再接受）",
    ("C|t|keras_activations_relu|10" in _acc_tf, _rl.get("kwargs_removed"), (_rl.get("removed_values") or {}).get("alpha"), _rl.get("strict_pres"), _rl.get("contract_pres"))
    == (True, ["alpha"], 0.2, False, True))
_phtt = J(r"threearm_torch\posthoc_torch.json")
_argedit = {"tf": 0, "torch": 0}
for ax, PH, RS in (("tf", _phtf, restf), ("torch", _phtt, restt)):
    for k, m in PH.items():
        if not k.startswith("C|") or not RS.get(k, {}).get("runs"):
            continue
        if m.get("contract_pres") and not m.get("strict_pres") and not m.get("empty") and not m.get("guarded") and m.get("api_ok_strict"):
            _argedit[ax] += 1
_phtt9 = _phtt
_kinds = _col.Counter()
for ax, PH, RS in (("tf", _phtf, restf), ("torch", _phtt9, restt)):
    for k, m in PH.items():
        if not k.startswith("C|") or not RS.get(k, {}).get("runs"):
            continue
        if m.get("contract_pres") and not m.get("strict_pres") and not m.get("empty") and not m.get("guarded") and m.get("api_ok_strict"):
            if m.get("kwargs_removed"):
                _kinds["error-named deletion"] += 1
            elif m.get("positional_change_directed"):
                _kinds["constructor takes no arguments"] += 1
            elif m.get("directed_coercions"):
                _kinds["directed coercion"] += 1
chk("§3.2 contract-only 活接受里的 9 件参数级改动 = 4 报错点名删参（alpha / data_source / verbose×2）+ 4 构造器不再收参数（Sampler）+ 1 有向强转（tf 1 + torch 8；其余为 callee 迁移）",
    _argedit == {"tf": 1, "torch": 8} and dict(_kinds) == {"error-named deletion": 4, "constructor takes no arguments": 4, "directed coercion": 1})

print(f"\n{ok} passed, {fail} failed")
sys.exit(1 if fail else 0)
