# -*- coding: utf-8 -*-
"""RQ4 双轴补强：keras 轴独立 LLM 裁判盲判。
与 torch 轴 judge_preserved_t.py 同协议：GLM-4.6 盲判（keras 主条件候选全部由 GLM-5.3/
规则产生——裁判与被审候选的生产者不同模型），每件 3 次独立判定，自一致性+混淆矩阵。
差异：posthoc 字段名（verdictA/verdictB vs strict_pres/contract_pres）；空候选用文件大小判。
产物 judge_keras.json。"""
import os, sys, json, time, re, random, collections

TA = r"threearm"
sys.path.insert(0, TA)
import harness as H
from arm_a_m2 import call_m2   # GLM-4.6 直连（key 留在原脚本，勿复制）

JUDGE_SYS = ("You are an independent judge evaluating a test-repair pair. You judge only "
             "from the code shown, strictly and conservatively.")

def judge_prompt(orig, cand):
    return f"""Script P (written for TensorFlow 2.1 / Keras 2) ran successfully; after upgrading to Keras 3.9 / TensorFlow 2.19 it fails. Script F is a proposed fix that runs on Keras 3.9. Both scripts obtain their test arguments by unpickling a data dictionary.

Judge ONLY from the code:
Q1 same_api: Does F still call the same tested API as P? Answer: IDENTICAL / MIGRATED (official documented replacement) / DIFFERENT.
Q2 same_inputs: Are the test inputs and arguments preserved (values, dtypes, shapes)? Answer: PRESERVED / CHANGED / UNCLEAR.
Q3 same_purpose: Overall, does F still test the same thing as P? Answer exactly one: PRESERVED / PARTIAL / REPLACED, then one short reason.

--- ORIGINAL SCRIPT P ---
{orig}
--- FIXED SCRIPT F ---
{cand}"""


def parse_verdict(txt):
    q1 = "MIGRATED" if re.search(r"Q1[^\n]*MIGRATED", txt) else \
         ("DIFFERENT" if re.search(r"Q1[^\n]*DIFFERENT", txt) else
          ("IDENTICAL" if re.search(r"Q1[^\n]*IDENTICAL", txt) else "?"))
    q3m = re.search(r"Q3[^\n]*(PRESERVED|PARTIAL|REPLACED)", txt)
    return q1, (q3m.group(1) if q3m else "?")


def stratified_sample(ph, res, k=32):
    rnd = random.Random(42)
    buckets = {}
    for key, m in ph.items():
        if "|cedar" not in key and "|cedarb" not in key:
            continue
        arm = key.split("|")[0]
        cand = m.get("cand") or ""
        if cand and os.path.exists(cand) and os.path.getsize(cand) == 0:
            cat = "empty"
        elif m.get("verdictA") == "preserved":
            cat = "strict"
        elif m.get("verdictB") == "preserved":
            cat = "contract_only"
        else:
            cat = "violation"
        buckets.setdefault((arm, cat), []).append(key)
    quota = {("A", "strict"): 5, ("A", "contract_only"): 5, ("A", "violation"): 7,
             ("A", "empty"): 2, ("B", "strict"): 3,
             ("C", "strict"): 3, ("C", "contract_only"): 3, ("C", "violation"): 2}
    sample = []
    for cat, n in quota.items():
        pool = buckets.get(cat, [])
        sample += rnd.sample(pool, min(n, len(pool)))
    refused = [kk for kk, r in res.items()
               if kk.startswith("C|") and r.get("kind") == "cedar"
               and "refus" in str(r.get("status", ""))]
    rnd.shuffle(refused)
    sample += refused[:2]
    return sample, {f"{a}|{c}": len(v) for (a, c), v in buckets.items()}


def main(limit=None):
    ph = json.load(open(os.path.join(TA, "threearm_posthoc_v22.json"), encoding="utf-8"))
    res = json.load(open(os.path.join(TA, "threearm_results.json"), encoding="utf-8"))["records"]
    items = {i["id"]: i for i in H.load_items()}
    sample, bucket_info = stratified_sample(ph, res)
    if limit:
        sample = sample[:limit]
    print(f"sample={len(sample)} buckets={bucket_info}", flush=True)

    out_path = os.path.join(TA, "judge_keras.json")
    out = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else {}
    for key in sample:
        if key in out:
            continue
        arm, iid = key.split("|", 1)
        m = ph.get(key, {})
        item = items[iid]
        orig = open(item["src"], encoding="utf-8").read()
        cand_path = m.get("cand")
        cand = open(cand_path, encoding="utf-8").read() if cand_path and os.path.exists(cand_path) \
            else "(no candidate produced — the arm refused to repair)"
        votes = []
        for t in range(3):
            try:
                txt, usage, model = call_m2(JUDGE_SYS, judge_prompt(orig, cand),
                                            max_tokens=2000, timeout=300)
            except Exception as e:
                votes.append({"error": str(e)[:150]})
                time.sleep(3)
                continue
            q1, q3 = parse_verdict(txt)
            votes.append({"q1": q1, "q3": q3, "raw_head": txt[:150]})
        out[key] = {"arm": arm,
                    "our_strict": m.get("verdictA") == "preserved",
                    "our_contract": m.get("verdictB") == "preserved",
                    "cand_file": cand_path, "votes": votes}
        H.save_json_atomic(out_path, out)
        qs = [v.get("q3") for v in votes if "q3" in v]
        print(f"[{key}] ours(s={m.get('verdictA')},c={m.get('verdictB')}) judge={qs}", flush=True)

    # ---- 汇总：多数票 + 混淆矩阵 ----
    conf = collections.Counter()
    selfconsistent = 0
    for key, v in out.items():
        qs = [x.get("q3") for x in v["votes"] if "q3" in x]
        if not qs:
            continue
        if len(set(qs)) == 1:
            selfconsistent += 1
        majority = collections.Counter(qs).most_common(1)[0][0]
        ours = "strict" if v.get("our_strict") else \
               ("contract" if v.get("our_contract") else "other")
        conf[(ours, majority)] += 1
    n = sum(conf.values())
    print(f"\njudged={n} self_consistent={selfconsistent}/{n}")
    print(f"{'ours\\judge':12s} {'PRESERVED':>10s} {'PARTIAL':>8s} {'REPLACED':>9s}")
    for ours in ["strict", "contract", "other"]:
        row = [conf.get((ours, x), 0) for x in ("PRESERVED", "PARTIAL", "REPLACED")]
        print(f"{ours:12s} {row[0]:>10d} {row[1]:>8d} {row[2]:>9d}")


if __name__ == "__main__":
    import sys as _s
    main(limit=int(_s.argv[1]) if len(_s.argv) > 1 else None)
