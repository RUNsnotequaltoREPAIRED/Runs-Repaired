# -*- coding: utf-8 -*-
r"""③ 度量交叉验证：独立 LLM 裁判盲判修复候选的保意图性（用户 1014 拍板：模型多次判定
代双盲——用户无人工判资质）。裁判=GLM-4.6 直连（与生成候选的 GLM-5.3 不同模型，无血缘
偏袒；cc-switch 通道留主实验）。盲判=不给臂/不给我们的度量结果，只给 P（原脚本）+F（候选）。
每件 3 次独立判定（temperature=0.2）→ 自一致性 + 与 strict/contract 双口径的混淆矩阵。
产物 judge_torch.json。"""
import os, sys, json, time, re, urllib.request, random

TA = r".\threearm_torch"
TA1 = r".\threearm"
sys.path.insert(0, TA)
sys.path.insert(0, TA1)
import harness_t as H
from arm_a_m2 import call_m2   # GLM-4.6 直连（key 留在原脚本，勿复制）

JUDGE_SYS = ("You are an independent judge evaluating a test-repair pair. You judge only "
             "from the code shown, strictly and conservatively.")

def judge_prompt(orig, cand):
    return f"""Script P (written for PyTorch 1.12) ran successfully; after upgrading to PyTorch 2.14 it fails. Script F is a proposed fix that runs on PyTorch 2.14.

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


def stratified_sample(ph, res, k=45):
    """分层：臂 × 我们口径（strict/contract_only/violation/not_auto/refused/empty）。"""
    rnd = random.Random(42)
    buckets = {}
    for key, m in ph.items():
        arm = key.split("|")[0]
        r = res[key]
        if r.get("status") == "not_auto":
            cat = "not_auto"
        elif m.get("empty"):
            cat = "empty"
        elif m.get("strict_pres"):
            cat = "strict"
        elif m.get("contract_pres"):
            cat = "contract_only"
        else:
            cat = "violation"
        buckets.setdefault((arm, cat), []).append(key)
    quota = {("A", "strict"): 4, ("A", "contract_only"): 4, ("A", "violation"): 4, ("A", "empty"): 1,
             ("B", "strict"): 4, ("B", "contract_only"): 4, ("B", "not_auto"): 2,
             ("C", "strict"): 4, ("C", "contract_only"): 4, ("C", "violation"): 4, ("C", "refused"): 0}
    sample = []
    for cat, n in quota.items():
        pool = buckets.get(cat, [])
        sample += rnd.sample(pool, min(n, len(pool)))
    # C refused 单独加（posthoc 跳过 not_auto/refused——从 res 直取）
    refused = [k for k, r in res.items() if k.startswith("C|") and r.get("status") == "refused_after_attempts"]
    sample += refused[:2]
    return sample, {f"{a}|{c}": len(v) for (a, c), v in buckets.items()}


def main():
    ph = json.load(open(os.path.join(TA, "posthoc_torch.json"), encoding="utf-8"))
    res = json.load(open(os.path.join(TA, "threearm_torch_results.json"),
                         encoding="utf-8"))["records"]
    items = {i["id"]: i for i in H.load_items()}
    sample, bucket_info = stratified_sample(ph, res)
    print(f"sample={len(sample)} buckets={bucket_info}", flush=True)

    out_path = os.path.join(TA, "judge_torch.json")
    out = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else {}
    for key in sample:
        if key in out:
            continue
        arm, iid = key.split("|", 1)
        m = ph.get(key)
        if m is None:  # refused/not_auto 件：无 posthoc 度量，取原脚本即可（violation 预期）
            m = {}
        item = items[iid]
        orig = open(item["src"], encoding="utf-8").read()
        cand_path = m.get("cand_file")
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
        out[key] = {"arm": arm, "our_strict": m.get("strict_pres"),
                    "our_contract": m.get("contract_pres"),
                    "cand_file": cand_path, "votes": votes}
        H.save_json_atomic(out_path, out)
        qs = [v.get("q3") for v in votes if "q3" in v]
        print(f"[{key}] ours(s={m.get('strict_pres')},c={m.get('contract_pres')}) "
              f"judge={qs}", flush=True)

    # ---- 汇总：多数票 + 混淆矩阵 ----
    import collections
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
    main()
