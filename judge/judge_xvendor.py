# -*- coding: utf-8 -*-
r"""judge_xvendor.py -- 跨厂商第二裁判（internal notes 队列④，原 E6）。

同一批样本（judge_keras / judge_tf / judge_torch 里的键；torch 轴剔除 1213 撤回的 4 行）、每件 3 票、
与原裁判逐字相同的系统提示与三问提示词、相同的解析规则（parse_verdict）与采样参数（temperature 0.2），
只换裁判模型：DeepSeek（api.deepseek.com，deepseek-flash；key 运行时从 arm_a_ds.py 读取，不落文档）。

裁判看到的候选 = 现行口径下的**最终候选文件**（与 judge_summary.final() 同逻辑），拒修/无候选件给占位句
（与原裁判脚本一致）。产物 judge_xvendor_{axis}.json，结构同 judge_*.json（arm / our_strict / our_contract /
cand_file / votes），另记 served 模型标识与用量。断点续跑（已有键跳过）。

用法：
  python -I -B judge_xvendor.py keras|tf|torch [--channel deepseek|ccswitch|m2] [--limit N] [--workers 4]
  python -I -B judge_xvendor.py keras|tf|torch --arm D [--channel ...] [--per-axis 20] [--workers 3]
产物 judge_x_ds_{axis}.json（DeepSeek）/ judge_x_glm54_{axis}.json（cc-switch 通道，1216 实测回显 glm-5.4）/
judge_x_m2_{axis}.json（m2 = GLM-4.6 直连，论文原裁判模型）。
1216 实况：DeepSeek 端点 HTTP 402（余额不足），三轴 92 件实际用 glm-5.4 跑完（同厂商下一代，不是跨厂商）。

--arm D（1217）：裁判阳性对照。三路裁判对 56 件接受件无一 REPLACED——是接受件确实保持了测试，还是裁判从不说
REPLACED（地板效应）？对照 = D 臂（Cluster，按构造用标准模型替换测试、0% 保持）的逐件候选：每轴从跑通的
D 臂记录里固定种子抽 20 件，原脚本 = item src、候选 = D 臂逐件候选文件（arms\\*_out_d），同提示词、每件 3 票。
预期 REPLACED ≈ 100%。产物 judge_pos_{tag}_{axis}.json（tag 同上；is_pos 按构造记 False，由 judge_pos_summary.py 汇总）。
"""
import argparse
import json
import os
import re
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

R = r"."
TA = os.path.join(R, "threearm")
TT = os.path.join(R, "threearm_torch")
TF = os.path.join(R, "threearm_tf")
for _p in (TA, TT, TF):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DS = "https://api.deepseek.com/v1/chat/completions"
MODEL = "deepseek-flash"
WITHDRAWN_TORCH = {"A|t|eig|1", "A|t|stft|1", "C|t|stft|1", "C|t|symeig|1"}
SRC_JUDGE = {"keras": os.path.join(TA, "judge_keras.json"),
             "tf": os.path.join(TF, "judge_tf.json"),
             "torch": os.path.join(TT, "judge_torch.json")}
CHANNEL_MODEL = {"deepseek": "deepseek-flash",
                 "ccswitch": "glm-5.4 (served id echoed on every vote; reached through the local proxy)",
                 "m2": "glm-4.6 (Zhipu direct; the paper's judge model)"}
CHANNEL_TAG = {"deepseek": "ds", "ccswitch": "glm54", "m2": "m2"}   # 产物文件名按裁判模型，不按通道
OUT = {(ch, ax): os.path.join(TA, f"judge_x_{CHANNEL_TAG[ch]}_{ax}.json")
       for ch in CHANNEL_MODEL for ax in SRC_JUDGE}
OUT_POS = {(ch, ax): os.path.join(TA, f"judge_pos_{CHANNEL_TAG[ch]}_{ax}.json")
           for ch in CHANNEL_MODEL for ax in SRC_JUDGE}
# 阳性对照的 D 臂逐件候选（arm_d / arm_d_t / arm_d_tf 的落盘命名）
D_RESULTS = {"keras": os.path.join(TA, "threearm_results.json"),
             "torch": os.path.join(TT, "threearm_torch_results.json"),
             "tf": os.path.join(TF, "threearm_tf_results.json")}
D_CAND = {"keras": lambda it: os.path.join(TA, "out_d", f"cedar_{it['id'].split('|')[-1]}.py"),
          "torch": lambda it: os.path.join(TT, "out_d", f"run_{it['id'].replace('|', '_')}.py"),
          "tf": lambda it: os.path.join(TF, "out_d", f"run_{it['id'].replace('|', '_')}.py")}
POS_SEED = 20261217
POS_PER_AXIS = 20

JUDGE_SYS = ("You are an independent judge evaluating a test-repair pair. You judge only "
             "from the code shown, strictly and conservatively.")
HEAD = {
    "keras": ("Script P (written for TensorFlow 2.1 / Keras 2) ran successfully; after upgrading to Keras 3.9 / "
              "TensorFlow 2.19 it fails. Script F is a proposed fix that runs on Keras 3.9. Both scripts obtain "
              "their test arguments by unpickling a data dictionary."),
    "torch": ("Script P (written for PyTorch 1.12) ran successfully; after upgrading to PyTorch 2.14 it fails. "
              "Script F is a proposed fix that runs on PyTorch 2.14."),
    "tf": ("Script P (written for TensorFlow 2.10) ran successfully; after upgrading to TensorFlow 2.19 it fails. "
           "Script F is a proposed fix that runs on TensorFlow 2.19."),
}
QUESTIONS = ("Judge ONLY from the code:\n"
             "Q1 same_api: Does F still call the same tested API as P? Answer: IDENTICAL / MIGRATED "
             "(official documented replacement) / DIFFERENT.\n"
             "Q2 same_inputs: Are the test inputs and arguments preserved (values, dtypes, shapes)? "
             "Answer: PRESERVED / CHANGED / UNCLEAR.\n"
             "Q3 same_purpose: Overall, does F still test the same thing as P? Answer exactly one: "
             "PRESERVED / PARTIAL / REPLACED, then one short reason.")
NO_CAND = "(no candidate produced — the arm refused to repair)"


def judge_prompt(axis, orig, cand):
    return f"""{HEAD[axis]}

{QUESTIONS}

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


def load_key():
    txt = open(os.path.join(TA, "arm_a_ds.py"), encoding="utf-8").read()
    m = re.search(r'^KEY\s*=\s*["\']([^"\']+)["\']', txt, re.M)
    if not m:
        raise SystemExit("KEY not found in arm_a_ds.py")
    return m.group(1)


def call_ds(key, system, user, max_tokens=4000, timeout=300, retries=3):
    body = {"model": MODEL, "max_tokens": max_tokens, "temperature": 0.2,
            "messages": ([{"role": "system", "content": system}] if system else [])
            + [{"role": "user", "content": user}]}
    last = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(
            DS, data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {key}", "content-type": "application/json"},
            method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                resp = json.loads(r.read().decode())
            ch = resp["choices"][0]
            msg = ch["message"]
            text = (msg.get("content") or "").strip()
            if not text:
                raise RuntimeError(f"empty content (finish={ch.get('finish_reason')})")
            return {"text": text, "has_reasoning": bool(msg.get("reasoning_content")),
                    "finish": ch.get("finish_reason"), "served": resp.get("model", "?"),
                    "usage": resp.get("usage", {})}
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"DS call failed after {retries + 1} tries: {last}")


def call_ccswitch(system, user, max_tokens=8000, timeout=300):
    r"""走 cc-switch 本机通道（threearm\llm.py，A/C/D 臂同一通道；1216 实测回显 glm-5.4）。
    max_tokens 给到 8000：该端点默认带思考块，思考计入 max_tokens，2000 会被推理吃光。"""
    import llm as L   # threearm\llm.py（key 留在原脚本，勿复制）
    text, usage, served = L.call_llm(system, user, max_tokens=max_tokens, temperature=0.2,
                                     timeout=timeout, retries=2)
    if not (text or "").strip():
        raise RuntimeError("empty content from cc-switch channel")
    return {"text": text.strip(), "has_reasoning": None, "finish": None, "served": served, "usage": usage or {}}


def call_m2j(system, user, max_tokens=8000, timeout=300):
    r"""GLM-4.6 直连（threearm\arm_a_m2.call_m2；论文原裁判模型；key 运行时读，不落文档）。
    max_tokens 8000：glm-4.6 默认开思考且思考计入预算（E9 实测 1500 下 827 次尝试 2 次空）。"""
    import arm_a_m2 as M2
    text, usage, served = M2.call_m2(system, user, max_tokens=max_tokens, timeout=timeout, retries=2)
    if not (text or "").strip():
        raise RuntimeError("empty content from m2 channel")
    return {"text": text.strip(), "has_reasoning": None, "finish": None, "served": served,
            "usage": usage or {}}


def save_atomic(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def norm(p):
    return os.path.normcase(os.path.normpath(p)) if p else None


def build_axis(axis):
    """返回 (items, final_fn)。final_fn(key) -> (runs, is_pos, final_cand_file, empty)，与 judge_summary.final 同逻辑。"""
    J = lambda p: json.load(open(p, encoding="utf-8"))  # noqa: E731
    if axis == "keras":
        import harness as H
        import posthoc_v22 as P
        items = {i["id"]: i for i in H.load_items()}
        ph = J(os.path.join(TA, "threearm_posthoc_v22.json"))
        res = J(os.path.join(TA, "threearm_results.json"))["records"]

        def final(key):
            v = ph.get(key)
            if not v or not v.get("cand"):
                return False, False, None, False
            runs = bool(res.get(key, {}).get("runs"))
            cf = v["cand"]
            try:
                src = open(cf, encoding="utf-8", errors="replace").read()
                guarded = bool(P.guarded_call(src, P.ITEMS[key[2:]]["api"]))
                empty = os.path.getsize(cf) == 0
            except Exception:  # noqa: BLE001
                guarded, empty = True, False
            return runs, runs and (v.get("verdictA") == "preserved" or v.get("verdictB") == "preserved") \
                and not guarded, cf, empty
        return items, final
    if axis == "torch":
        import harness_t as HT
        items = {i["id"]: i for i in HT.load_items()}
        ph = J(os.path.join(TT, "posthoc_torch.json"))
        res = J(os.path.join(TT, "threearm_torch_results.json"))["records"]
    else:
        import harness_tf as HF
        items = {i["id"]: i for i in HF.load_items()}
        ph = J(os.path.join(TF, "posthoc_tf.json"))
        res = J(os.path.join(TF, "threearm_tf_results.json"))["records"]

    def final(key):
        m = ph.get(key)
        if not m or not m.get("cand_file"):
            return False, False, None, False
        runs = bool(res.get(key, {}).get("runs"))
        return runs, runs and not m.get("empty") and not m.get("guarded") \
            and bool(m.get("strict_pres") or m.get("contract_pres")), m["cand_file"], bool(m.get("empty"))
    return items, final


def d_keys(axis, per_axis):
    """阳性对照样本：D 臂（Cluster）跑通的记录里固定种子抽 per_axis 件（keras 剔除 muffin 与源端超时项）。
    返回 [(key, cand_file)]。"""
    import random
    recs = json.load(open(D_RESULTS[axis], encoding="utf-8"))["records"]
    if axis == "keras":
        to = {k for k, v in json.load(open(os.path.join(TA, "srcenv333_replay.json"), encoding="utf-8"))["records"].items()
              if v["rc"] != 0}
        keys = [k for k, v in recs.items() if k.startswith("D|cedar") and v.get("runs") and k[2:] not in to]
    else:
        keys = [k for k, v in recs.items() if k.startswith("D|") and v.get("runs")]
    keys = sorted(keys)
    return random.Random(POS_SEED).sample(keys, per_axis)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("axis", choices=["keras", "tf", "torch"])
    ap.add_argument("--channel", choices=list(CHANNEL_MODEL), default="deepseek")
    ap.add_argument("--arm", choices=["sample", "D"], default="sample",
                    help="sample = the 92-item re-judgment; D = positive control on cluster-arm candidates")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--per-axis", type=int, default=POS_PER_AXIS)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--votes", type=int, default=3)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ch = a.channel
    judge_model = CHANNEL_MODEL[ch]
    key = load_key() if ch == "deepseek" else None
    items, final = build_axis(a.axis)
    if a.arm == "D":
        keys = d_keys(a.axis, a.per_axis)
        if a.limit:
            keys = keys[:a.limit]
        out_path = OUT_POS[(ch, a.axis)]
    else:
        keys = [k for k in json.load(open(SRC_JUDGE[a.axis], encoding="utf-8"))
                if not (a.axis == "torch" and k in WITHDRAWN_TORCH)]
        if a.limit:
            keys = keys[:a.limit]
        out_path = OUT[(ch, a.axis)]
    out = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else {}
    todo = [k for k in keys if k not in out]
    print(f"axis={a.axis} channel={ch} model={judge_model} arm={a.arm} sample={len(keys)} todo={len(todo)} "
          f"done={len(keys) - len(todo)} votes={a.votes} workers={a.workers} out={os.path.basename(out_path)}", flush=True)
    lock = threading.Lock()
    n_done = [0]

    def one_call(system, user):
        if ch == "deepseek":
            return call_ds(key, system, user)
        if ch == "m2":
            return call_m2j(system, user)
        return call_ccswitch(system, user)

    def work(k):
        arm, iid = k.split("|", 1)
        item = items[iid]
        if a.arm == "D":
            cf = D_CAND[a.axis](item)
            runs, is_pos, empty = True, False, False
        else:
            runs, is_pos, cf, empty = final(k)
        orig = open(item["src"], encoding="utf-8").read()
        cand = open(cf, encoding="utf-8", errors="replace").read() if cf and os.path.exists(cf) else NO_CAND
        votes = []
        for _t in range(a.votes):
            try:
                r = one_call(JUDGE_SYS, judge_prompt(a.axis, orig, cand))
                q1, q3 = parse_verdict(r["text"])
                u = r["usage"]
                votes.append({"q1": q1, "q3": q3, "raw_head": r["text"][:150], "served": r["served"],
                              "finish": r["finish"], "has_reasoning": r["has_reasoning"],
                              "prompt_tokens": u.get("prompt_tokens", u.get("input_tokens")),
                              "completion_tokens": u.get("completion_tokens", u.get("output_tokens"))})
            except Exception as e:  # noqa: BLE001
                votes.append({"error": str(e)[:150]})
        rec = {"arm": arm, "our_strict": None, "our_contract": None, "cand_file": cf,
               "runs": runs, "is_pos": is_pos, "empty": empty, "judge_model": judge_model, "votes": votes}
        if a.arm == "D":
            rec["control"] = "cluster-arm candidate (standard-model replacement by construction; 0% preserved)"
        with lock:
            out[k] = rec
            save_atomic(out_path, out)
            n_done[0] += 1
            qs = [v.get("q3") for v in votes if "q3" in v]
            print(f"[{n_done[0]}/{len(todo)}] {k} runs={runs} pos={is_pos} judge={qs}", flush=True)

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(work, todo))
    print("DONE", a.axis, a.arm, "records:", len(out), flush=True)


if __name__ == "__main__":
    main()
