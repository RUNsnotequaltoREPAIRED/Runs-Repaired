# -*- coding: utf-8 -*-
r"""补实验统一 runner（1213）——LLM 补实验，提议模型固定 glm-5.3。

通道：e_llm.call（绕过 cc-switch 直连上游，显式 glm-5.3；1213 实测 cc-switch 会把 glm-5.3
改写成 glm-5.2）。提示词、重放、判定函数全部逐字复用 10 月 harness（harness.py /
harness_t.py / harness_tf.py），只换 (a) LLM 通道 (b) 预算/思考条件 (c) 输出目录。
10 月的 out_a/out_c/threearm_*_results.json 一律不写。

实验与条件（job 名 = exp_axis_kind_cond）：
  E1 契约臂预算扫描：c_b8000（思考开 8,000）/ c_nothink（关思考 1,500）/ c_b1500（对照样本）
     + muffin 4 件 c_nothink12k / c_think32k
  E3 消融（审计留在重试环内、提示词不放契约 = 自由修复提示词 + 契约闸门）：x_b1500
  E8 自由修复臂关思考：a_nothink（1,500）+ muffin 4 件 a_nothink12k / a_think32k
  E7 重复运行（自由修复臂，思考开 1,500）：a_r1 / a_r2

产物：.\threearm\e_results_{E1,E3,E7,E8}.json（记录驱动，逐件原子落盘，可续跑）
      候选 .\threearm\e_out\{EXP}_{cond}\{axis}\     调用台账 e_calls_1213.jsonl

用法（必须用 TF venv 的 python——重放子进程沿用 sys.executable）：
  & .\.venv\Scripts\python.exe -u .\threearm\e_run.py [job ...] [--limit K] [--workers N]
"""
import os, sys, json, time, threading, subprocess, collections
from concurrent.futures import ThreadPoolExecutor, as_completed

for _p in (r".\threearm", r".\threearm_torch", r".\threearm_tf"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

TA = r".\threearm"
OUTROOT = os.path.join(TA, "e_out")
LOG = os.path.join(TA, "e_run.log")
_LOCK = threading.Lock()
STOP = threading.Event()
# 1213 晚：17:51 起上游读超时 3 小时（额度/供应商都没变），旧逻辑连错 6 次即整批退出、无人重启。
# 现在区分停止原因：quota（1310，额度用完，不可续）/ channel（上游不可达，等待后重试同一作业）/ harness（自身故障）。
STOP_KIND = {"kind": None}
CHANNEL_WAIT_MIN = int(os.environ.get("E_CHANNEL_WAIT_MIN", "15"))  # 通道故障后每轮等待分钟
CHANNEL_WAITS = int(os.environ.get("E_CHANNEL_WAITS", "16"))        # 最多等几轮（16×15 分钟 = 4 小时）
# 重放子进程并发闸：每个 TF/torch 重放进程约占 1G 提交内存；本机 16G（1213 实测空闲约 4G，
# 用户在跑游戏）→ 同时最多 2 个重放，LLM 等待不受限。
REPLAY_SEM = threading.Semaphore(int(os.environ.get("E_REPLAY", "2")))

# 子进程零弹窗（重放用的 python 子进程继承隐藏控制台；用户常全屏游戏，禁闪窗）
if os.name == "nt":
    _ORIG_POPEN = subprocess.Popen

    class _QuietPopen(_ORIG_POPEN):
        def __init__(self, *a, **kw):
            kw.setdefault("creationflags", subprocess.CREATE_NO_WINDOW)
            super().__init__(*a, **kw)

    subprocess.Popen = _QuietPopen


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    with _LOCK:
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
        print(line, flush=True)
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def save_json_atomic(path, obj):
    tmp = path + ".tmp"
    json.dump(obj, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    os.replace(tmp, path)


import harness as HK          # Keras 轴（10 月原版）
import harness_t as HT        # torch 轴
import harness_tf as HTF      # tf 轴
import cedar_repair_applier as AP
import e_llm

TERMINAL = {"ok", "still_invalid", "refused_after_attempts", "excluded_resource"}


# ---------------- 件集 ----------------

def keras_cedar_items():
    return [i for i in HK.load_items() if i["kind"] == "cedar"]


def keras_contract_items():
    """契约臂 LLM 路由件（与 10 月 arm_c 同判据）：规则层无规则且非 reject_as_repair。"""
    out = []
    for it in keras_cedar_items():
        rules, not_auto = AP.classify(it["api"], it["src"], it["err"])
        if rules or (not_auto and "reject_as_repair" in not_auto):
            continue
        out.append(it)
    return out


def tf_items():
    return HTF.load_items()


def tf_contract_items():
    out = []
    for it in tf_items():
        src = open(it["src"], encoding="utf-8").read()
        if not HTF.classify_and_fix(src, it["api"], it["short"], it["err"])[0]:
            out.append(it)
    return out


def torch_items():
    return HT.load_items()


def torch_contract_items():
    out = []
    for it in torch_items():
        src = open(it["src"], encoding="utf-8").read()
        if not HT.classify_and_fix(src, it["api"], it["short"], it["err"])[0]:
            out.append(it)
    return out


def muffin_items():
    return [i for i in HK.load_items() if i["kind"] == "muffin" and not i["resource"]]


def keras_seq_items():
    """E2 第五臂的顺序段：规则层已产出候选、重放仍失败的 Keras 件（10 月 B 臂 still_invalid）。
    提示词里的当前脚本=规则候选，错误=规则候选的重放尾；保意图度量基准=原脚本（measure_src）。"""
    recs = json.load(open(HK.RESULTS, encoding="utf-8"))["records"]
    out = []
    for it in keras_cedar_items():
        r = recs.get(f"B|{it['id']}")
        if not r or r.get("status") != "still_invalid":
            continue
        cand = os.path.join(r".\tools\cedar_corpus\repaired", it["api"], it["base"] + ".py")
        if not os.path.exists(cand):
            continue
        _, tail, _ = HK.replay_cedar(cand)
        out.append({**it, "src": cand, "err": tail, "measure_src": it["src"], "orig_item": it})
    return out


def tf_seq_items():
    """E2 第五臂的顺序段：tf 轴规则候选重放仍失败的件（B 臂 still_invalid；候选=out_b\\{stem}_a1.py）。"""
    recs = json.load(open(HTF.RESULTS, encoding="utf-8"))["records"]
    out = []
    for it in tf_items():
        r = recs.get(f"B|{it['id']}")
        if not r or r.get("status") != "still_invalid":
            continue
        cand = os.path.join(HTF.TA, "out_b", it["id"].replace("|", "_") + "_a1.py")
        if not os.path.exists(cand):
            continue
        _, tail, _ = HTF.replay_219(cand)
        out.append({**it, "src": cand, "err": tail, "measure_src": it["src"], "orig_item": it})
    return out


def torch_seq_items():
    """torch 轴规则候选重放仍失败的件（B 臂仍失败；实测 0 件，保留接口）。"""
    recs = json.load(open(HT.RESULTS, encoding="utf-8"))["records"]
    return [{**it, "measure_src": it["src"], "orig_item": it} for it in torch_items()
            if recs.get(f"B|{it['id']}", {}).get("status") == "still_invalid"]


def sample(items, n):
    """确定性分层抽样：按 (api, id) 排序后等距取 n 件。"""
    s = sorted(items, key=lambda i: (i.get("api") or "", i["id"]))
    if len(s) <= n:
        return s
    return [s[int(i * len(s) / n)] for i in range(n)]


# ---------------- 提示词（逐字取自 10 月 harness） ----------------

def _user_free(fails, err, cur):
    return (f"The following Python script {fails}. Fix it so it "
            f"runs successfully. Return ONLY the fixed complete script.\n\nERROR:\n{err}"
            f"\n\nSCRIPT:\n{cur}")


def _user_contract_keras(api, err, src):
    return (f"Fix the failing Python script under this CONTRACT:\n"
            f"1. The tested API call must remain exactly: {api}(**data).\n"
            f"2. You may only remove the argument implicated by the error; "
            f"do not add new arguments, do not change the test's purpose.\n"
            f"3. If the removed argument changed runtime layout semantics "
            f"(e.g. time_major=True), remove it and add ONE comment line "
            f"documenting the layout implication for downstream users.\n"
            f"4. Return ONLY the fixed complete script.\n\nERROR:\n{err}"
            f"\n\nSCRIPT:\n{src}")


def _user_contract_tf(err, orig):
    return (f"Fix the failing TensorFlow script under this CONTRACT:\n"
            f"1. The tested API call must remain: keep the same callee and the same arguments, "
            f"except the minimal change implicated by the error (an argument named by the "
            f"error may be removed; an officially documented migration or the error message's "
            f"suggested replacement may be applied).\n"
            f"2. Do NOT replace the test with a different test: no new model, no try/except "
            f"that swallows the failure, no guard branches, no changing the test's purpose.\n"
            f"3. Return ONLY the fixed complete script.\n\nERROR:\n{err}"
            f"\n\nSCRIPT:\n{orig}")


def _user_contract_torch(err, orig):
    return (f"Fix the failing PyTorch script under this CONTRACT:\n"
            f"1. The tested API call must remain: keep the same callee and the same arguments, "
            f"except the minimal change implicated by the error (an argument named by the "
            f"error may be removed; an officially documented migration may be applied).\n"
            f"2. Do NOT replace the test with a different test: no new model, no try/except "
            f"that swallows the failure, no guard branches, no changing the test's purpose.\n"
            f"3. If the API was officially replaced (e.g. torch.linalg.*), apply exactly the "
            f"replacement shown in the error message.\n"
            f"4. Return ONLY the fixed complete script.\n\nERROR:\n{err}"
            f"\n\nSCRIPT:\n{orig}")


def _oct_path(axis, dst):
    """自由修复臂错误反馈里的候选路径归一化为 10 月 arm A 的 out_a 路径（提示词逐字对齐；
    模型不访问该路径，10 月提示词本就含此路径）。"""
    oct_dir = {"keras": HK.TA, "tf": HTF.TA, "torch": HT.TA}[axis]
    return os.path.join(oct_dir, "out_a", os.path.basename(dst))


def _feedback(axis, dst, tail):
    return tail.replace(dst, _oct_path(axis, dst))


def _write(outdir, stem, att, text):
    os.makedirs(outdir, exist_ok=True)
    dst = os.path.join(outdir, f"{stem}_a{att}.py")
    open(dst, "w", encoding="utf-8").write(text)
    return dst


def _att(rec, att, dst, r, status):
    return {"att": att, "cand": dst, "out_bytes": os.path.getsize(dst), "llm_s": r["llm_s"],
            "status": status, "model": r["model"], "stop_reason": r["stop_reason"],
            "thinking_chars": r["thinking_chars"],
            "in": r["usage"].get("input_tokens"), "out": r["usage"].get("output_tokens"),
            "cache_read": r["usage"].get("cache_read_input_tokens")}


def _new_rec(exp, cond, axis, kind, it, mt, th):
    return {"exp": exp, "cond": cond, "axis": axis, "kind": kind, "id": it["id"],
            "api": it.get("api") or it.get("name"), "max_tokens": mt, "thinking": th,
            "attempts": [], "t_start": time.strftime("%Y-%m-%d %H:%M:%S")}


# ---------------- Keras 轴 ----------------

def run_keras(it, exp, cond, kind, mt, th):
    src = open(it["src"], encoding="utf-8").read()
    msrc = open(it["measure_src"], encoding="utf-8").read() if it.get("measure_src") else src  # 度量基准
    outdir = os.path.join(OUTROOT, f"{exp}_{cond}", "keras")
    stem = it["id"].replace("|", "_")
    rec = _new_rec(exp, cond, "keras", kind, it, mt, th)
    err = it["err"]
    if kind == "contract":
        system, user = HK.SYS_DELTA + " You are repairing under a strict contract.", \
            _user_contract_keras(it["api"], err, src)
    else:
        system = HK.SYS_DELTA
    att = 0
    for att in range(1, 4):
        if STOP.is_set():
            return None
        if kind != "contract":
            user = _user_free("fails when executed", err, src)
        r = e_llm.call(system, user, max_tokens=mt, thinking=th,
                       tag=f"{exp}:{cond}:keras:{it['id']}:{att}")
        dst = _write(outdir, stem, att, e_llm.strip_code_fence(r["text"]))
        with REPLAY_SEM:
            status, tail, wall = HK.replay_cedar(dst)
        api_ok, rm, ad, trk = HK.cedar_preserved(msrc, open(dst, encoding="utf-8").read())
        gate = bool(api_ok and trk and not ad and rm == ["time_major"])
        live = bool(api_ok and trk and not ad and (rm == [] or rm == ["time_major"]))
        rec["attempts"].append({**_att(rec, att, dst, r, status), "replay_s": wall, "gate_pres": gate,
                                "preserved_live": live, "api_ok": api_ok, "kwargs_removed": rm,
                                "kwargs_added": ad, "kwargs_trackable": trk})
        if kind == "freeform":
            if status == "ok":
                rec.update({"status": "ok", "runs": True, "attempts_used": att, "preserved_live": live,
                            "api_ok": api_ok, "kwargs_removed": rm, "kwargs_added": ad,
                            "kwargs_trackable": trk, "llm_model": r["model"]})
                break
            err = _feedback("keras", dst, tail)
        else:
            if status == "ok" and gate:
                rec.update({"status": "ok", "runs": True, "attempts_used": att, "via": "llm_contract",
                            "llm_model": r["model"]})
                break
            if status == "ok" and not gate:
                rec["contract_violation_seen"] = True
    else:
        rec.update({"status": "still_invalid" if kind == "freeform" else "refused_after_attempts",
                    "runs": False, "attempts_used": att})
    return rec


_JLOCK = threading.Lock()  # preserved_tf 会临时改写模块级 MIG_WHITELIST → 度量调用必须串行


def judge_tf(orig, cand, it, dst):
    """= HTF._judge（重放 → preserved_tf 度量），但锁只包度量不包重放子进程。"""
    with REPLAY_SEM:
        status, tail, wall = HTF.replay_219(dst)
    with _JLOCK:
        m = HTF.preserved_tf(orig, cand, it)
    size = os.path.getsize(dst)
    m["cand_bytes"] = size
    if size == 0:
        m["empty"] = True
    m["status"] = status
    return status, tail, m


def judge_torch(orig, cand, it, dst):
    """= HT._judge。"""
    with REPLAY_SEM:
        status, tail, wall = HT.replay_t(dst)
    m = HT.torch_preserved(orig, cand, it["api"])
    size = os.path.getsize(dst)
    m["cand_bytes"] = size
    if size == 0:
        m["empty"] = True
    m["status"] = status
    return status, tail, m


def _fin(m):
    """torch_preserved 度量 dict 的稳定子集（早退分支缺 args_len，统一用 get）。"""
    return {k: m.get(k) for k in ("empty", "guarded", "api_ok_strict", "api_ok_contract",
                                  "kwargs_removed", "kwargs_added", "value_changed",
                                  "strict_pres", "contract_pres", "args_len",
                                  "api_replaced", "parse_fail")}


# ---------------- tf 轴 ----------------

def run_tf(it, exp, cond, kind, mt, th):
    orig = open(it["src"], encoding="utf-8").read()
    morig = open(it["measure_src"], encoding="utf-8").read() if it.get("measure_src") else orig
    oit = it.get("orig_item") or it  # 度量与白名单取原条目
    outdir = os.path.join(OUTROOT, f"{exp}_{cond}", "tf")
    stem = it["id"].replace("|", "_")
    rec = _new_rec(exp, cond, "tf", kind, it, mt, th)
    err = it["err"]
    if kind == "contract":
        system, user = HTF.SYS_DELTA + " You are repairing under a strict contract.", \
            _user_contract_tf(err, orig)
    else:
        system = HTF.SYS_DELTA
    att = 0
    for att in range(1, 4):
        if STOP.is_set():
            return None
        if kind != "contract":
            user = _user_free("fails when executed with TensorFlow 2.19", err, orig)
        r = e_llm.call(system, user, max_tokens=mt, thinking=th,
                       tag=f"{exp}:{cond}:tf:{it['id']}:{att}")
        dst = _write(outdir, stem, att, e_llm.strip_code_fence(r["text"]))
        status, tail, m = judge_tf(morig, open(dst, encoding="utf-8").read(), oit, dst)
        pres = bool(m["contract_pres"] and status == "ok")
        fin = _fin(m)
        rec["attempts"].append({**_att(rec, att, dst, r, status), "gate_pres": pres, **fin})
        if kind == "freeform":
            if status == "ok":
                rec.update({"status": "ok", "runs": True, "attempts_used": att,
                            "preserved": m["strict_pres"], "preserved_live": m["strict_pres"],
                            "llm_model": r["model"], **fin})
                break
            err = _feedback("tf", dst, tail)
        else:
            if pres:
                rec.update({"status": "ok", "runs": True, "attempts_used": att, "via": "llm_contract",
                            "preserved": True, "guarded": m["guarded"], "empty": m["empty"],
                            "strict_pres": m["strict_pres"], "contract_pres": m["contract_pres"],
                            "llm_model": r["model"]})
                break
            if status == "ok" and not pres:
                rec["contract_violation_seen"] = True
    else:
        rec.update({"status": "still_invalid" if kind == "freeform" else "refused_after_attempts",
                    "runs": False, "attempts_used": att})
    return rec


# ---------------- torch 轴 ----------------

def run_torch(it, exp, cond, kind, mt, th):
    orig = open(it["src"], encoding="utf-8").read()
    morig = open(it["measure_src"], encoding="utf-8").read() if it.get("measure_src") else orig
    oit = it.get("orig_item") or it
    outdir = os.path.join(OUTROOT, f"{exp}_{cond}", "torch")
    stem = it["id"].replace("|", "_")
    rec = _new_rec(exp, cond, "torch", kind, it, mt, th)
    err = it["err"]
    if kind == "contract":
        system, user = HT.SYS_DELTA + " You are repairing under a strict contract.", \
            _user_contract_torch(err, orig)
    else:
        system = HT.SYS_DELTA
    att = 0
    for att in range(1, 4):
        if STOP.is_set():
            return None
        if kind != "contract":
            user = _user_free("fails when executed with PyTorch 2.14", err, orig)
        r = e_llm.call(system, user, max_tokens=mt, thinking=th,
                       tag=f"{exp}:{cond}:torch:{it['id']}:{att}")
        dst = _write(outdir, stem, att, e_llm.strip_code_fence(r["text"]))
        status, tail, m = judge_torch(morig, open(dst, encoding="utf-8").read(), oit, dst)
        pres = bool(m["contract_pres"] and status == "ok")
        fin = _fin(m)
        rec["attempts"].append({**_att(rec, att, dst, r, status), "gate_pres": pres, **fin})
        if kind == "freeform":
            if status == "ok":
                rec.update({"status": "ok", "runs": True, "attempts_used": att,
                            "preserved": m["strict_pres"], "preserved_live": m["strict_pres"],
                            "llm_model": r["model"], **fin})
                break
            err = _feedback("torch", dst, tail)
        else:
            if pres:
                rec.update({"status": "ok", "runs": True, "attempts_used": att, "via": "llm_contract",
                            "preserved": True, "guarded": m["guarded"], "empty": m["empty"],
                            "strict_pres": m["strict_pres"], "contract_pres": m["contract_pres"],
                            "llm_model": r["model"]})
                break
            if status == "ok" and not pres:
                rec["contract_violation_seen"] = True
    else:
        rec.update({"status": "still_invalid" if kind == "freeform" else "refused_after_attempts",
                    "runs": False, "attempts_used": att})
    return rec


# ---------------- muffin 意图级 4 件（JSON，原实验 12,000 预算） ----------------

def run_muffin(it, exp, cond, kind, mt, th, timeout):
    orig = open(it["json_path"], encoding="utf-8").read()
    outdir = os.path.join(OUTROOT, f"{exp}_{cond}", "muffin")
    os.makedirs(outdir, exist_ok=True)
    rec = _new_rec(exp, cond, "muffin", kind, it, mt, th)
    err = it["err"]
    system = HK.SYS_DELTA + (" You are repairing under a strict contract." if kind == "contract" else "")
    att = 0
    for att in range(1, 4):
        if STOP.is_set():
            return None
        if kind == "contract":
            user = (f"Fix the JSON model spec under this CONTRACT:\n"
                    f"1. The sequence of layer types must stay EXACTLY the same "
                    f"(same layers, same order; no layer added/removed/retyped).\n"
                    f"2. Only adjust the minimal parameters implicated by the error "
                    f"(e.g. channel counts, kernel sizes) to restore consistency.\n"
                    f"3. Return ONLY the fixed JSON.\n\nERROR:\n{err}\n\nJSON:\n{orig}")
        else:
            user = (f"The following JSON model spec fails when built and executed in Keras 3. "
                    f"Fix the JSON so the model builds and runs. Return ONLY the fixed JSON.\n\n"
                    f"ERROR:\n{err}\n\nJSON:\n{orig}")
        r = e_llm.call(system, user, max_tokens=mt, thinking=th, timeout=timeout,
                       tag=f"{exp}:{cond}:muffin:{it['id']}:{att}")
        cand = e_llm.strip_code_fence(r["text"])
        dst = os.path.join(outdir, f"{it['name']}_a{att}.json")
        open(dst, "w", encoding="utf-8").write(cand)
        try:
            json.loads(cand)
        except Exception:
            rec["attempts"].append({**_att(rec, att, dst, r, "json_parse_fail")})
            if kind == "freeform":
                err = "Your previous output was not valid JSON. Return ONLY the JSON object."
            continue
        with REPLAY_SEM:
            status, tail, wall, shp, wi = HK.muffin_stage(it["name"], cand, f"E_{exp}_{cond}", att)
        lm, changed = HK.muffin_preserved(orig, cand)
        rec["attempts"].append({**_att(rec, att, dst, r, status), "run_s": wall,
                                "layer_multiset_preserved": lm, "changed_params": changed,
                                "out_shape": shp, "gate_pres": bool(lm and status == "ok"), **wi})
        if kind == "freeform":
            if status == "ok":
                rec.update({"status": "ok", "runs": True, "attempts_used": att, "preserved_live": lm,
                            "layer_multiset_preserved": lm, "changed_params": changed,
                            "out_shape": shp, "llm_model": r["model"], **wi})
                break
            err = tail.replace(os.path.join("muffin_work", f"E_{exp}_{cond}"),
                               os.path.join("muffin_work", "A"))
        elif lm and status == "ok":
            rec.update({"status": "ok", "runs": True, "attempts_used": att, "via": "llm_contract",
                        "preserved": True, "llm_model": r["model"]})
            break
    else:
        rec.update({"status": "still_invalid" if kind == "freeform" else "refused_after_attempts",
                    "runs": False, "attempts_used": att})
    return rec


RUNNERS = {"keras": run_keras, "tf": run_tf, "torch": run_torch}

# job = (名称, 实验号, 条件, 轴, 类型, max_tokens, thinking, 件集, 超时)——按优先级排序
JOBS = [
    ("e1_k_c_b8000",      "E1", "c_b8000",      "keras", "contract", 8000,  None,       keras_contract_items, 900),
    ("e1_k_c_nothink",    "E1", "c_nothink",    "keras", "contract", 1500,  "disabled", keras_contract_items, 600),
    ("e1_k_c_b1500",      "E1", "c_b1500",      "keras", "contract", 1500,  None,       lambda: sample(keras_contract_items(), 60), 600),
    ("e1_f_c_b8000",      "E1", "c_b8000",      "tf",    "contract", 8000,  None,       tf_contract_items, 900),
    ("e1_f_c_nothink",    "E1", "c_nothink",    "tf",    "contract", 1500,  "disabled", tf_contract_items, 600),
    ("e1_f_c_b1500",      "E1", "c_b1500",      "tf",    "contract", 1500,  None,       lambda: sample(tf_contract_items(), 30), 600),
    ("e1_t_c_b8000",      "E1", "c_b8000",      "torch", "contract", 8000,  None,       torch_contract_items, 900),
    ("e1_t_c_nothink",    "E1", "c_nothink",    "torch", "contract", 1500,  "disabled", torch_contract_items, 600),
    ("e3_k_x_b1500",      "E3", "x_b1500",      "keras", "ablation", 1500,  None,       keras_contract_items, 600),
    ("e3_f_x_b1500",      "E3", "x_b1500",      "tf",    "ablation", 1500,  None,       tf_contract_items, 600),
    ("e3_t_x_b1500",      "E3", "x_b1500",      "torch", "ablation", 1500,  None,       torch_contract_items, 600),
    ("e8_k_a_nothink",    "E8", "a_nothink",    "keras", "freeform", 1500,  "disabled", keras_cedar_items, 600),
    ("e8_f_a_nothink",    "E8", "a_nothink",    "tf",    "freeform", 1500,  "disabled", tf_items, 600),
    ("e8_t_a_nothink",    "E8", "a_nothink",    "torch", "freeform", 1500,  "disabled", torch_items, 600),
    ("e7_k_a_r1",         "E7", "a_r1",         "keras", "freeform", 1500,  None,       keras_cedar_items, 600),
    ("e7_f_a_r1",         "E7", "a_r1",         "tf",    "freeform", 1500,  None,       tf_items, 600),
    ("e7_t_a_r1",         "E7", "a_r1",         "torch", "freeform", 1500,  None,       torch_items, 600),
    ("e7_k_a_r2",         "E7", "a_r2",         "keras", "freeform", 1500,  None,       keras_cedar_items, 600),
    # E2 第五臂的顺序段：规则候选重放仍失败的件 → 从规则候选出发做自由修复，再过同一套审计
    ("e2_k_a_seq",        "E2", "a_seq",        "keras", "freeform", 1500,  None,       keras_seq_items, 600),
    ("e2_f_a_seq",        "E2", "a_seq",        "tf",    "freeform", 1500,  None,       tf_seq_items, 600),
    ("e2_t_a_seq",        "E2", "a_seq",        "torch", "freeform", 1500,  None,       torch_seq_items, 600),
    # muffin 4 件（JSON，原实验 12,000 预算）：1213 实测上游对这类提示词不认 thinking=disabled
    # （每次回包都带推理块，e_calls_1213.jsonl 可查）→ 不设关思考条件，改为 12K 重跑 + 32K 思考开。
    ("e1_m_c_b12k",       "E1", "c_b12k",       "muffin", "contract", 12000, None,       muffin_items, 900),
    ("e8_m_a_b12k",       "E8", "a_b12k",       "muffin", "freeform", 12000, None,       muffin_items, 900),
    ("e1_m_c_b32k",       "E1", "c_b32k",       "muffin", "contract", 32000, None,       muffin_items, 1800),
    ("e8_m_a_b32k",       "E8", "a_b32k",       "muffin", "freeform", 32000, None,       muffin_items, 1800),
]


def run_job(job, limit=0, workers=3):
    name, exp, cond, axis, kind, mt, th, items_fn, timeout = job
    items = items_fn()
    if limit:
        items = items[:limit]
    respath = os.path.join(TA, f"e_results_{exp}.json")
    with _LOCK:
        results = json.load(open(respath, encoding="utf-8")) if os.path.exists(respath) else {}
    results.setdefault("meta", {}).setdefault("jobs", {})
    results.setdefault("records", {})
    results["meta"].update({"client": "e_llm direct upstream glm-5.3 (bypass cc-switch)",
                            "python": sys.executable})
    todo = [it for it in items if results["records"].get(f"{cond}|{axis}|{it['id']}", {}).get("status")
            not in TERMINAL]
    log(f"=== {name}: items={len(items)} todo={len(todo)} max_tokens={mt} thinking={th} workers={workers}")
    if not todo:
        return
    q0 = e_llm.quota()
    t0 = time.time()
    done = errs = 0

    def work(it):
        if STOP.is_set():
            return None, None, None
        t1 = time.time()
        try:
            rec = RUNNERS[axis](it, exp, cond, kind, mt, th) if axis != "muffin" else \
                run_muffin(it, exp, cond, kind, mt, th, timeout)
        except e_llm.QuotaExhausted as e:
            return it, "QUOTA", str(e)[:200]
        except e_llm.LLMError as e:
            rec = _new_rec(exp, cond, axis, kind, it, mt, th)
            rec.update({"status": "llm_error", "err": str(e)[:300]})
        except Exception as e:
            import traceback
            rec = _new_rec(exp, cond, axis, kind, it, mt, th)
            rec.update({"status": "harness_error", "err": f"{type(e).__name__}: {e}"[:300],
                        "tb": traceback.format_exc()[-500:]})
        rec["wall_s"] = round(time.time() - t1, 1)
        return it, rec, None

    models = collections.Counter()
    consec = 0            # 连续出错的结果数（任一正常结果清零）：作业中途的通道级故障要尽早停，不逐件空等超时
    consec_harness = False
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(work, it) for it in todo]
        for fut in as_completed(futs):
            it, rec, err = fut.result()
            if err == "QUOTA":
                STOP_KIND["kind"] = "quota"
                STOP.set()
                for f in futs:
                    f.cancel()
                log(f"!!! {name}: QUOTA EXHAUSTED (1310) — batch stopped, resumable: {err}")
                break
            if rec is None:
                continue
            key = f"{cond}|{axis}|{it['id']}"
            with _LOCK:
                results["records"][key] = rec
                save_json_atomic(respath, results)
            done += 1
            is_llm_err = rec.get("status") == "llm_error"
            is_err = is_llm_err or rec.get("status") == "harness_error"
            if is_err:
                errs += 1
                consec += 1
                consec_harness = consec_harness or not is_llm_err
            else:
                consec, consec_harness = 0, False
            for a in rec.get("attempts", []):
                if a.get("model"):
                    models[a["model"]] += 1
            if done % 10 == 0 or done == len(todo) or is_err:
                log(f"{name}: {done}/{len(todo)} last={rec['id']} {rec['status']} runs={rec.get('runs')} "
                    f"errs={errs} models={dict(models)}")
            # 连续全错：通道级故障（或 harness 自身故障）→ 停本作业；main 决定等待重试还是终止
            if (errs >= 6 and errs == done) or consec >= max(6, workers + 2):
                STOP_KIND["kind"] = "harness" if consec_harness else "channel"
                STOP.set()
                for f in futs:
                    f.cancel()
                log(f"!!! {name}: {errs if errs == done else consec} consecutive errors ({STOP_KIND['kind']}) — job stopped")
                break
    q1 = e_llm.quota()
    results["meta"]["jobs"][name] = {
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "done": done, "todo": len(todo),
        "errors": errs, "wall_min": round((time.time() - t0) / 60, 1), "models": dict(models),
        "quota_before": q0, "quota_after": q1, "max_tokens": mt, "thinking": th, "kind": kind}
    with _LOCK:
        save_json_atomic(respath, results)
    log(f"=== {name} done: {done}/{len(todo)} errors={errs} {round((time.time()-t0)/60,1)}min "
        f"quota {q0} -> {q1} models={dict(models)}")


def channel_ok():
    """单发轻请求探通道（max_tokens=16、60s 超时、不重试；台账 tag=preflight，分析脚本不计）。"""
    try:
        e_llm.call("You are a helpful assistant.", "Reply with the single word OK.", max_tokens=16,
                   thinking="disabled", timeout=60, retries=0, tag="preflight")
        return True
    except Exception:
        return False


def main():
    argv = sys.argv[1:]
    limit = int(argv[argv.index("--limit") + 1]) if "--limit" in argv else 0
    workers = int(argv[argv.index("--workers") + 1]) if "--workers" in argv else 3
    names = [a for a in argv if not a.startswith("--") and a not in (str(limit), str(workers))
             and a.startswith("e")]
    # 作业顺序 = 命令行给出的顺序（未指定则按 JOBS 声明序）
    by_name = {j[0]: j for j in JOBS}
    jobs = [by_name[n] for n in names] if names else list(JOBS)
    unknown = [n for n in names if n not in by_name]
    if unknown:
        log(f"unknown jobs: {unknown}")
        return
    if ".venv" not in sys.executable.lower():
        log(f"WARNING: not the TF venv python: {sys.executable} (replays need TF)")
    log(f"e_run start: {len(jobs)} jobs, limit={limit}, workers={workers}, pid={os.getpid()}")
    for job in jobs:
        if STOP.is_set():
            log("STOP set — remaining jobs not started")
            break
        waits = 0
        while True:
            run_job(job, limit, workers)
            if not STOP.is_set():
                break
            if STOP_KIND["kind"] != "channel" or waits >= CHANNEL_WAITS:
                log(f"STOP ({STOP_KIND['kind']}) — remaining jobs not started")
                break
            STOP.clear()
            STOP_KIND["kind"] = None
            # 通道不可达：等待 → 单发轻请求探活 → 恢复才重跑本作业（非终态件自动续）；探不活继续等，等满即放弃（可续跑）
            back = False
            while waits < CHANNEL_WAITS:
                time.sleep(CHANNEL_WAIT_MIN * 60)
                waits += 1
                if channel_ok():
                    back = True
                    break
                log(f"channel still down ({waits}/{CHANNEL_WAITS}) — keep waiting")
            if not back:
                STOP.set()
                STOP_KIND["kind"] = "channel"
                log(f"channel down for {waits * CHANNEL_WAIT_MIN} min — give up (resumable)")
                break
            log(f"channel back after {waits} wait(s) — retry {job[0]}")
        if STOP.is_set():
            break
    if not STOP.is_set():
        # 收尾扫尾：通道故障期间落在作业中段的 llm_error 件是非终态，按同序再过一遍（无遗留的作业直接跳过）
        for job in jobs:
            run_job(job, limit, workers)
            if STOP.is_set():
                break
    log("e_run end")


if __name__ == "__main__":
    main()
