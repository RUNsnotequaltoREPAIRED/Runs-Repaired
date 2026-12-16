# -*- coding: utf-8 -*-
r"""三臂对比实验 harness（快版 53+6）：A=LLM 自由修(已发表基线口径) / B=纯规则 / C=规则+契约内 LLM。
语料：CEDAR EAGLE-17 invalid 53（LSTM22+GRU22+AvgPool2D8+SepConv2D1）+ muffin_k3 前向失败 6
（imagenet_19/41=资源型全臂排除 → 实际修复对象 4）。
判定双口径：runs（已发表基线：load/build+predict 跑通）+ preserved（保意图：API/kwargs 或层多重集）。
断点续跑：threearm_results.json 每条落盘。"""
import os, sys, json, ast, re, time, shutil, subprocess, pickle, copy, collections

TA = r".\threearm"
sys.path.insert(0, TA)
sys.path.insert(0, r".\tools")
PY = sys.executable

CEDAR_CORPUS = r".\tools\cedar_corpus\generated_input\args\tensorflow\2.1.0"
CEDAR_REPORT = r".\tools\cedar_corpus\phaseA_replay_report.json"
EAGLE_APIS = ["tf.keras.layers.LSTM", "tf.keras.layers.gru",
              "tf.keras.layers.AveragePooling2D", "tf.keras.layers.SeparableConv2D"]
PB_CENSUS = r".\tools\cedar_corpus\phaseB_census.json"  # 333 白名单（16 位 hash）
MUFFIN_ROOT = r".\muffin_k3"
BUILDER = r".\muffin_build_v2.py"
FWD_WORKER = r".\mf_replay\muffin_k3_forward_worker.py"
RESULTS = os.path.join(TA, "threearm_results.json")
RESOURCE_MUFFIN = {"imagenet_19", "imagenet_41"}

import cedar_repair_applier as AP  # B 臂规则（tools\cedar_repair_applier.py）
from llm import call_llm, strip_code_fence


# ---------------- 语料 ----------------

def load_items():
    items = []
    rep = json.load(open(CEDAR_REPORT, encoding="utf-8"))
    for api in EAGLE_APIS:
        for s in rep[api]["scripts"]:
            if s["status"] != "invalid":
                continue
            items.append({
                "id": f"cedar|{api.split('.')[-1]}|{s['script'][:8]}",
                "kind": "cedar", "api": api, "base": s["script"],
                "src": os.path.join(CEDAR_CORPUS, api, s["script"] + ".py"),
                "err": (s.get("sig", "")[:300] + "\n" + (s.get("tail") or "")[-1200:]).strip(),
            })
    mf = json.load(open(os.path.join(TA, "muffin5_fails.json"), encoding="utf-8"))
    for name, v in sorted(mf.items()):
        items.append({
            "id": f"muffin|{name}", "kind": "muffin", "name": name,
            "resource": name in RESOURCE_MUFFIN or v.get("forward") == "timeout",
            "json_path": os.path.join(MUFFIN_ROOT, name, "model.json"),
            "err": (v.get("err") or "")[-1500:],
        })
    # ---- 333 全量扩容（1013 实锤修正）：invalid_by_api 333 = phaseA replay 同批脚本
    # （16 位 hash 是 replay 40 位 hash 的前缀，EAGLE 53 全含于 333 → 内部核验记录的
    #   "合并 386"系双算，语料全集实为 333）。新增 280 = 333 - EAGLE 已跑 53。
    # err 直接用 replay 报告的 sig+tail（与 EAGLE 段同式同源）；9 件 env_false 不在白名单。
    pb3 = json.load(open(PB_CENSUS, encoding="utf-8"))["invalid_by_api"]
    h16set = {(api, sc[:16]) for api, lst in pb3.items() for sc in lst}
    for api, blk in rep.items():
        if api in EAGLE_APIS or not isinstance(blk, dict) or "scripts" not in blk:
            continue
        for s in blk["scripts"]:
            if s["status"] != "invalid" or (api, s["script"][:16]) not in h16set:
                continue
            items.append({
                "id": f"cedarb|{api.split('.')[-1]}|{s['script'][:8]}",
                "kind": "cedar", "api": api, "base": s["script"],
                "src": os.path.join(CEDAR_CORPUS, api, s["script"] + ".py"),
                "err": ((s.get("sig", ""))[:300] + "\n" + (s.get("tail") or "")[-1200:]).strip(),
            })
    return items


# ---------------- 判定器（一次一个 TF 子进程） ----------------

def save_json_atomic(path, obj):
    """原子落盘（tmp+os.replace）：防崩在覆盖写中途损坏进度文件。"""
    tmp = path + ".tmp"
    json.dump(obj, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def sub_run(args, timeout, cwd=r"."):
    t0 = time.time()
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=timeout, cwd=cwd)
        return r.returncode, (r.stderr or r.stdout or "")[-800:], round(time.time() - t0, 1)
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT", round(time.time() - t0, 1)


def replay_cedar(py_file, timeout=120):
    rc, tail, wall = sub_run([PY, py_file], timeout)
    return ("ok" if rc == 0 else "fail", tail, wall)


def muffin_stage(name, cand_json_text, arm, attempt):
    """写候选目录→build→forward。返回 (status, tail, wall_s, out_shape, weights_info)。"""
    base = os.path.join(TA, "muffin_work", arm, name, f"a{attempt}", name)
    if os.path.exists(os.path.dirname(base)):
        shutil.rmtree(os.path.dirname(base), ignore_errors=True)
    os.makedirs(base, exist_ok=True)
    open(os.path.join(base, "model.json"), "w", encoding="utf-8").write(cand_json_text)
    src_dir = os.path.join(MUFFIN_ROOT, name)
    shutil.copytree(os.path.join(src_dir, "initial_weights"),
                    os.path.join(base, "initial_weights"))
    if os.path.exists(os.path.join(src_dir, "inputs.npz")):
        shutil.copy2(os.path.join(src_dir, "inputs.npz"), os.path.join(base, "inputs.npz"))
    out_dir = os.path.join(base, "_h5")
    rc, tail, wall = sub_run([PY, BUILDER, os.path.dirname(base), out_dir,
                              os.path.join(base, "_build.json")], 300)
    wi = {}
    try:
        be = json.load(open(os.path.join(base, "_build.json"), encoding="utf-8"))[name]
        wi = {"weights_ok": be.get("weights_ok"), "n_weights_skipped": len(be.get("weights_skipped", [])),
              "weights_skipped": [s.split(":")[0] for s in be.get("weights_skipped", [])][:6]}
    except Exception:
        pass
    if rc != 0 or not os.path.exists(os.path.join(out_dir, name + ".h5")):
        return "build_fail", tail, wall, None, wi
    w_rc, w_tail, w_wall = sub_run([PY, FWD_WORKER, os.path.join(out_dir, name + ".h5"),
                                    os.path.join(base, "inputs.npz")], 300)
    wall = round(wall + w_wall, 1)
    if w_rc == 0 and w_tail.startswith("OK"):
        return "ok", "", wall, w_tail[2:], wi
    return "forward_fail", (w_tail or "")[-500:], wall, None, wi


# ---------------- 保意图度量 ----------------

def _p_path_of(src_text):
    m = re.search(r"open\('([^']+\.p)'", src_text)
    return m.group(1) if m else None


def _data_mutations(tree):
    """AST 收集 data 的显式变异：pop/setdefault/del/下标赋值（规则补丁即此形态；
    del/下标赋值为 1013 补齐——docstring 原本声明但未实现，280 件扩容下 LLM 常写
    `del data['x']` / `data['x']=v` 变体，漏判会把合法修复误记 contract_violation）。"""
    muts = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and isinstance(node.func.value, ast.Name) and node.func.value.id == "data" \
                and node.func.attr in ("pop", "setdefault"):
            muts.append((node.func.attr, ast.literal_eval(node.args[0])
                         if node.args and isinstance(node.args[0], ast.Constant) else "?"))
        elif isinstance(node, ast.Delete):  # del data['x'] / del data["x"]
            for t in node.targets:
                if isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) \
                        and t.value.id == "data":
                    try:
                        muts.append(("pop", ast.literal_eval(t.slice)))
                    except Exception:
                        muts.append(("pop", "?"))
        elif isinstance(node, ast.Assign):  # data['x'] = v（加键/改值均按 setdefault 语义入 nset）
            for t in node.targets:
                if isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) \
                        and t.value.id == "data":
                    try:
                        muts.append(("setdefault", ast.literal_eval(t.slice)))
                    except Exception:
                        muts.append(("setdefault", "?"))
    return muts


def cedar_preserved(orig_src, new_src):
    """(api_preserved, kwargs_removed, kwargs_added, trackable)"""
    def apis(txt):
        try:
            return {ast.unparse(n.func).lower().rsplit(".", 1)[-1]
                    for n in ast.walk(ast.parse(txt)) if isinstance(n, ast.Call)}
        except SyntaxError:
            return None
    oa, na = apis(orig_src), apis(new_src)
    api_ok = bool(oa and na and oa & na) if (oa and na) else False
    try:
        o_p, n_p = _p_path_of(orig_src), _p_path_of(new_src)
        if not (o_p and n_p):
            return api_ok, None, None, False
        okw = pickle.load(open(o_p, "rb"))
        nkw = pickle.load(open(n_p, "rb"))
        if not isinstance(okw, dict) or not isinstance(nkw, dict):
            return api_ok, None, None, False
        oset, nset = set(okw), set(nkw)
        try:  # 新脚本里的显式变异（B 臂 pop/setdefault、LLM 常见写法）
            ntree = ast.parse(new_src)
            for kind, key in _data_mutations(ntree):
                if key == "?":
                    continue
                if kind == "pop":
                    nset.discard(key)
                elif kind == "setdefault":
                    nset.add(key)
        except SyntaxError:
            pass
        return api_ok, sorted(oset - nset), sorted(nset - oset), True
    except Exception:
        return api_ok, None, None, False


def muffin_preserved(orig_json, new_json):
    """(layer_multiset_preserved, changed_params)"""
    o, n = json.loads(orig_json), json.loads(new_json)
    om = collections.Counter(v["type"] for v in o["model_structure"].values())
    nm = collections.Counter(v["type"] for v in n["model_structure"].values())
    changed = []
    for k, ov in o["model_structure"].items():
        nv = n["model_structure"].get(k, {})
        for pk, pv in ov.get("args", {}).items():
            qv = nv.get("args", {}).get(pk, "<missing>")
            if json.dumps(pv, sort_keys=True) != json.dumps(qv, sort_keys=True):
                changed.append({"node": k, "param": pk, "before": pv, "after": qv})
    return om == nm, changed


# ---------------- A/B/C 臂 ----------------

SYS_DELTA = ("You are a senior Keras model repair expert. You only return the fixed "
             "complete code. No natural language or explanation is allowed.")


def arm_a(item, log):
    """A：LLM 自由修（已发表基线口径：只看跑通）。"""
    if item["kind"] == "cedar":
        src = open(item["src"], encoding="utf-8").read()
        cur, err = src, item["err"]
        for att in range(1, 4):
            user = (f"The following Python script fails when executed. Fix it so it runs "
                    f"successfully. Return ONLY the fixed complete script.\n\nERROR:\n{err}"
                    f"\n\nSCRIPT:\n{cur}")
            t0 = time.time()
            try:
                out, usage, model = call_llm(SYS_DELTA, user, max_tokens=1500)
            except Exception as e:
                log.update({"status": "llm_error", "err": str(e)[:200]}); return
            llm_s = round(time.time() - t0, 1)
            cand = strip_code_fence(out)
            dst = os.path.join(TA, "out_a", item["id"].replace("|", "_") + f"_a{att}.py")
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            open(dst, "w", encoding="utf-8").write(cand)
            status, tail, wall = replay_cedar(dst)
            log.setdefault("attempts", []).append(
                {"att": att, "llm_s": llm_s, "replay_s": wall, "status": status})
            if status == "ok":
                api_ok, rm, ad, trk = cedar_preserved(src, cand)
                log.update({"status": "ok", "runs": True, "attempts_used": att,
                            "api_preserved": api_ok, "kwargs_removed": rm, "kwargs_added": ad,
                            "kwargs_trackable": trk,
                            "preserved": bool(api_ok and trk and not ad and (rm == [] or rm == ["time_major"])),
                            "diff_lines": sum(1 for a, b in zip(src.splitlines(), cand.splitlines()) if a != b)
                                          + abs(len(src.splitlines()) - len(cand.splitlines())),
                            "llm_model": model})
                return
            err = tail
        log.update({"status": "still_invalid", "runs": False, "attempts_used": 3})
    else:  # muffin
        if item["resource"]:
            log.update({"status": "excluded_resource", "runs": None, "preserved": None}); return
        orig = open(item["json_path"], encoding="utf-8").read()
        cur, err = orig, item["err"]
        for att in range(1, 4):
            user = (f"The following JSON model spec fails when built and executed in Keras 3. "
                    f"Fix the JSON so the model builds and runs. Return ONLY the fixed JSON.\n\n"
                    f"ERROR:\n{err}\n\nJSON:\n{cur}")
            t0 = time.time()
            try:
                out, usage, model = call_llm(SYS_DELTA, user, max_tokens=12000, timeout=600)
            except Exception as e:
                log.update({"status": "llm_error", "err": str(e)[:200]}); return
            llm_s = round(time.time() - t0, 1)
            cand = strip_code_fence(out)
            try:
                json.loads(cand)
            except Exception:
                log.setdefault("attempts", []).append({"att": att, "llm_s": llm_s, "status": "json_parse_fail"})
                err = "Your previous output was not valid JSON. Return ONLY the JSON object."
                continue
            status, tail, wall, shp, wi = muffin_stage(item["name"], cand, "A", att)
            log.setdefault("attempts", []).append(
                {"att": att, "llm_s": llm_s, "run_s": wall, "status": status})
            if status == "ok":
                lm, changed = muffin_preserved(orig, cand)
                log.update({"status": "ok", "runs": True, "attempts_used": att,
                            "layer_multiset_preserved": lm, "changed_params": changed,
                            "preserved": lm, "out_shape": shp, "llm_model": model,
                            **wi})
                return
            err = tail
        log.update({"status": "still_invalid", "runs": False, "attempts_used": 3})


def arm_b(item, log):
    """B：纯规则零 AI。cedar=应用器；muffin=报错定位层+kernel/stride 钳制探针。"""
    if item["kind"] == "cedar":
        src = open(item["src"], encoding="utf-8").read()
        rules, not_auto = AP.classify(item["api"], item["src"], item["err"])
        if not rules:
            log.update({"status": "not_auto", "runs": False, "reason": not_auto})
            return
        dst, err = AP.make_repaired(item["api"], item["base"], rules)
        if not dst:
            log.update({"status": "patch_fail", "err": err}); return
        status, tail, wall = replay_cedar(dst)
        api_ok, rm, ad, trk = cedar_preserved(src, open(dst, encoding="utf-8").read())
        log.update({"status": "ok" if status == "ok" else "still_invalid", "runs": status == "ok",
                    "rules": rules, "replay_s": wall, "api_preserved": api_ok,
                    "kwargs_removed": rm, "kwargs_added": ad, "kwargs_trackable": trk,
                    "preserved": bool(api_ok and trk and not ad and (rm == [] or rm == ["time_major"]))})
    else:
        if item["resource"]:
            log.update({"status": "excluded_resource", "runs": None, "preserved": None}); return
        orig = open(item["json_path"], encoding="utf-8").read()
        cand = muffin_rule_clamp(orig, item["err"])
        if cand is None:
            log.update({"status": "rule_no_cover", "runs": False,
                        "reason": "no clamp candidate (channel-mismatch family has no rule)"})
            return
        status, tail, wall, shp, wi = muffin_stage(item["name"], cand, "B", 1)
        lm, changed = muffin_preserved(orig, cand)
        log.update({"status": "ok" if status == "ok" else "still_invalid", "runs": status == "ok",
                    "preserved": lm and status == "ok", "layer_multiset_preserved": lm,
                    "changed_params": changed, "replay_s": wall, "out_shape": shp,
                    "fail_tail": "" if status == "ok" else tail[-300:], **wi})


def muffin_rule_clamp(orig_text, err):
    """确定性钳制：报错节点名定位层 → kernel/stride 钳制候选（固定顺序枚举，≤6 个）。
    只覆盖 kernel>spatial 族；通道错配族返回 None（无规则=诚实不覆盖）。"""
    d = json.loads(orig_text)
    net = d["model_structure"]
    # 从报错文本找层名（节点名形如 09_locally_connected2D_normal_1）
    m = re.search(r"(\d{2})_[a-z][a-z0-9_]*", err.lower())
    target_ids = []
    if m:
        pref = m.group(1)
        target_ids = [k for k, v in net.items()
                      if str(v.get("args", {}).get("name", "")).startswith(pref)]
    if not target_ids:  # 兜底：所有带 kernel_size 的 conv 族层
        target_ids = [k for k, v in net.items() if "kernel_size" in str(v.get("args", {})).lower()
                      or "kernel_size" in v.get("args", {})]
    if not target_ids:
        return None
    def in_spatial(node_id):
        node = net[node_id]
        for pid in node.get("pre_layers", []):
            shp = net.get(str(pid), {}).get("output_shape")
            if shp:
                return [s for s in shp[1:] if s][:2]
        return None
    cands = []
    for tid in target_ids:
        args = net[tid].get("args", {})
        ks = args.get("kernel_size")
        st = args.get("strides")
        if not isinstance(ks, list):
            continue
        sp = in_spatial(tid) or [64, 64]
        clamped = [min(k, s) for k, s in zip(ks, sp)]
        variants = []
        if clamped != ks:  # 仅 kernel 真超空间才钳（通道错配族不属本规则）
            variants.append({"kernel_size": clamped})
            if isinstance(st, list) and any(s > 1 for s in st):
                variants.append({"kernel_size": clamped, "strides": [1 for _ in st]})
        for v in variants:
            nd = copy.deepcopy(d)
            nd["model_structure"][tid]["args"].update(v)
            cands.append(json.dumps(nd, ensure_ascii=False, indent=1))
        if cands:
            break
    return cands[0] if cands else None


def arm_c(item, log):
    """C：规则先吃机械类；残渣=契约内 LLM（验证非 AI：跑通+保意图不过即拒）。"""
    if item["kind"] == "cedar":
        src = open(item["src"], encoding="utf-8").read()
        rules, not_auto = AP.classify(item["api"], item["src"], item["err"])
        if rules:  # 机械类：规则直接吃（同 B，但契约验证）
            dst, err = AP.make_repaired(item["api"], item["base"], rules)
            status, tail, wall = replay_cedar(dst)
            api_ok, rm, ad, trk = cedar_preserved(src, open(dst, encoding="utf-8").read())
            pres = bool(api_ok and trk and not ad and (rm == [] or rm == ["time_major"]))
            log.update({"status": "ok" if (status == "ok" and pres) else
                              ("contract_violation" if status == "ok" else "still_invalid"),
                        "runs": status == "ok", "rules": rules, "preserved": pres,
                        "api_preserved": api_ok, "kwargs_removed": rm, "kwargs_added": ad})
            return
        if not_auto and "reject_as_repair" in not_auto:
            log.update({"status": "reject_as_repair", "runs": False, "preserved": None,
                        "reason": "contract refuses: K3 rejection is legitimate (bounds)"})
            return
        # 残渣：time_major=True → 契约内 LLM
        sys_c = (SYS_DELTA + " You are repairing under a strict contract.")
        for att in range(1, 4):
            user = (f"Fix the failing Python script under this CONTRACT:\n"
                    f"1. The tested API call must remain exactly: {item['api']}(**data).\n"
                    f"2. You may only remove the argument implicated by the error; "
                    f"do not add new arguments, do not change the test's purpose.\n"
                    f"3. If the removed argument changed runtime layout semantics "
                    f"(e.g. time_major=True), remove it and add ONE comment line "
                    f"documenting the layout implication for downstream users.\n"
                    f"4. Return ONLY the fixed complete script.\n\nERROR:\n{item['err']}"
                    f"\n\nSCRIPT:\n{src}")
            t0 = time.time()
            try:
                out, usage, model = call_llm(sys_c, user, max_tokens=1500)
            except Exception as e:
                log.update({"status": "llm_error", "err": str(e)[:200]}); return
            llm_s = round(time.time() - t0, 1)
            cand = strip_code_fence(out)
            dst = os.path.join(TA, "out_c", item["id"].replace("|", "_") + f"_a{att}.py")
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            open(dst, "w", encoding="utf-8").write(cand)
            status, tail, wall = replay_cedar(dst)
            api_ok, rm, ad, trk = cedar_preserved(src, cand)
            pres = bool(api_ok and trk and not ad and rm == ["time_major"])
            log.setdefault("attempts", []).append(
                {"att": att, "llm_s": llm_s, "replay_s": wall, "status": status, "preserved": pres})
            if status == "ok" and pres:
                log.update({"status": "ok", "runs": True, "preserved": True,
                            "via": "llm_contract", "attempts_used": att,
                            "layout_caveat": True, "llm_model": model})
                return
            if status == "ok" and not pres:
                log["contract_violation_seen"] = True
            src_err_feedback = tail
            item["err"] = item["err"]  # 原始错误保留
            user_fb = user + f"\n\nPREVIOUS ATTEMPT FAILED:\n{src_err_feedback[:500]}"
            # 简化：下一轮沿用原 user（错误反馈已入 attempts 记录）
        log.update({"status": "refused_after_attempts", "runs": False, "preserved": False})
    else:
        if item["resource"]:
            log.update({"status": "excluded_resource", "runs": None, "preserved": None}); return
        orig = open(item["json_path"], encoding="utf-8").read()
        cand = muffin_rule_clamp(orig, item["err"])
        if cand is not None:  # 机械类规则先吃
            status, tail, wall, shp, wi = muffin_stage(item["name"], cand, "C", 1)
            lm, changed = muffin_preserved(orig, cand)
            log.update({"status": "ok" if (status == "ok" and lm) else "still_invalid",
                        "runs": status == "ok", "via": "rule",
                        "preserved": lm and status == "ok",
                        "layer_multiset_preserved": lm, "changed_params": changed,
                        "out_shape": shp, "fail_tail": "" if status == "ok" else tail[-300:], **wi})
            return
        # 残渣：通道错配族 → 契约内 LLM
        sys_c = (SYS_DELTA + " You are repairing under a strict contract.")
        for att in range(1, 4):
            user = (f"Fix the JSON model spec under this CONTRACT:\n"
                    f"1. The sequence of layer types must stay EXACTLY the same "
                    f"(same layers, same order; no layer added/removed/retyped).\n"
                    f"2. Only adjust the minimal parameters implicated by the error "
                    f"(e.g. channel counts, kernel sizes) to restore consistency.\n"
                    f"3. Return ONLY the fixed JSON.\n\nERROR:\n{item['err']}\n\nJSON:\n{orig}")
            t0 = time.time()
            try:
                out, usage, model = call_llm(sys_c, user, max_tokens=12000, timeout=600)
            except Exception as e:
                log.update({"status": "llm_error", "err": str(e)[:200]}); return
            llm_s = round(time.time() - t0, 1)
            cand = strip_code_fence(out)
            try:
                json.loads(cand)
            except Exception:
                log.setdefault("attempts", []).append({"att": att, "llm_s": llm_s,
                                                       "status": "json_parse_fail"})
                continue
            status, tail, wall, shp, wi = muffin_stage(item["name"], cand, "C", att + 1)
            lm, changed = muffin_preserved(orig, cand)
            pres = lm and status == "ok"
            log.setdefault("attempts", []).append(
                {"att": att, "llm_s": llm_s, "run_s": wall, "status": status, "preserved": pres})
            if pres:
                log.update({"status": "ok", "runs": True, "preserved": True, "via": "llm_contract",
                            "changed_params": changed, "attempts_used": att,
                            "out_shape": shp, "llm_model": model, **wi})
                return
        log.update({"status": "refused_after_attempts", "runs": False, "preserved": False})


ARMS = {"A": arm_a, "B": arm_b, "C": arm_c}


def main(only_arm=None, only_id=None):
    results = {"meta": {"started": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "llm_endpoint": "cc-switch 127.0.0.1:15721 (upstream glm-5.3)"},
               "records": {}}
    if os.path.exists(RESULTS):
        results = json.load(open(RESULTS, encoding="utf-8"))
    items = load_items()
    print(f"items: {len(items)} (cedar {sum(1 for i in items if i['kind']=='cedar')}, "
          f"muffin {sum(1 for i in items if i['kind']=='muffin')})", flush=True)
    for arm in (["A", "B", "C"] if not only_arm else [only_arm]):
        for item in items:
            if only_id and only_id not in item["id"]:
                continue
            key = f"{arm}|{item['id']}"
            if key in results["records"] and results["records"][key].get("status"):
                continue
            log = {"arm": arm, "kind": item["kind"], "api_or_name":
                   item.get("api") or item.get("name"), "t_start": time.strftime("%H:%M:%S")}
            t0 = time.time()
            try:
                ARMS[arm](item, log)
            except Exception as e:
                import traceback
                log.update({"status": "harness_error", "err": f"{type(e).__name__}: {e}"[:300],
                            "tb": traceback.format_exc()[-500:]})
            log["wall_s"] = round(time.time() - t0, 1)
            results["records"][key] = log
            save_json_atomic(RESULTS, results)
            print(f"[{key}] {log.get('status')} runs={log.get('runs')} "
                  f"preserved={log.get('preserved')} ({log['wall_s']}s)", flush=True)
    # 汇总
    print("\n===== SUMMARY =====", flush=True)
    for arm in ["A", "B", "C"]:
        recs = [r for k, r in results["records"].items() if k.startswith(arm + "|")]
        n = len(recs)
        runs = sum(1 for r in recs if r.get("runs"))
        pres = sum(1 for r in recs if r.get("preserved"))
        deltax = runs  # 已发表基线口径
        print(f"{arm}: n={n} runs={deltax} ({deltax/max(n,1)*100:.0f}%) "
              f"preserved={pres} ({pres/max(n,1)*100:.0f}%) "
              f"[{'/'.join(sorted(set(str(r.get('status')) for r in recs)))}]", flush=True)


if __name__ == "__main__":
    main(*(sys.argv[1:2] or [None]), *(sys.argv[2:3] or [None]))
