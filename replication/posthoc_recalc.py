# -*- coding: utf-8 -*-
r"""三臂实验 post-hoc 重算（1013）：修 cedar preserved 判据的两处过严/跟不住。

背景（TOOLS §23 冒烟期 bug ③）：
1. pool_size 加回白名单——LLM/B 观则补 pool_size=(2,2) 是 TF2.1 旧默认的精确恢复
   （源端实证：py37-venv-tf21 introspect → AveragePooling2D pool_size 默认 (2,2)），
   原判据 `not ad` 把它误报为 kwargs_added。
2. 字典推导式追踪——LLM 数据流重写（path 入变量 + {k:v for k,v in data.items()
   if k in valid_params}）让 _p_path_of 正则与 _data_mutations 全跟不住（trk=False）。
   34a32839 实证：有效 diff = {time_major=False(=默认), implementation=1(性能提示，
   K3 **kwargs 吸收)}，均无害，应判 preserved。

判据 v2：
  preserved_v2 = api_ok
              ∧ effective_removed ⊆ {time_major, implementation}
              ∧ effective_added ⊆ {pool_size} 且值 == (2,2)（TF2.1 默认，字面量可验）
              ∧ 不存在对"原本就有键"的值改写（下标赋值/update/setdefault 于已存在键）
              —— 第三条抓边界值钳制假成功（00d3977e pool_size (59,0)→(59,1)、
              a1b8a08b filters 0→1：K3 校验收紧族，B/C 拒修，A 钳值过 oracle）
空文件候选（88c9a88f/ee630edc）→ verdict=empty_response_artifact，不算 preserved。

只读 threearm_results.json + 候选脚本，输出独立 threearm_posthoc.json（不碰运行中的结果档）。
"""
import os, re, sys, json, ast, pickle, collections

TA = r".\threearm"
RESULTS = os.path.join(TA, "threearm_results.json")
OUT = os.path.join(TA, "threearm_posthoc.json")
CEDAR_CORPUS = r".\tools\cedar_corpus\generated_input\args\tensorflow\2.1.0"
B_REPAIRED = r".\tools\cedar_corpus\repaired"

RM_OK = {"time_major", "implementation"}
ADD_OK_KEY = "pool_size"
ADD_OK_VAL = (2, 2)

# K3 签名（一次 import，进程内缓存；与 harness 的 TF 子进程并行无冲突）
def k3_params(api):
    import keras.layers as L
    import inspect
    cls = {"tf.keras.layers.LSTM": L.LSTM, "tf.keras.layers.gru": L.GRU,
           "tf.keras.layers.AveragePooling2D": L.AveragePooling2D,
           "tf.keras.layers.SeparableConv2D": L.SeparableConv2D}[api]
    return set(inspect.signature(cls.__init__).parameters)


def find_p_path(src):
    """任意字符串字面量里的 .p 路径（含赋值给变量的形态），返回 (路径, 绑定变量名|None)。"""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        m = re.search(r"'([^']+\.p)'", src)
        return (m.group(1) if m else None, None)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.endswith(".p"):
            return node.value, None
    return None, None


def effective_kwargs(src, api):
    """扩展追踪：pickle 键集 ∪/差 AST 可见变异（pop/setdefault/下标赋值/update/
    {**data,...} 合并/{k:v for ... if k in valid_params} 过滤）。返回 (nset, added_values, notes)。"""
    p, _ = find_p_path(src)
    if not p or not os.path.exists(p):
        return None, {}, ["untracked_path"]
    kw = pickle.load(open(p, "rb"))
    if not isinstance(kw, dict):
        return None, {}, ["pickle_not_dict"]
    nset = set(kw)
    added_values = {}
    value_writes = {}  # 对已存在键的值改写（键 → 赋值字面量或 '<expr>'）
    notes = []
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return nset, added_values, ["syntax_error"]

    params = k3_params(api)

    class V(ast.NodeVisitor):
        def _write_key(self, key, val_node):
            """向 data 写一键：原有键→记值改写；新键→记新增。"""
            lit = "<expr>"
            try:
                lit = ast.literal_eval(val_node)
            except Exception:
                pass
            if key in kw:
                value_writes[key] = str(lit)
            else:
                added_values[key] = lit

        def visit_Call(self, node):
            f = node.func
            if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "data":
                if f.attr in ("pop", "setdefault") and node.args:
                    a = node.args[0]
                    if isinstance(a, ast.Constant):
                        if f.attr == "pop":
                            nset.discard(a.value)
                        elif a.value in kw and len(node.args) > 1:
                            self._write_key(a.value, node.args[1])
                        else:
                            nset.add(a.value)
                            if len(node.args) > 1:
                                try:
                                    added_values[a.value] = ast.literal_eval(node.args[1])
                                except Exception:
                                    added_values[a.value] = "<nonliteral>"
                elif f.attr == "update":
                    for a in node.args:
                        if isinstance(a, ast.Dict):
                            for k, v in zip(a.keys, a.values):
                                if isinstance(k, ast.Constant):
                                    nset.add(k.value)
                                    self._write_key(k.value, v)
            self.generic_visit(node)

        def visit_Assign(self, node):
            # data['k'] = v
            if (len(node.targets) == 1 and isinstance(node.targets[0], ast.Subscript)
                    and isinstance(node.targets[0].value, ast.Name)
                    and node.targets[0].value.id == "data"):
                sl = node.targets[0].slice
                if isinstance(sl, ast.Constant):
                    nset.add(sl.value)
                    self._write_key(sl.value, node.value)
            # data = {**data, 'k': v} / data = dict(data, k=v)
            if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "data":
                if isinstance(node.value, ast.Dict):
                    has_star_data = any(isinstance(k, ast.Starred) for k in node.value.keys)
                    for k, v in zip(node.value.keys, node.value.values):
                        if isinstance(k, ast.Constant):
                            nset.add(k.value)
                            self._write_key(k.value, v)
                    if not has_star_data:
                        notes.append("dict_reassign_no_spread")
                elif isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) \
                        and node.value.func.id == "dict":
                    for kw_ in node.value.keywords:
                        nset.add(kw_.arg)
                        self._write_key(kw_.arg, kw_.value)
                elif isinstance(node.value, ast.DictComp):
                    # data = {k: v for k, v in data.items() if k in valid_params}
                    src_iter = node.value.generators[0].iter if node.value.generators else None
                    is_data_items = (isinstance(src_iter, ast.Call) and isinstance(src_iter.func, ast.Attribute)
                                     and src_iter.func.attr == "items"
                                     and isinstance(src_iter.func.value, ast.Name)
                                     and src_iter.func.value.id == "data")
                    if is_data_items:
                        ifs = node.value.generators[0].ifs
                        cond_txt = ast.unparse(ifs[0]) if ifs else ""
                        m = re.match(r"(\w+) in (\w+)$", cond_txt)
                        if m:  # k in valid_params → 用 K3 真签名求交
                            nset.intersection_update(params)
                            notes.append(f"dictcomp_filter_vs_k3_sig({cond_txt})")
                        else:
                            notes.append(f"dictcomp_filter_unresolved({cond_txt})")
            self.generic_visit(node)
    V().visit(tree)
    return nset, added_values, value_writes, notes


def apis_of(txt):
    try:
        return {ast.unparse(n.func).lower().rsplit(".", 1)[-1]
                for n in ast.walk(ast.parse(txt)) if isinstance(n, ast.Call)}
    except SyntaxError:
        return None


def candidate_path(rec, key):
    arm, kind, _api_short, id8 = key.split("|")
    api = rec.get("api_or_name")  # 完整名 tf.keras.layers.gru（盘上大小写不敏感）
    if kind != "cedar":
        return None
    if arm == "B":
        d = os.path.join(CEDAR_CORPUS, api)
        if os.path.isdir(d):
            for f in os.listdir(d):
                if f.startswith(id8) and f.endswith(".py"):
                    return os.path.join(B_REPAIRED, api, f)
        return None
    att = rec.get("attempts_used") or 1
    name = f"cedar_{api.split('.')[-1]}_{id8}_a{att}.py"
    p = os.path.join(TA, f"out_{arm.lower()}", name)
    if os.path.exists(p):
        return p
    if arm == "C":  # 规则先吃的案例：候选=applier 产物，不在 out_c
        d = os.path.join(CEDAR_CORPUS, api)
        if os.path.isdir(d):
            for f in os.listdir(d):
                if f.startswith(id8) and f.endswith(".py"):
                    rp = os.path.join(B_REPAIRED, api, f)
                    if os.path.exists(rp):
                        return rp
    return None


def main():
    d = json.load(open(RESULTS, encoding="utf-8"))
    recs = d["records"]
    out = {"meta": {"generated": "posthoc v2 判据", "rm_whitelist": sorted(RM_OK),
                    "add_whitelist": {ADD_OK_KEY: list(ADD_OK_VAL)},
                    "tf21_default_evidence": "py37-venv-tf21 inspect: AveragePooling2D pool_size=(2,2)"},
           "records": {}, "summary": {}}
    for key, rec in sorted(recs.items()):
        if not key.startswith(("A|cedar", "B|cedar", "C|cedar")):
            continue
        if rec.get("status") not in ("ok", "contract_violation"):
            continue  # not_auto/reject/llm_error 等无修复产物，不参与重算
        api = rec.get("api_or_name")
        cand = candidate_path(rec, key)
        if not cand or not os.path.exists(cand):
            out["records"][key] = {"preserved_v2": rec.get("preserved"), "note": "no_candidate_file"}
            continue
        new_src = open(cand, encoding="utf-8").read()
        orig_p = None
        d0 = os.path.join(CEDAR_CORPUS, api)
        id8 = key.split("|")[3]
        for f in os.listdir(d0):
            if f.startswith(id8) and f.endswith(".py"):
                orig_p = os.path.join(d0, f)
                break
        orig_src = open(orig_p, encoding="utf-8").read() if orig_p else ""

        if new_src.strip() == "":
            out["records"][key] = {"preserved_v2": False, "verdict": "empty_response_artifact",
                                   "note": "0-byte candidate; rc-only oracle counted it success"}
            continue
        oa, na = apis_of(orig_src), apis_of(new_src)
        api_ok = bool(oa and na and oa & na)
        op, _ = find_p_path(orig_src)
        oset = set(pickle.load(open(op, "rb"))) if op and os.path.exists(op) else None
        nset, added_values, value_writes, notes = effective_kwargs(new_src, api)
        if oset is None or nset is None:
            out["records"][key] = {"preserved_v2": rec.get("preserved"),
                                   "note": "untrackable:" + ";".join(notes)}
            continue
        rm = sorted(oset - nset)
        ad = sorted(nset - oset)
        add_ok = all(k == ADD_OK_KEY and added_values.get(k) == ADD_OK_VAL for k in ad) if ad else True
        pres_v2 = bool(api_ok and set(rm) <= RM_OK and add_ok and not value_writes)
        r = {"preserved_v2": pres_v2, "api_ok": api_ok, "rm": rm, "ad": ad,
             "ad_values": {k: str(v) for k, v in added_values.items() if k in ad},
             "value_writes": value_writes,
             "prev_preserved": rec.get("preserved"), "notes": notes}
        if value_writes:
            r["verdict"] = "boundary_value_mutated"
            r["note"] = "对已存在键的值改写：边界探测被钳值通过（K3 校验收紧族，B/C 拒修）"
        elif notes:
            r["verdict"] = "rewritten_dataflow_tracked"
        out["records"][key] = r

    # 汇总（按臂；runs 沿用原记录，preserved 用 v2）
    for arm in "ABC":
        rs = {k: v for k, v in recs.items() if k.startswith(arm + "|")}
        cedar = {k: v for k, v in rs.items() if "|cedar|" in k}
        mf = {k: v for k, v in rs.items() if "|muffin|" in k}
        runs = sum(1 for v in rs.values() if v.get("runs"))
        pres_old = sum(1 for v in rs.values() if v.get("preserved"))
        pres_new = 0
        empty_art = 0
        for k, v in rs.items():
            if k in out["records"] and "preserved_v2" in out["records"][k]:
                pv = out["records"][k]["preserved_v2"]
                if out["records"][k].get("verdict") == "empty_response_artifact":
                    empty_art += 1
            else:
                pv = v.get("preserved")
            pres_new += 1 if pv else 0
        out["summary"][arm] = {
            "n": len(rs), "runs": runs, "preserved_v1": pres_old, "preserved_v2": pres_new,
            "empty_artifacts": empty_art,
            "cedar": {"n": len(cedar), "runs": sum(1 for v in cedar.values() if v.get("runs"))},
            "muffin": {"n": len(mf), "runs": sum(1 for v in mf.values() if v.get("runs"))},
        }
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(out["summary"], ensure_ascii=False, indent=1))
    print("\n== 判据变化明细（v1≠v2）==")
    for k, v in out["records"].items():
        if v.get("prev_preserved") != v.get("preserved_v2"):
            print(f"{k}: v1={v.get('prev_preserved')} -> v2={v.get('preserved_v2')} rm={v.get('rm')} ad={v.get('ad')} {v.get('note') or v.get('verdict') or ''}")


if __name__ == "__main__":
    main()
