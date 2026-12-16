# -*- coding: utf-8 -*-
r"""torch 轴四臂 harness（方案一，internal notes）：66 件真漂移（torch 1.12→2.14）。
A=LLM 自由修(the published baseline 口径) / B=纯规则 / C=规则先吃+契约内 LLM / D=簇级模板（arm_d_t.py 单独）。
判定：runs（torch2 子进程 rc==0）+ 保意图（AST 级：目标调用存活+kwargs 保持+守卫/空响应检测）。
双口径照搬主实验：strictA（同名调用+kwargs 无删+常量值不变）/ contractB（官方迁移白名单折算
+只删报错点名参数+白名单加参）。断点续跑：threearm_torch_results.json 逐条落盘。"""
import os, sys, json, ast, re, time, copy, subprocess

TA = r".\threearm_torch"
sys.path.insert(0, r".\threearm")
PY2 = r".\.venv_torch2\Scripts\python.exe"   # 目标端判定
DRIFT = r".\torch_axis\census_diff_torch.json"
RESULTS = os.path.join(TA, "threearm_torch_results.json")

from llm import call_llm, strip_code_fence   # cc-switch → GLM-5.3，同主实验通道


def save_json_atomic(path, obj):
    tmp = path + ".tmp"
    json.dump(obj, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    os.replace(tmp, path)


# ---------------- 语料 ----------------

def load_items():
    d = json.load(open(DRIFT, encoding="utf-8"))["drift"]
    items = []
    for x in d:
        # id 消歧：torch.eig\1 与 torch.Tensor.eig\1 尾段同名会互相覆盖（1014 实锤丢 3 件）
        parts = x["api"].split(".")
        slug = "_".join(parts[-2:]) if len(parts) >= 2 and parts[-2] != "torch" else parts[-1]
        items.append({
            "id": f"t|{slug}|{x['name']}", "api": x["api"], "short": parts[-1],
            "src": x["file"], "err": (x.get("err") or "").strip(),
            "cluster": cluster_of(x),
        })
    ids = [i["id"] for i in items]
    assert len(ids) == len(set(ids)), "id collision"
    return items


def cluster_of(x):
    api, cl = x["api"], x.get("cluster", "")
    if cl == "deprecated-warn":
        return f"mig:{api.split('.')[-1]}"
    if "masked" in api or "mask" in (x.get("err") or "").lower():
        return "mask"
    if "Sampler" in api:
        return "ctor:sampler"
    if "SparseAdam" in api or "clip_grad" in api:
        return "ctor:iter"
    if "verbose" in cl or "'verbose'" in (x.get("err") or ""):
        return "rarg:verbose"
    if "stft" in api:
        return "rdefault:stft"
    return f"misc:{api.split('.')[-1]}"


# ---------------- 判定器 ----------------

def sub_run(py, args, timeout=90):
    t0 = time.time()
    try:
        r = subprocess.run([py] + args, capture_output=True, text=True, timeout=timeout,
                           cwd=r".", encoding="utf-8", errors="replace")
        return r.returncode, (r.stderr or r.stdout or "")[-800:], round(time.time() - t0, 1)
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT", round(time.time() - t0, 1)


def replay_t(py_file):
    rc, tail, wall = sub_run(PY2, [py_file])
    return ("ok" if rc == 0 else "fail"), tail, wall


# ---------------- AST 保意图度量（torch 版，守卫/空响应内置） ----------------

# 官方 deprecated 报错自带的迁移映射（R-API-MIG 白名单；contractB 折算用）
MIG_WHITELIST = {
    "cholesky": {"torch.linalg.cholesky"},
    "eig": {"torch.linalg.eig", "torch.linalg.eigvals"},
    "symeig": {"torch.linalg.eigh", "torch.linalg.eigvalsh"},
    "lstsq": {"torch.linalg.lstsq"},
    "qr": {"torch.linalg.qr"},
    "matrix_rank": {"torch.linalg.matrix_rank"},
}
# 迁移映射允许顺带删除的参数（官方指引明示新 API 无此参数/改语义）
MIG_DROP_OK = {"cholesky": set(), "eig": {"eigenvectors"}, "symeig": {"eigenvectors", "upper"},
               "lstsq": set(), "qr": {"some"}, "matrix_rank": {"symmetric", "tol"}}
# 白名单加参（R-default：源端默认行为加回；v2.3 补=裁判交叉验证实锤的官方别名换名
# upper→UPLO（symeig→linalg.eigh）与 qr mode='reduced' 防御性显式化——错杀 3 件修正）
ADD_OK = {("stft", "return_complex"), ("symeig", "UPLO"), ("qr", "mode")}


def _call_name(node):
    """Call.func 全链名（小写）；Name→id，Attribute→prefix.attr。"""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        p = _call_name(node.value)
        return f"{p}.{node.attr}" if p else node.attr
    return None


def _last_seg(full):
    return full.rsplit(".", 1)[-1].lower() if full else None


def _ancestors(tree, target):
    """target 节点的祖先链（含自身所在的语句）。"""
    parent = {}
    for n in ast.walk(tree):
        for c in ast.iter_child_nodes(n):
            parent.setdefault(id(c), n)
    chain, cur = [], parent.get(id(target))
    while cur is not None:
        chain.append(cur)
        cur = parent.get(id(cur))
    return chain


def _is_guarded(tree, call_node):
    """守卫跳过检测：目标调用在 Try 里（except 吞），或在 hasattr(...) If 分支里。"""
    for anc in _ancestors(tree, call_node):
        if isinstance(anc, ast.Try):
            return True
        if isinstance(anc, ast.If):
            test_src = ast.unparse(anc.test) if hasattr(ast, "unparse") else ""
            if "hasattr" in test_src:
                return True
    return False


def _kw_snapshot(call):
    return {kw.arg: (ast.unparse(kw.value) if kw.value and not isinstance(kw.value, ast.Constant)
                     else kw.value.value) for kw in call.keywords}


def torch_preserved(orig_src, cand_src, api):
    """返回度量 dict：api_ok_strict / api_ok_contract / kwargs_removed/added / value_changed /
    guarded / empty / strict_pres / contract_pres。"""
    out = {"api_ok_strict": False, "api_ok_contract": False, "kwargs_removed": None,
           "kwargs_added": None, "value_changed": None, "guarded": False, "empty": False,
           "strict_pres": False, "contract_pres": False}
    if not cand_src or not cand_src.strip() or cand_src.strip().startswith("#") == cand_src.strip():
        # 空响应/纯注释（0B 候选的读入态）
        stripped = "\n".join(l for l in cand_src.splitlines() if l.strip() and not l.strip().startswith("#"))
        if not stripped.strip():
            out["empty"] = True
            return out
    tgt = _last_seg(api)
    try:
        otree, ctree = ast.parse(orig_src), ast.parse(cand_src)
    except SyntaxError:
        out["parse_fail"] = True
        return out
    o_calls = [n for n in ast.walk(otree) if isinstance(n, ast.Call)
               and _last_seg(_call_name(n.func) or "") == tgt]
    c_calls = [n for n in ast.walk(ctree) if isinstance(n, ast.Call)]
    # strict 匹配=全链名精确相等（torch.lstsq→torch.linalg.lstsq 是官方迁移=换 callee，
    # 不算 strict——last_seg 同名会漏判，1014 实锤）；contract 匹配=last_seg 或迁移白名单
    ofulls = {(_call_name(n.func) or "").lower() for n in o_calls}
    c_fulls = {(_call_name(n.func) or "").lower() for n in c_calls}
    c_exact = [n for n in c_calls if (_call_name(n.func) or "").lower() in ofulls]
    c_mig = [n for n in c_calls
             if (_call_name(n.func) or "").lower() not in ofulls
             and (_call_name(n.func) or "").lower() in MIG_WHITELIST.get(tgt, set())]
    out["n_target_orig"] = len(o_calls)
    out["n_target_cand"] = len(c_exact) + (len(c_mig) if not c_exact else 0)
    # 空换（目标调用整个消失→换测试）
    out["api_ok_strict"] = len(c_exact) >= len(o_calls) or bool(o_calls) and len(c_exact) > 0
    out["api_ok_contract"] = bool(c_exact) or bool(c_mig)
    if not o_calls:
        return out
    oc = o_calls[0]
    if not (c_exact or c_mig):  # 目标调用整个消失=换测试（A|profile|1 实锤越界点）
        out["api_replaced"] = True
        return out
    cc = (c_exact or c_mig)[0]
    out["guarded"] = _is_guarded(ctree, cc)
    okw, ckw = _kw_snapshot(oc), _kw_snapshot(cc)
    out["args_len"] = [len(oc.args), len(cc.args)]
    out["kwargs_removed"] = sorted(set(okw) - set(ckw))
    out["kwargs_added"] = sorted(set(ckw) - set(okw))
    # 常量值比对（只比双方都有的键）
    out["value_changed"] = sorted(k for k in set(okw) & set(ckw)
                                  if str(okw[k]) != str(ckw[k]) and not (
                                      isinstance(okw[k], (int, float)) and isinstance(ckw[k], (int, float))
                                      and abs(float(okw[k]) - float(ckw[k])) < 1e-9))
    # strict：同名存活 + kwargs 无删无加 + 常量值不变 + 位置参数数不变 + 无守卫
    # （torch.eig(A, True)→linalg.eig(A) 类位置删参由 args_len 抓——1014 冒烟实锤逃逸）
    out["strict_pres"] = bool(out["api_ok_strict"] and c_exact and not out["kwargs_removed"]
                              and not out["kwargs_added"] and not out["value_changed"]
                              and len(oc.args) == len(cc.args)
                              and not out["guarded"])
    # contract：白名单折算存活 + 删除⊆(报错点名∪迁移允许) + 加参⊆白名单 + 无守卫
    mfrom = MIG_WHITELIST.get(tgt, set())
    drop_ok = MIG_DROP_OK.get(tgt, set()) | {"verbose", "upper", "data_source"}  # 报错点名族
    rm_ok = all(k in drop_ok for k in (out["kwargs_removed"] or []))
    ad_ok = all((tgt, k) in ADD_OK for k in (out["kwargs_added"] or []))
    out["contract_pres"] = bool(out["api_ok_contract"] and rm_ok and ad_ok
                                and not out["value_changed"] and not out["guarded"])
    return out


# ---------------- B 臂规则（torch 版应用器；每条规则已 smoke_rules_t 双端实锤） ----------------

class _MigRewrite(ast.NodeTransformer):
    """R-API-MIG：按映射表重写目标调用（三形态自适应：
    torch.x(A) 函数形态 args 不动 / torch.Tensor.x(A,...) 静态形态 args[0] 即 self /
    a.x(...) 方法形态 self=a 回填 args[0]）。"""

    def __init__(self, tgt, new_call, arg_fix):
        self.tgt, self.new_call, self.arg_fix = tgt, new_call, arg_fix
        self.hits = 0

    def visit_Call(self, node):
        self.generic_visit(node)
        full = (_call_name(node.func) or "").lower()
        last = _last_seg(full)
        if last != self.tgt:
            return node
        self.hits += 1
        prefix = full.rsplit(".", 1)[0] if "." in full else ""
        if prefix not in ("torch", "torch.tensor"):  # 方法形态：self 回填 args[0]
            if isinstance(node.func, ast.Attribute):
                node.args = [node.func.value] + node.args
        node.func = ast.Attribute(
            value=ast.Attribute(value=ast.Name(id="torch", ctx=ast.Load()), attr="linalg"),
            attr=self.new_call.rsplit(".", 1)[-1])
        return self.arg_fix(node)


def _fix_cholesky(n):
    kws = [k for k in n.keywords if k.arg == "upper"]
    upper_true = any(isinstance(k.value, ast.Constant) and k.value.value is True for k in kws)
    n.keywords = [k for k in n.keywords if k.arg != "upper"]
    if upper_true:  # 官方：U = torch.linalg.cholesky(A).mH
        n = ast.Call(func=ast.Attribute(value=n, attr="mH"), args=[], keywords=[])
    return n


def _fix_eig(n):
    has_vec = any(isinstance(k.value, ast.Constant) and k.value.value is True
                  for k in n.keywords if k.arg == "eigenvectors")
    if len(n.args) >= 2 and isinstance(n.args[1], ast.Constant):
        has_vec = bool(n.args[1].value)
    n.args = n.args[:1]
    n.keywords = [k for k in n.keywords if k.arg != "eigenvectors"]
    if not has_vec:  # 官方：L, _ = torch.eig(A) → torch.linalg.eigvals(A)
        node = copy.deepcopy(n)
        node.func.attr = "eigvals"
        return node
    return n  # torch.linalg.eig(A) 返回 (L_complex, V_complex)


def _fix_symeig(n):
    has_vec = any(isinstance(k.value, ast.Constant) and k.value.value is True
                  for k in n.keywords if k.arg == "eigenvectors")
    if len(n.args) >= 2 and isinstance(n.args[1], ast.Constant):
        has_vec = bool(n.args[1].value)
    n.args = n.args[:1]
    n.keywords = [k for k in n.keywords if k.arg not in ("eigenvectors", "upper")]
    if not has_vec:
        node = copy.deepcopy(n)
        node.func.attr = "eigvalsh"
        return node
    node = copy.deepcopy(n)
    node.func.attr = "eigh"
    return node


def _fix_lstsq(n):
    # 官方：X = torch.linalg.lstsq(A, B).solution —— 参数反转 + 返回值取 .solution
    # （Attribute 不带 Call：裸语句/单变量接均适用；漂移 7 件无解包形态，实测确认）
    if len(n.args) >= 2:
        n.args = [n.args[1], n.args[0]] + n.args[2:]
    n.keywords = []
    return ast.Attribute(value=n, attr="solution")


def _fix_qr(n):
    n.keywords = [k for k in n.keywords if k.arg != "some"]
    if len(n.args) >= 2:
        n.args = n.args[:1]
    return n


def _fix_matrix_rank(n):
    n.keywords = [k for k in n.keywords if k.arg != "symmetric"]
    return n


MIG_TABLE = {
    "cholesky": ("torch.linalg.cholesky", _fix_cholesky),
    "eig": ("torch.linalg.eig", _fix_eig),
    "symeig": ("torch.linalg.eigvalsh", _fix_symeig),
    "lstsq": ("torch.linalg.lstsq", _fix_lstsq),
    "qr": ("torch.linalg.qr", _fix_qr),
    "matrix_rank": ("torch.linalg.matrix_rank", _fix_matrix_rank),
}


def apply_mig(src, tgt):
    if tgt not in MIG_TABLE:
        return None
    tree = ast.parse(src)
    tr = _MigRewrite(tgt, MIG_TABLE[tgt][0], MIG_TABLE[tgt][1])
    new = ast.fix_missing_locations(tr.visit(tree))
    if not tr.hits:
        return None
    return ast.unparse(new)


def apply_mask_bool(src, tgt, err):
    """R-MASK-BOOL：目标 mask 调用的 mask 实参包 .bool()。方法形态 mask=args[0]；
    静态形态 torch.Tensor.masked_x(self, mask, ...) mask=args[1]；
    TransformerDecoder 特例=*_key_padding_mask kwarg 包 .bool()。"""
    tree = ast.parse(src)
    hits = 0
    mask_last = {"masked_fill", "masked_fill_", "masked_select", "masked_scatter_"}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        full = (_call_name(node.func) or "").lower()
        last = _last_seg(full)
        if last in mask_last:
            idx = 1 if full.startswith("torch.tensor.") else 0
            if len(node.args) > idx and not (isinstance(node.args[idx], ast.Call)
                                             and _last_seg(_call_name(node.args[idx].func) or "") == "bool"):
                node.args[idx] = ast.Call(func=ast.Attribute(value=node.args[idx], attr="bool"),
                                          args=[], keywords=[])
                hits += 1
        elif "key_padding_mask" in (err or ""):
            # 不限调用名：报错出自 decoder(...) 实例调用（func=变量名）而非构造调用
            # （TransformerDecoder|5 实锤）；mask 类型判定由报错文本给出。
            # 只包非 None 值（tgt_key_padding_mask=None 是合法显式空）；已包 .bool() 不重复
            for kw in node.keywords:
                if not (kw.arg and "key_padding_mask" in kw.arg):
                    continue
                if isinstance(kw.value, ast.Constant) and kw.value.value is None:
                    continue
                if isinstance(kw.value, ast.Call) and _last_seg(_call_name(kw.value.func) or "") == "bool":
                    continue
                kw.value = ast.Call(func=ast.Attribute(value=kw.value, attr="bool"),
                                    args=[], keywords=[])
                hits += 1
    if not hits:
        return None
    return ast.unparse(ast.fix_missing_locations(tree))


def apply_arg_del(src, tgt, err):
    """R-ARG-DEL：报错 unexpected keyword argument 'k' → 目标调用删 k。"""
    m = re.search(r"unexpected keyword argument '(\w+)'", err or "")
    if not m:
        return None
    kill = m.group(1)
    tree = ast.parse(src)
    hits = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _last_seg(_call_name(node.func) or "") == tgt.lower():
            before = len(node.keywords)
            node.keywords = [k for k in node.keywords if k.arg != kill]
            hits += before - len(node.keywords)
    return ast.unparse(tree) if hits else None


def apply_default_add(src, tgt, err):
    """R-DEFAULT-ADD：stft return_complex=False（源端默认行为加回）。"""
    if tgt != "stft" or "return_complex" not in (err or ""):
        return None
    tree = ast.parse(src)
    hits = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _last_seg(_call_name(node.func) or "") == "stft":
            if not any(k.arg == "return_complex" for k in node.keywords):
                node.keywords.append(ast.keyword(arg="return_complex",
                                                 value=ast.Constant(value=False)))
                hits += 1
    return ast.unparse(ast.fix_missing_locations(tree)) if hits else None


def apply_ctor_sampler(src, tgt, err):
    """R-CTOR-SAMPLER：Sampler() takes no arguments → 删全部实参。"""
    if "takes no arguments" not in (err or ""):
        return None
    tree = ast.parse(src)
    hits = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _last_seg(_call_name(node.func) or "") == "sampler":
            if node.args or node.keywords:
                node.args, node.keywords, hits = [], [], hits + 1
    return ast.unparse(ast.fix_missing_locations(tree)) if hits else None


def apply_iter_params(src, tgt, err):
    """R-ITER-PARAMS：should be an iterable of Tensors → 首实参（Name）包 [...]。"""
    if "iterable of Tensors" not in (err or ""):
        return None
    tree = ast.parse(src)
    hits = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _last_seg(_call_name(node.func) or "") == tgt.lower():
            if node.args and isinstance(node.args[0], ast.Name):
                node.args[0] = ast.List(elts=[node.args[0]], ctx=ast.Load())
                hits += 1
    return ast.unparse(ast.fix_missing_locations(tree)) if hits else None


def apply_grad_setup(src, tgt, err):
    """R-GRAD-SETUP：nested_tensorlist[0].empty() → 目标调用语句前插 grad 赋值 +
    首实参包 [...]。语句级插入（按行插会落在变量定义之前→NameError，1014 冒烟实锤）。"""
    if "nested_tensorlist" not in (err or ""):
        return None
    tree = ast.parse(src)
    presets, insert_before = [], {}
    for i, stmt in enumerate(tree.body):  # 语料=平铺脚本（无函数嵌套）
        for node in ast.walk(stmt):
            if isinstance(node, ast.Call) and "clip_grad" in (_call_name(node.func) or "").lower() \
                    and node.args and isinstance(node.args[0], ast.Name):
                vn = node.args[0].id
                pre = f"{vn}.grad = torch.ones_like({vn})"
                if pre not in presets:
                    presets.append(pre)
                    insert_before[i] = pre
                node.args[0] = ast.List(elts=[node.args[0]], ctx=ast.Load())
    if not presets:
        return None
    new_body, done = [], set()
    for i, stmt in enumerate(tree.body):
        if i in insert_before and insert_before[i] not in done:
            new_body.append(ast.parse(insert_before[i]).body[0])
            done.add(insert_before[i])
        new_body.append(stmt)
    tree.body = new_body
    return ast.unparse(ast.fix_missing_locations(tree))


def apply_mig_any(src):
    """扫迁移表内全部旧 API：脚本里出现的都做官方迁移（pinv 件实锤：真凶=脚本内嵌的
    torch.eig 调用，item API（linalg.pinv）≠ 报错来源——报错文本点名不总可靠）。"""
    tree = ast.parse(src)
    total, hit_apis = 0, []
    for tgt in MIG_TABLE:
        tr = _MigRewrite(tgt, MIG_TABLE[tgt][0], MIG_TABLE[tgt][1])
        tree = ast.fix_missing_locations(tr.visit(tree))
        if tr.hits:
            total += tr.hits
            hit_apis.append(tgt)
    return (ast.unparse(tree), hit_apis) if total else (None, [])


def classify_and_fix(src, api, short, err):
    """B/C 臂规则入口（单轮）：返回 (rules:list, fixed_src or None, not_auto:reason)。
    迭代由 fix_pipeline 做（删参后可能撞 deprecated，需下一轮，symeig 实锤）。"""
    tgt = short
    if "deprecated" in err:
        if tgt in MIG_TABLE:
            fixed = apply_mig(src, tgt)
            if fixed:
                return ["R-API-MIG"], fixed, None
        fixed, hit = apply_mig_any(src)  # 报错来源非 item API 时兜底（pinv 件）
        if fixed:
            return [f"R-API-MIG:{'+'.join(hit)}"], fixed, None
    if "boolean masks" in err or "BoolTensor" in err or "key_padding_mask" in err:
        fixed = apply_mask_bool(src, tgt, err)
        if fixed:
            return ["R-MASK-BOOL"], fixed, None
    if "unexpected keyword argument" in err:
        fixed = apply_arg_del(src, tgt, err)
        if fixed:
            return ["R-ARG-DEL"], fixed, None
    if "return_complex" in err:
        fixed = apply_default_add(src, tgt, err)
        if fixed:
            return ["R-DEFAULT-ADD"], fixed, None
    if "takes no arguments" in err:
        fixed = apply_ctor_sampler(src, tgt, err)
        if fixed:
            return ["R-CTOR-SAMPLER"], fixed, None
    if "iterable of Tensors" in err:
        fixed = apply_iter_params(src, tgt, err)
        if fixed:
            return ["R-ITER-PARAMS"], fixed, None
    if "nested_tensorlist" in err:
        fixed = apply_grad_setup(src, tgt, err)
        if fixed:
            return ["R-GRAD-SETUP"], fixed, None
    return [], None, ("no mechanical rule covers this failure "
                      "(data-domain/type-semantics family)")


def fix_pipeline(item, arm="B"):
    """迭代规则管线：apply → replay → 新报错再 classify（≤3 轮）。
    返回 (rules_all, best_cand_text, last_status, last_tail_or_reason, dst)。"""
    src = open(item["src"], encoding="utf-8").read()
    cur, err = src, item["err"]
    rules_all, dst = [], None
    for rnd in range(3):
        rules, fixed, _ = classify_and_fix(cur, item["api"], item["short"], err)
        if not rules:
            break
        rules_all += rules
        dst = _write_cand(arm, item, rnd + 1, fixed)
        status, tail, wall = replay_t(dst)
        cur, err = fixed, tail
        if status == "ok":
            return rules_all, fixed, "ok", "", dst
    if rules_all:
        return rules_all, cur, "fail", err[-400:], dst
    _, _, not_auto = classify_and_fix(cur, item["api"], item["short"], err)
    return [], None, "no_rule", not_auto, None


# ---------------- A/B/C 臂 ----------------

SYS_DELTA = ("You are a senior PyTorch repair expert. You only return the fixed complete code. "
             "No natural language or explanation is allowed.")

MAXTOK = 1500


def _write_cand(arm, item, att, text):
    dst = os.path.join(TA, f"out_{arm.lower()}", item["id"].replace("|", "_") + f"_a{att}.py")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    open(dst, "w", encoding="utf-8").write(text)
    return dst


def _judge(orig_src, cand_text, item, dst):
    """候选落盘→重放→度量。空响应在度量里标记。"""
    status, tail, wall = replay_t(dst)
    size = os.path.getsize(dst)
    m = torch_preserved(orig_src, cand_text, item["api"])
    m["cand_bytes"] = size
    if size == 0:
        m["empty"] = True
    m["status"] = status
    m["replay_s"] = wall
    return status, tail, m


def arm_a(item, log):
    """A：LLM 自由修（the published baseline 口径：只看跑通）。"""
    orig = open(item["src"], encoding="utf-8").read()
    cur, err = orig, item["err"]
    for att in range(1, 4):
        user = (f"The following Python script fails when executed with PyTorch 2.14. Fix it so it "
                f"runs successfully. Return ONLY the fixed complete script.\n\nERROR:\n{err}"
                f"\n\nSCRIPT:\n{cur}")
        t0 = time.time()
        try:
            out, usage, model = call_llm(SYS_DELTA, user, max_tokens=MAXTOK)
        except Exception as e:
            log.update({"status": "llm_error", "err": str(e)[:200]})
            return
        llm_s = round(time.time() - t0, 1)
        cand = strip_code_fence(out)
        dst = _write_cand("A", item, att, cand)
        status, tail, m = _judge(orig, cand, item, dst)
        log.setdefault("attempts", []).append(
            {"att": att, "llm_s": llm_s, "out_bytes": m["cand_bytes"], "status": status})
        if status == "ok":
            log.update({"status": "ok", "runs": True, "attempts_used": att,
                        "empty": m["empty"], "guarded": m["guarded"],
                        "api_ok_strict": m["api_ok_strict"], "api_ok_contract": m["api_ok_contract"],
                        "kwargs_removed": m["kwargs_removed"], "kwargs_added": m["kwargs_added"],
                        "value_changed": m["value_changed"],
                        "preserved_strict": m["strict_pres"], "preserved_contract": m["contract_pres"],
                        "preserved": m["strict_pres"],  # live 口径与主实验对齐=严格
                        "llm_model": model})
            return
        err = tail
    log.update({"status": "still_invalid", "runs": False, "attempts_used": 3})


def arm_b(item, log):
    """B：纯规则零 AI（迭代管线：删参后撞 deprecated 自动进第二轮）。"""
    orig = open(item["src"], encoding="utf-8").read()
    rules, fixed, status, tail, dst = fix_pipeline(item)
    if not rules:
        log.update({"status": "not_auto", "runs": False, "reason": tail})
        return
    m = torch_preserved(orig, fixed, item["api"])
    log.update({"status": "ok" if status == "ok" else "still_invalid", "runs": status == "ok",
                "rules": rules, "fail_tail": tail if status != "ok" else "",
                "api_ok_strict": m["api_ok_strict"], "api_ok_contract": m["api_ok_contract"],
                "kwargs_removed": m["kwargs_removed"], "kwargs_added": m["kwargs_added"],
                "value_changed": m["value_changed"], "args_len": m.get("args_len"),
                "guarded": m["guarded"], "empty": m["empty"],
                "preserved_strict": m["strict_pres"], "preserved_contract": m["contract_pres"],
                "preserved": m["strict_pres"] and status == "ok"})


def arm_c(item, log):
    """C：规则先吃机械类；残渣=契约内 LLM（验证非 AI）。"""
    orig = open(item["src"], encoding="utf-8").read()
    rules, fixed, status, tail, dst = fix_pipeline(item, "C")
    if rules:  # 机械类：规则直接吃 + 契约验证
        m = torch_preserved(orig, fixed, item["api"])
        pres = m["contract_pres"] and status == "ok"
        log.update({"status": "ok" if pres else ("contract_violation" if status == "ok"
                                                 else "still_invalid"),
                    "runs": status == "ok", "rules": rules, "via": "rule",
                    "preserved": pres, "preserved_contract": m["contract_pres"],
                    "preserved_strict": m["strict_pres"], "guarded": m["guarded"],
                    "empty": m["empty"], "kwargs_removed": m["kwargs_removed"],
                    "kwargs_added": m["kwargs_added"], "value_changed": m["value_changed"],
                    "args_len": m.get("args_len"), "fail_tail": tail if status != "ok" else ""})
        return
    # 残渣：契约内 LLM（poisson/profiler 等无规则族）
    sys_c = SYS_DELTA + " You are repairing under a strict contract."
    for att in range(1, 4):
        user = (f"Fix the failing PyTorch script under this CONTRACT:\n"
                f"1. The tested API call must remain: keep the same callee and the same arguments, "
                f"except the minimal change implicated by the error (an argument named by the "
                f"error may be removed; an officially documented migration may be applied).\n"
                f"2. Do NOT replace the test with a different test: no new model, no try/except "
                f"that swallows the failure, no guard branches, no changing the test's purpose.\n"
                f"3. If the API was officially replaced (e.g. torch.linalg.*), apply exactly the "
                f"replacement shown in the error message.\n"
                f"4. Return ONLY the fixed complete script.\n\nERROR:\n{item['err']}"
                f"\n\nSCRIPT:\n{orig}")
        t0 = time.time()
        try:
            out, usage, model = call_llm(sys_c, user, max_tokens=MAXTOK)
        except Exception as e:
            log.update({"status": "llm_error", "err": str(e)[:200]})
            return
        llm_s = round(time.time() - t0, 1)
        cand = strip_code_fence(out)
        dst = _write_cand("C", item, att + 1, cand)
        status, tail, m = _judge(orig, cand, item, dst)
        pres = m["contract_pres"] and status == "ok"
        log.setdefault("attempts", []).append(
            {"att": att, "llm_s": llm_s, "out_bytes": m["cand_bytes"], "status": status,
             "preserved": pres})
        if pres:
            log.update({"status": "ok", "runs": True, "preserved": True, "via": "llm_contract",
                        "attempts_used": att, "llm_model": model, "guarded": m["guarded"],
                        "empty": m["empty"]})
            return
        if status == "ok" and not pres:
            log["contract_violation_seen"] = True
    log.update({"status": "refused_after_attempts", "runs": False, "preserved": False})


ARMS = {"A": arm_a, "B": arm_b, "C": arm_c}


def main(only_arm=None, only_id=None):
    results = {"meta": {"started": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "llm_endpoint": "cc-switch 127.0.0.1:15721 (upstream glm-5.3)",
                        "axis": "torch 1.12.1+cpu -> 2.14.1+cpu",
                        "corpus": "TitanFuzz codex seeds, 66 true-drift (census_diff_torch.json)"}}
    if os.path.exists(RESULTS):
        results = json.load(open(RESULTS, encoding="utf-8"))
    results.setdefault("records", {})
    items = load_items()
    print(f"items: {len(items)}", flush=True)
    for arm in ([only_arm] if only_arm else ["B", "A", "C"]):  # B 先跑（本地零成本验证规则）
        for item in items:
            if only_id and only_id not in item["id"]:
                continue
            key = f"{arm}|{item['id']}"
            if key in results["records"] and results["records"][key].get("status"):
                continue
            log = {"arm": arm, "api": item["api"], "cluster": item["cluster"],
                   "t_start": time.strftime("%H:%M:%S")}
            t0 = time.time()
            try:
                ARMS[arm](item, log)
            except Exception as e:
                import traceback
                log.update({"status": "harness_error", "err": f"{type(e).__name__}: {e}"[:300],
                            "tb": traceback.format_exc()[-500:]})
            log["wall_s"] = round(time.time() - t0, 1)
            results["records"] = results.get("records", {})
            results["records"][key] = log
            save_json_atomic(RESULTS, results)
            print(f"[{key}] {log.get('status')} runs={log.get('runs')} "
                  f"pres={log.get('preserved')} sP={log.get('preserved_strict')} "
                  f"cP={log.get('preserved_contract')} ({log['wall_s']}s)", flush=True)
    print("\n===== SUMMARY (live) =====", flush=True)
    for arm in ["A", "B", "C"]:
        recs = [r for k, r in results.get("records", {}).items() if k.startswith(arm + "|")]
        n = len(recs)
        runs = sum(1 for r in recs if r.get("runs"))
        pres = sum(1 for r in recs if r.get("preserved"))
        strict = sum(1 for r in recs if r.get("preserved_strict"))
        contr = sum(1 for r in recs if r.get("preserved_contract"))
        empty = sum(1 for r in recs if r.get("empty"))
        guard = sum(1 for r in recs if r.get("guarded"))
        print(f"{arm}: n={n} runs={runs} ({runs/max(n,1)*100:.0f}%) strict={strict} "
              f"contract={contr} empty={empty} guarded={guard}", flush=True)


if __name__ == "__main__":
    main(*(sys.argv[1:2] or [None]), *(sys.argv[2:3] or [None]))
