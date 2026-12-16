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
MIG_DROP_OK = {"cholesky": {"upper"}, "eig": {"eigenvectors"}, "symeig": {"eigenvectors", "upper"},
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


def _is_guard_test(test):
    s = ast.unparse(test) if hasattr(ast, "unparse") else ""
    return bool(re.search(r"\bhasattr\s*\(", s) or re.search(r"\bgetattr\s*\(", s)
                or re.search(r"\bis\s+(not\s+None|None)\b", s))


def _guarded_call_node(parent, tree, node):
    """一次调用的守卫判定（与 Keras 轴 posthoc_v22.guarded_call 同语义）：落在带 except 的 try 体 /
    守卫条件 If 体里；或位于同一函数/模块语句块里"守卫条件 + 块内提前 return/raise/continue/break"之后；
    或调用在脚本内辅助函数体里、该辅助函数的调用点被上述两种形式包裹。"""
    def enclosed(n):
        cur = parent.get(id(n))
        while cur is not None:
            if isinstance(cur, ast.Try) and cur.handlers:
                return True
            if isinstance(cur, ast.If) and _is_guard_test(cur.test):
                return True
            cur = parent.get(id(cur))
        return False

    def scope_of(n):
        cur = n
        while True:
            p = parent.get(id(cur))
            if p is None or isinstance(p, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Module)):
                return p
            cur = p

    def after_early_exit(n):
        blk = scope_of(n)
        body = blk.body if blk is not None else tree.body
        for st in body:
            if st is n or (getattr(st, "lineno", None) is not None and getattr(n, "lineno", None) is not None
                           and st.lineno >= n.lineno):
                break
            if isinstance(st, ast.If) and _is_guard_test(st.test):
                last = st.body[-1] if st.body else None
                if isinstance(last, (ast.Return, ast.Raise, ast.Continue, ast.Break)):
                    return True
        return False

    def helper_wrapped(n):
        fn = scope_of(n)
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return False
        for x in ast.walk(tree):
            if (isinstance(x, ast.Call) and isinstance(x.func, ast.Name) and x.func.id == fn.name and x is not n
                    and (enclosed(x) or after_early_exit(x))):
                return True
        return False

    return enclosed(node) or after_early_exit(node) or helper_wrapped(node)


def _is_guarded(tree, call_node):
    """兼容旧名：一次目标调用是否被守卫。"""
    parent = {}
    for n in ast.walk(tree):
        for c in ast.iter_child_nodes(n):
            parent[id(c)] = n
    return _guarded_call_node(parent, tree, call_node)


def _kw_val(kw):
    """关键字实参的值：常量→python 值；其余→源码串。"""
    v = kw.value
    if isinstance(v, ast.Constant):
        return v.value
    return ast.unparse(v)


def _kw_snapshot(call):
    return {kw.arg: _kw_val(kw) for kw in call.keywords if kw.arg}


def _num_eq(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) \
            and not isinstance(b, bool):
        return abs(float(a) - float(b)) < 1e-9
    return str(a) == str(b)


def _directed_coercion(k, ov, cv, err, coercions):
    """报错指引的类型转换（R-MASK-BOOL）：目标报 *key_padding_mask 只接受 bool/浮点，候选把掩码实参包成
    <原值>.bool()。语义等价（非零即 True），contract 放行、strict 不放行（值的写法变了）。"""
    if (isinstance(cv, str) and isinstance(ov, str) and cv == ov + ".bool()"
            and "key_padding_mask" in k and "key_padding_mask" in (err or "") and "bool" in (err or "")):
        coercions.add(k)
        return True
    return False


def _err_params(err):
    """报错文本点名的参数名（torch/tf 报错形态）。"""
    s = set()
    for pat in [r"unexpected keyword argument '(\w+)'", r"Invalid value received for argument `(\w+)`",
                r"argument `(\w+)`", r"for argument `(\w+)`", r"'(\w+)' is an invalid keyword argument",
                r"missing a required argument: '(\w+)'"]:
        s |= set(re.findall(pat, err or ""))
    for m in re.finditer(r"Unrecognized keyword arguments passed to \w+: \{([^}]*)\}", err or ""):
        s |= set(re.findall(r"'(\w+)':", m.group(1)))
    return s


def _err_gone_params(err):
    """目标端报"不认识该关键字"的参数=目标已不接受（真删/改名）。"""
    s = set(re.findall(r"unexpected keyword argument '(\w+)'", err or ""))
    s |= set(re.findall(r"'(\w+)' is an invalid keyword argument", err or ""))
    for m in re.finditer(r"Unrecognized keyword arguments passed to \w+: \{([^}]*)\}", err or ""):
        s |= set(re.findall(r"'(\w+)':", m.group(1)))
    return s


# 源端默认值绑定（删除它们不改变源端语义）：reduction=AUTO 是 TF 2.10 的默认
DEFAULT_VALUED = {"reduction": ("auto",)}


def _default_valued(k, v):
    tails = DEFAULT_VALUED.get(k)
    return bool(tails) and str(v).strip().lower().endswith(tails)


# 白名单加参的"源端语义值"：新增键的值必须等于原调用在该语义上的取值（显式绑定，缺省即源端默认）
ADD_OK = {("stft", "return_complex"), ("symeig", "UPLO"), ("qr", "mode")}


def _added_ok(tgt, okw, k, v):
    """新增关键字是否=源端调用的同一语义（源端默认或原调用的显式绑定）。"""
    if (tgt, k) not in ADD_OK:
        return False
    if k == "return_complex":
        exp = bool(okw["return_complex"]) if "return_complex" in okw else False
        return isinstance(v, bool) and v is exp
    if k == "UPLO":
        exp = "U" if ("upper" not in okw or okw["upper"] is True) else "L"
        return isinstance(v, str) and v.upper() == exp
    if k == "mode":
        exp = "reduced" if ("some" not in okw or okw["some"] is True) else "complete"
        return isinstance(v, str) and v.lower() in (exp, exp[0])
    return False


def torch_preserved(orig_src, cand_src, api, err=None):
    """返回度量 dict：api_ok_strict / api_ok_contract / kwargs_removed/added / value_changed /
    guarded / empty / strict_pres / contract_pres。
    1214 v2：①审计被测 API 的**每一次**调用（原只比首个调用，多调用脚本第二处删参逃逸）且
    调用次数须一致；"构造即调用"F()(...) 与一层变量别名 v=F(); v(x) 都解析成对 F 的一次调用；
    ②strict 的同名匹配大小写敏感（tf.losses.hinge→Hinge 这类官方改名只在 contract 的迁移白名单下算保持）；
    ③白名单加参须带源端语义值（return_complex=True≠源端默认 False，此前只查键名）；
    ④删除须=迁移表允许 ∨ 报错点名∧（目标报不认识 ∨ 被删值本是源端默认）∨ 目标报 takes no arguments；
    ⑤位置实参只比个数：个数变化在 strict 下不保持（仅"位置常量→同值关键字"的纯形式变化除外），
    contract 下仅迁移白名单形态 / takes no arguments / 同值改写三种官方指引形态放行；
    ⑥守卫判定对齐 Keras 轴（带 except 的 try / hasattr·getattr·None 检查条件 / 提前退出守卫 / 辅助函数间接）。
    err=None 时删除判定退回旧的全局白名单（verbose/upper/data_source），仅兼容旧调用。"""
    out = {"api_ok_strict": False, "api_ok_contract": False, "kwargs_removed": None,
           "kwargs_added": None, "value_changed": None, "guarded": False, "empty": False,
           "strict_pres": False, "contract_pres": False, "added_values": {}, "removed_values": {},
           "notes": []}
    if cand_src is None or not cand_src.strip():
        out["empty"] = True
        return out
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
    key = lambda n: (getattr(n, "lineno", 0) or 0, getattr(n, "col_offset", 0) or 0)

    def _parent_map(tree):
        parent = {}
        for n in ast.walk(tree):
            for ch in ast.iter_child_nodes(n):
                parent[id(ch)] = n
        return parent

    def api_uses(tree, match):
        """被测 API 的每一次使用 → {config, pos, call_kw, nodes, star}。三种书写形态归一成同一表示：
          plain  API(a, k=v)             → config={k:v}, pos=(a)
          chain  API(k=v)(a)             → config={k:v}, pos=(a)
          alias  v = API(k=v); …; v(a)   → config={k:v}, pos=(a)（v 从未被调用 → pos=()）
        实例调用 v(...) 不单独计为一次使用；nodes=参与该次使用的调用节点（判守卫用）。"""
        parent = _parent_map(tree)
        assigned, first_call = {}, {}
        for n in ast.walk(tree):
            if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) \
                    and isinstance(n.value, ast.Call):
                assigned[id(n.value)] = n.targets[0].id
        names = set(assigned.values())
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in names:
                first_call.setdefault(n.func.id, n)
        uses = []
        for n in ast.walk(tree):
            if not (isinstance(n, ast.Call) and isinstance(n.func, (ast.Name, ast.Attribute))):
                continue
            if not match(_call_name(n.func) or ""):
                continue
            config, call_pos, call_kw, nodes = _kw_snapshot(n), list(n.args), {}, [n]
            star = any(kw.arg is None for kw in n.keywords)
            p = parent.get(id(n))
            if isinstance(p, ast.Call) and p.func is n:                      # chain
                call_pos, call_kw = list(p.args), _kw_snapshot(p)
                nodes.append(p)
                star = star or any(kw.arg is None for kw in p.keywords)
            elif id(n) in assigned and assigned[id(n)] in first_call:       # alias
                q = first_call[assigned[id(n)]]
                call_pos, call_kw = list(q.args), _kw_snapshot(q)
                nodes.append(q)
                star = star or any(kw.arg is None for kw in q.keywords)
            uses.append({"config": config, "pos": call_pos, "call_kw": call_kw, "nodes": nodes, "star": star})
        return sorted(uses, key=lambda u: key(u["nodes"][-1]))

    wl = {w.lower() for w in MIG_WHITELIST.get(tgt, set())}
    o_uses = api_uses(otree, lambda nm: _last_seg(nm) == tgt)
    # strict=全链名精确同名（大小写敏感：tf.losses.hinge→tf.losses.Hinge 是官方改名，不算 strict）；
    # contract=精确同名 ∨ 迁移白名单（不分大小写）。被测调用本身仍在时，脚本内其它调用的改名与本度量无关。
    ofulls = {_call_name(u["nodes"][0].func) or "" for u in o_uses}
    c_exact = api_uses(ctree, lambda nm: nm in ofulls)
    c_mig = api_uses(ctree, lambda nm: nm not in ofulls and nm.lower() in wl)
    cm = c_exact if c_exact else c_mig
    migration_form = bool(c_mig) and not c_exact
    out["n_target_orig"] = len(o_uses)
    out["n_target_cand"] = len(cm)
    out["api_ok_strict"] = bool(c_exact) and len(c_exact) == len(o_uses)
    out["api_ok_contract"] = bool(cm) and len(cm) == len(o_uses)
    if not o_uses:
        return out
    if not cm:  # 目标调用整个消失=换测试
        out["api_replaced"] = True
        return out
    if len(cm) != len(o_uses):
        out["call_count_changed"] = True
    parent = _parent_map(ctree)
    out["guarded"] = any(_guarded_call_node(parent, ctree, nd) for cu in cm for nd in cu["nodes"])
    removed, added, value_changed, added_values, removed_values = set(), set(), set(), {}, {}
    coercions = set()
    star, pos_changed, pos_shrink_only, pos_moved, pos_delta = False, False, True, 0, 0
    takes_no_args = "takes no arguments" in (err or "")
    for ou, cu in zip(o_uses, cm):
        star = star or bool(ou["star"]) or bool(cu["star"])
        okw = {**ou["config"], **ou["call_kw"]}
        ckw = {**cu["config"], **cu["call_kw"]}
        # 位置实参→关键字实参的"同值改写"（如 (opt, 'min', …) → (opt, mode='min', …)）：
        # 新增关键字的值==某个原位置常量 → 视为同一绑定的传参形式变化，不算新增
        oconst = [a.value for a in ou["pos"] if isinstance(a, ast.Constant)]
        for k in sorted(set(ckw) - set(okw)):
            for c in list(oconst):
                if _num_eq(ckw[k], c):
                    oconst.remove(c)
                    pos_moved += 1
                    ckw[k] = ("__same_binding__",)    # 标记：不计入 added
                    break
        for k in set(okw) - set(ckw):
            removed.add(k)
            removed_values[k] = okw[k]
        for k in set(ckw) - set(okw):
            if ckw[k] == ("__same_binding__",):
                continue
            added.add(k)
            added_values[k] = ckw[k]
        value_changed |= {k for k in set(okw) & set(ckw) if ckw[k] != ("__same_binding__",)
                          and not _num_eq(okw[k], ckw[k])
                          and not _directed_coercion(k, okw[k], ckw[k], err, coercions)}
        d = len(ou["pos"]) - len(cu["pos"])
        if d:
            pos_changed = True
            pos_shrink_only &= d > 0
            pos_delta += d
    out["args_len"] = [len(o_uses[0]["pos"]), len(cm[0]["pos"])]
    out["kwargs_removed"] = sorted(removed)
    out["kwargs_added"] = sorted(added)
    out["added_values"] = added_values
    out["removed_values"] = removed_values
    out["value_changed"] = sorted(value_changed)
    out["directed_coercions"] = sorted(coercions)
    out["positional_moved_to_keyword"] = pos_moved
    # 位置实参：只比个数。个数变化在 strict 下不保持（仅"位置常量→同值关键字"的纯形式变化除外）；
    # contract 下仅三种官方指引形态放行——迁移白名单调用（官方迁移自带的实参形态变化：方法形态→
    # 函数形态 self 入参、损失函数→类实例调用）、目标报 "takes no arguments" 的构造器删参、同值改写。
    out["positional_count_ok"] = not pos_changed
    pos_moved_only = bool(pos_changed and pos_shrink_only and pos_delta == pos_moved)
    out["positional_change_directed"] = bool(pos_changed and (
        pos_moved_only or migration_form or (takes_no_args and pos_shrink_only)))
    out["positional_form_only"] = pos_moved_only
    out["star_kwargs"] = star
    if star:
        out["notes"].append("star_kwargs")
    # 删除判定
    drop_ok = MIG_DROP_OK.get(tgt, set())
    okw_all = {}
    for ou in o_uses:
        okw_all.update(ou["config"])
    if err is not None:
        gone, named = _err_gone_params(err), _err_params(err)
        rm_strict = all(_default_valued(k, removed_values[k]) for k in removed)
        rm_contract = all(k in drop_ok or k in gone or (takes_no_args and bool(c_exact))
                          or (k in named and _default_valued(k, removed_values[k]))
                          for k in removed)
    else:
        legacy = drop_ok | {"verbose", "upper", "data_source"}
        rm_strict = all(_default_valued(k, removed_values[k]) for k in removed)
        rm_contract = all(k in legacy for k in removed)
    # 加参判定：白名单加参须带源端语义值
    ad_ok = all(_added_ok(tgt, okw_all, k, v) for k, v in added_values.items())
    out["removal_strict_ok"], out["removal_contract_ok"], out["added_ok"] = rm_strict, rm_contract, ad_ok
    base_form_ok = (not star and not out.get("call_count_changed"))
    # strict：位置实参个数只在"同值改写成关键字"时允许变化；迁移/构造器删参只在 contract 下放行
    form_strict = base_form_ok and (not pos_changed or pos_moved_only)
    form_contract = base_form_ok and (not pos_changed or out["positional_change_directed"])
    # strict：同名调用逐个存活 + 删除仅限源端默认值绑定 + 加参=源端默认恢复 + 无值变 + 位置参数数不变 + 无守卫
    out["strict_pres"] = bool(out["api_ok_strict"] and rm_strict and ad_ok and not value_changed
                              and not coercions and form_strict and not out["guarded"])
    # contract：白名单折算存活 + 删除=迁移允许 ∨ 报错点名∧(目标不认识∨源端默认值) ∨ takes no arguments
    #           + 加参=白名单语义值 + 无值变 + 位置参数数不变（官方指引形态除外） + 无守卫
    out["contract_pres"] = bool(out["api_ok_contract"] and rm_contract and ad_ok and not value_changed
                                and form_contract and not out["guarded"])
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
    upper_true = True    # 源端默认 upper=True（读上三角）
    for k in n.keywords:
        if k.arg == "upper" and isinstance(k.value, ast.Constant):
            upper_true = bool(k.value.value)
    if len(n.args) >= 2 and isinstance(n.args[1], ast.Constant):
        has_vec = bool(n.args[1].value)
    if len(n.args) >= 3 and isinstance(n.args[2], ast.Constant):
        upper_true = bool(n.args[2].value)
    n.args = n.args[:1]
    n.keywords = [k for k in n.keywords if k.arg not in ("eigenvectors", "upper")]
    node = copy.deepcopy(n)
    node.func.attr = "eigh" if has_vec else "eigvalsh"
    # 1214 修正：torch.linalg.eigh/eigvalsh 默认读下三角（UPLO='L'），源端 symeig 默认上三角；
    # 漏翻 upper→UPLO 使规则修复改变了被分解的三角（行为对账 6/6 content_diff_real 全是 symeig）
    node.keywords = list(node.keywords) + [ast.keyword(arg="UPLO", value=ast.Constant(value="U" if upper_true else "L"))]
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
    m = torch_preserved(orig_src, cand_text, item["api"], err=item["err"])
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
    m = torch_preserved(orig, fixed, item["api"], err=item["err"])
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
        m = torch_preserved(orig, fixed, item["api"], err=item["err"])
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
