# -*- coding: utf-8 -*-
r"""posthoc v4（1214 重写）：全量 333 × A/B/C 臂重判保意图，双口径。
v3（1214 下午）的残留逃逸（独立复算实锤）与本版的修法：
  ① 只追踪名为 data 的变量 → 调用点解包别的字典（Dropout(**fixed)、**sanitized、**kwargs）时钳值完全不可见。
     v4：按被测 API 的**调用点**解析实参（**name / 内联过滤推导 / 显式关键字），name 必须是 pickle 装载字典
     本身或其可解析视图（引用、拷贝、字面量键过滤推导）；其余调用形态一律 untracked=不保持。
  ② 过滤式推导的条件含非字面量（k in valid_params，valid_params 来自 inspect.signature）记 dictcomp_filter
     但不计 dyn → 被删键不可见。v4：条件解析不出字面量键集即 dictcomp_dynamic。
  ③ 循环变量键删除（for key in [...]: data.pop(key, None)）静默跳过。v4：循环变量绑定字面量键表则逐键解析，
     否则 dyn_key_pop。
  ④ 候选自带桩函数/猴补丁替换被调 callee（api_ok 仍真）。v4：callee_rebound=不保持；惰性复活白名单
     （SHIM_OK，与规则层 R-SHIM 同一族 API）下仅 Contract 计保持。
  ⑤ Contract 的删除只查"报错点名" → 删掉目标仍接受、仅值越界的参数（回落默认值）被判保持，与论文
     "值域违例只能拒修"矛盾。v4：Contract 的删除须 报错点名 ∧ 目标已不接受该参数（删参落回默认值=改值）。
口径 A（preserved_strict）：api_ok ∧ 被删参数值==源端(TF2.1)默认 ∧ added==源端默认精确恢复 ∧ 无改值 ∧ 无 untracked
口径 B（preserved_contract）：api_ok ∧ 删除=报错点名∧目标已删 ∧ added⊆源端默认∪别名迁移 ∧ 无改值 ∧ 无 untracked
     ∧ callee 未被重绑定（惰性复活白名单除外）
守卫判定 guarded_call（AST 包裹，v3 起）不变；是否从 Strict/Contract 计数里扣除守卫由聚合层决定。
D 臂搬运（runs ✓ / preserved 0 按构造）。muffin 不动（层多重集判据无关本次 bug）。
候选来源：A=out_a 最后 attempt；B=repaired\{api}\{base}.py；C=attempts 中 status==ok 的最后 attempt。
输出 threearm_posthoc_v22.json。"""
import os, re, sys, json, ast, pickle

TA = r".\threearm"
sys.path.insert(0, TA)
try:
    import harness
except Exception:      # release: the corpora are not included
    harness = None

# ---- release adaptation: the tables the audit reads sit in audit/ of this release ----
RELEASE_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
def _release(name):
    return os.path.join(RELEASE_ROOT, "audit", name)
SRC_DEF = json.load(open(_release("src_defaults.json"), encoding="utf-8"))
K3P = json.load(open(_release("k3_params_v4.json"), encoding="utf-8"))
try:
    RES = json.load(open(os.path.join(RELEASE_ROOT, "arms", "keras_results.json"), encoding="utf-8"))["records"]
except Exception:
    RES = {}
ITEMS = {i["id"]: i for i in harness.load_items() if i["kind"] == "cedar"} if harness else {}
B_REPAIRED = r"tools\cedar_corpus\repaired"

ALIAS_OK = {"alpha": "negative_slope"}  # EAGLE 16 等价规则实例（口径 B 白名单）
SHIM_OK = {"manual_variable_initialization"}  # 惰性复活白名单：与规则层扩展族 R-SHIM 同一族（测试不读的全局旗标）
# 目标端 Layer(**kwargs) 仍接受的基类关键字（被删参数若属此集合=目标仍接受=不是真删）
BASE_KWARGS = {"name", "trainable", "dtype", "activity_regularizer", "weights", "input_shape",
               "batch_input_shape", "batch_size", "autocast", "seed"}
READ_ONLY = {"isinstance", "print", "len", "bool", "list", "tuple", "set", "sorted", "type", "has_key",
             "frozenset", "repr", "str"}
COPY_FUNCS = {"dict", "copy.copy", "copy.deepcopy"}
# 不可追踪=不保持的标记（进 detail["dyn"]）
DYN_NOTES = ("dyn_", "rebind_", "data_to_call", "escape", "dictcomp_transform", "dictcomp_dynamic",
             "dictcomp_nested", "update_nonliteral", "syntax_error", "untracked_path", "pickle_not_dict",
             "call_site_untracked", "positional_args", "starred_args", "state_untracked", "dict_method")


def _leaf_name(node):
    f = node.func
    return (f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else "").lower()


def _is_guard_test(test):
    s = ast.unparse(test)
    return bool(re.search(r"\bhasattr\s*\(", s) or re.search(r"\bgetattr\s*\(", s)
                or re.search(r"\bis\s+(not\s+None|None)\b", s))


def guarded_call(src, api):
    r"""守卫判定（AST，v3 起）：被测 API 的调用是否落在 try 体内 / 守卫条件体里——直接、或经一层脚本内
    辅助函数间接（调用在辅助函数体里、该辅助函数在守卫里被调用）、或位于"守卫条件 + 提前 return/raise"
    之后。不可解析返回 None。"""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None
    tgt = api.lower().rsplit(".", 1)[-1]
    parents = {}
    for n in ast.walk(tree):
        for ch in ast.iter_child_nodes(n):
            parents[ch] = n

    def scope(node, kinds):
        u = node
        while u in parents:
            u = parents[u]
            if isinstance(u, kinds):
                return u
        return None

    def enclosed(node):
        u = node
        while u in parents:
            u = parents[u]
            if isinstance(u, ast.Try) and u.handlers:
                return True
            if isinstance(u, ast.If) and _is_guard_test(u.test):
                return True
        return False

    def after_early_exit(node):
        """同一语句块里，调用之前是否有"守卫条件 + 块内以 return/raise/continue/break 结尾"的 if。"""
        blk = scope(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Module))
        body = blk.body if blk is not None else tree.body
        for st in body:
            if st is node or (node.lineno is not None and st.lineno is not None and st.lineno >= node.lineno):
                break
            if isinstance(st, ast.If) and _is_guard_test(st.test):
                last = st.body[-1] if st.body else None
                if isinstance(last, (ast.Return, ast.Raise, ast.Continue, ast.Break)):
                    return True
        return False

    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and _leaf_name(n) == tgt]
    if not calls:
        return False
    for c in calls:
        if enclosed(c) or after_early_exit(c):
            return True
        fn = scope(c, (ast.FunctionDef, ast.AsyncFunctionDef))
        if fn is not None:
            for n in ast.walk(tree):
                if (isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == fn.name
                        and (enclosed(n) or after_early_exit(n))):
                    return True
    return False


def canon(v):
    """值语义规范化：numpy 标量→python 标量，list↔tuple 递归归一。"""
    try:
        import numpy as _np
        if isinstance(v, (_np.integer,)):
            return int(v)
        if isinstance(v, (_np.floating,)):
            return float(v)
        if isinstance(v, (_np.bool_,)):
            return bool(v)
        if isinstance(v, _np.ndarray):
            return tuple(canon(x) for x in v.tolist())
    except Exception:
        pass
    if isinstance(v, (list, tuple, frozenset, set)):
        return tuple(canon(x) for x in v)
    return v


def err_params(err):
    """报错文本点名的参数名集合（含 Unrecognized keyword 列表）。"""
    s = set()
    for pat in [r"argument `(\w+)`", r"The `(\w+)` argument", r"The (\w+) value of",
                r"keyword `(\w+)`", r"for argument `(\w+)`"]:
        s |= set(re.findall(pat, err))
    m = re.search(r"Unrecognized keyword arguments passed to \w+: \{([^}]*)\}", err)
    if m:
        s |= set(re.findall(r"'(\w+)':", m.group(1)))
    return s


def unrecognized_params(err):
    """目标端报"Unrecognized keyword arguments"的参数=目标已不接受（真删/改名）。"""
    return set(re.findall(r"Unrecognized keyword arguments passed to \w+: \{'(\w+)':", err))


def accepted_by_target(api, k):
    """目标端（Keras 3.9）构造器是否仍接受关键字 k（显式参数，或 **kwargs 下的基类关键字）。"""
    P = K3P.get(api)
    if not P or not P.get("params"):
        return False
    return k in P["params"] or (P.get("var_kw") and k in BASE_KWARGS)


def find_p_path(src):
    try:
        tree = ast.parse(src)
    except SyntaxError:
        m = re.search(r"'([^']+\.p)'", src)
        return m.group(1) if m else None
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.endswith(".p"):
            return node.value
    return None


class _St:
    """一个字典变量的抽象键集状态（相对 pickle 原始绑定）。"""
    __slots__ = ("keys", "removed", "added", "writes", "dirty")

    def __init__(self, keys):
        self.keys = set(keys)
        self.removed = []
        self.added = {}
        self.writes = {}
        self.dirty = False   # 发生过不可解析的写入/删除 → 该状态此后不可信

    def clone(self):
        s = _St(self.keys)
        s.removed = list(self.removed)
        s.added = dict(self.added)
        s.writes = dict(self.writes)
        s.dirty = self.dirty
        return s

    def drop(self, k):
        if k in self.keys:
            self.keys.discard(k)
            self.removed.append(k)
            self.added.pop(k, None)

    def set(self, k, v):
        if k in self.keys:
            self.writes[k] = v
        elif k in self.removed:
            self.removed.remove(k)
            self.keys.add(k)
            self.writes[k] = v
        else:
            self.keys.add(k)
            self.added[k] = v


class _W:
    """按语句顺序做 may-analysis：凡追踪字典的不可解析流向都记 notes。"""

    def __init__(self, orig_keys, tree):
        self.tree = tree
        self.orig_keys = set(orig_keys)
        self.names = {}       # 变量名 → _St（None=由追踪字典派生但不可解析）
        self.litvars = {}     # 循环变量 → list[str] | None(动态)
        self.litassign = {}   # 模块级 name = <expr>（供字面量键集解析）
        self.notes = []
        self.parents = {}
        for n in ast.walk(tree):
            for ch in ast.iter_child_nodes(n):
                self.parents[ch] = n
        for st in tree.body:
            if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                self.litassign.setdefault(st.targets[0].id, st.value)

    def note(self, s):
        if s not in self.notes:
            self.notes.append(s)

    # ---- 字面量解析 ----
    def resolve_lit(self, e, depth=0):
        """表达式 → 字符串键集合（set）；解析不了 None。"""
        if depth > 6 or e is None:
            return None
        try:
            v = ast.literal_eval(e)
        except Exception:
            if isinstance(e, ast.Name) and e.id in self.litassign:
                return self.resolve_lit(self.litassign[e.id], depth + 1)
            if (isinstance(e, ast.Call) and isinstance(e.func, ast.Name)
                    and e.func.id in ("set", "frozenset", "list", "tuple") and len(e.args) == 1):
                return self.resolve_lit(e.args[0], depth + 1)
            return None
        if isinstance(v, str):
            return {v}
        if isinstance(v, (set, frozenset, list, tuple)):
            if not all(isinstance(x, str) for x in v):
                return None
            return set(v)
        if isinstance(v, dict):
            if not all(isinstance(x, str) for x in v):
                return None
            return set(v)
        return None

    def keylist(self, e):
        """下标/实参 → 键名列表；None=动态（不可解析）。"""
        if isinstance(e, ast.Constant) and isinstance(e.value, str):
            return [e.value]
        if isinstance(e, (ast.Tuple, ast.List, ast.Set)):
            out = []
            for x in e.elts:
                k = self.keylist(x)
                if k is None:
                    return None
                out += k
            return out
        if isinstance(e, ast.Name):
            if e.id in self.litvars:
                return self.litvars[e.id]
            ks = self.resolve_lit(e)
            return sorted(ks) if ks else None
        return None

    def val(self, e):
        """绑定值：字面量（或字面量赋值的变量）→ canon 值；其余 '?'（不可解析）。"""
        try:
            return canon(ast.literal_eval(e))
        except Exception:
            pass
        if isinstance(e, ast.Name) and e.id in self.litassign:
            try:
                return canon(ast.literal_eval(self.litassign[e.id]))
            except Exception:
                pass
        return "?"

    def refs_tracked(self, e):
        return any(isinstance(x, ast.Name) and x.id in self.names for x in ast.walk(e))

    def view_state(self, e):
        """表达式是否是 pickle 字典 / 其可解析视图。返回 _St；返回 "ESCAPE"=引用了追踪字典但不是可解析视图；
        None=与追踪字典无关。"""
        if isinstance(e, ast.Call):
            fs = ast.unparse(e.func)
            if fs in ("pickle.load", "load") or fs.endswith(".load") and "pickle" in fs:
                return _St(self.orig_keys)
            if isinstance(e.func, ast.Name) and e.func.id == "dict" and len(e.args) == 1 and not e.keywords:
                v = self.view_state(e.args[0])
                return v.clone() if isinstance(v, _St) else v
            if (isinstance(e.func, ast.Attribute) and e.func.attr in ("copy", "deepcopy") and len(e.args) == 1
                    and isinstance(e.func.value, ast.Name) and e.func.value.id == "copy"):
                v = self.view_state(e.args[0])
                return v.clone() if isinstance(v, _St) else v
            if (isinstance(e.func, ast.Attribute) and e.func.attr == "copy" and not e.args
                    and isinstance(e.func.value, ast.Name) and e.func.value.id in self.names):
                v = self.names.get(e.func.value.id)
                return v.clone() if isinstance(v, _St) else "ESCAPE"
        if isinstance(e, ast.Name) and e.id in self.names:
            v = self.names.get(e.id)
            return v if isinstance(v, _St) else "ESCAPE"
        if isinstance(e, ast.DictComp):
            base = None
            for x in ast.walk(e):
                if isinstance(x, ast.Name) and x.id in self.names:
                    base = self.names.get(x.id)
                    break
            if not isinstance(base, _St):
                return "ESCAPE" if (base is None and self.refs_tracked(e)) else None
            keep, ns = self.filter_keys(e, base)
            for n in ns:
                self.note(n)
            if keep is None:
                return "ESCAPE"
            s = base.clone()
            for k in list(s.keys):
                if k not in keep:
                    s.drop(k)
            return s
        if isinstance(e, ast.Dict):
            merged = None
            for k, v in zip(e.keys, e.values):
                if k is None:
                    vs = self.view_state(v)
                    if not isinstance(vs, _St):
                        return "ESCAPE"
                    if merged is None:
                        merged = vs.clone()
                    else:
                        for kk in vs.keys:
                            if kk not in merged.keys:
                                merged.set(kk, vs.added.get(kk, "?"))
                else:
                    if merged is None:
                        merged = _St(())      # 纯字面量构造：与 pickle 无关
                    try:
                        kk = canon(ast.literal_eval(k))
                    except Exception:
                        return "ESCAPE"
                    merged.set(kk, self.val(v))
            if merged is not None:
                return merged
            return None
        if self.only_value_reads(e):
            return None      # 标量值读取（x = data['k'] / data.get('k', d)）：不是字典视图，也不是逃逸
        return "ESCAPE" if self.refs_tracked(e) else None

    def only_value_reads(self, e):
        """表达式里对追踪字典的引用是否全部是值读取（下标读 / get / items / keys / values）。"""
        for x in ast.walk(e):
            if not (isinstance(x, ast.Name) and x.id in self.names and isinstance(x.ctx, ast.Load)):
                continue
            p = self.parents.get(x)
            if isinstance(p, ast.Subscript) and p.value is x:
                continue
            if isinstance(p, ast.Attribute) and p.value is x:
                gp = self.parents.get(p)
                if isinstance(gp, ast.Call) and gp.func is p and p.attr in ("get", "items", "keys", "values"):
                    continue
            return False
        return True

    def filter_keys(self, comp, st):
        """{k: v for k, v in S.items() if cond}：返回 (保留键集 | None, notes)。None=条件不可解析。"""
        if len(comp.generators) != 1:
            return None, ["dictcomp_nested"]
        gen = comp.generators[0]
        tg = gen.target
        names = [x.id for x in (tg.elts if isinstance(tg, ast.Tuple) else [tg]) if isinstance(x, ast.Name)]
        if len(names) != 2:
            return None, ["dictcomp_transform"]
        k, v = names
        if not (isinstance(comp.key, ast.Name) and comp.key.id == k
                and isinstance(comp.value, ast.Name) and comp.value.id == v):
            return None, ["dictcomp_transform"]
        keep, drop = set(st.keys), set()
        for cond in gen.ifs:
            r = self.cond_keys(cond, k)
            if r is None:
                return None, ["dictcomp_dynamic"]
            kind, keys = r
            if kind in ("in", "eq"):
                keep &= keys
            else:
                drop |= keys
        return keep - drop, ["dictcomp_filter"]

    def cond_keys(self, cond, k):
        if not isinstance(cond, ast.Compare) or len(cond.ops) != 1:
            return None
        left, op, right = cond.left, cond.ops[0], cond.comparators[0]
        if not (isinstance(left, ast.Name) and left.id == k):
            return None
        keys = self.resolve_lit(right)
        if keys is None:
            return None
        if isinstance(op, ast.In):
            return ("in", keys)
        if isinstance(op, ast.NotIn):
            return ("notin", keys)
        if isinstance(op, ast.Eq) and len(keys) == 1:
            return ("eq", keys)
        if isinstance(op, ast.NotEq) and len(keys) == 1:
            return ("neq", keys)
        return None

    # ---- 语句 ----
    def stmts(self, body):
        for st in body:
            self.stmt(st)

    def stmt(self, st):
        if isinstance(st, ast.Assign):
            self.assign(st)
        elif isinstance(st, ast.AnnAssign):
            if st.value is not None:
                self.assign_to(st.target, st.value)
        elif isinstance(st, ast.AugAssign):
            self.augassign(st)
        elif isinstance(st, ast.Delete):
            self.delete(st)
        elif isinstance(st, (ast.For, ast.AsyncFor)):
            self.scan(st.iter)
            if isinstance(st.target, ast.Name):
                ks = self.resolve_lit(st.iter)
                self.litvars[st.target.id] = sorted(ks) if ks else None
            elif isinstance(st.target, (ast.Tuple, ast.List)):
                for x in st.target.elts:
                    if isinstance(x, ast.Name):
                        self.litvars[x.id] = None
            self.stmts(st.body)
            self.stmts(st.orelse)
            if isinstance(st.target, ast.Name):
                self.litvars.pop(st.target.id, None)
            elif isinstance(st.target, (ast.Tuple, ast.List)):
                for x in st.target.elts:
                    if isinstance(x, ast.Name):
                        self.litvars.pop(x.id, None)
        elif isinstance(st, (ast.If, ast.While)):
            self.scan(st.test)
            self.stmts(st.body)
            self.stmts(st.orelse)
        elif isinstance(st, ast.Try) or st.__class__.__name__ == "TryStar":
            self.stmts(st.body)
            for h in st.handlers:
                self.stmts(h.body)
            self.stmts(st.orelse)
            self.stmts(st.finalbody)
        elif isinstance(st, (ast.With, ast.AsyncWith)):
            for it in st.items:
                self.scan(it.context_expr)
            self.stmts(st.body)
        elif isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for d in st.decorator_list:
                self.scan(d)
            for d in list(st.args.defaults) + [d for d in st.args.kw_defaults if d is not None]:
                self.scan(d)
            self.stmts(st.body)
        elif isinstance(st, ast.ClassDef):
            for d in st.decorator_list + list(st.bases) + [k.value for k in st.keywords if k.value]:
                self.scan(d)
            self.stmts(st.body)
        else:
            self.scan(st)

    def assign(self, st):
        for t in st.targets:
            self.assign_to(t, st.value)

    def assign_to(self, t, value):
        if isinstance(t, ast.Name):
            vs = self.view_state(value)
            had = t.id in self.names
            if isinstance(vs, _St):
                self.names[t.id] = vs
            elif vs == "ESCAPE":
                self.note("rebind_escape:" + t.id)
                self.names[t.id] = None
            else:
                if had and self.names.get(t.id) is not None:
                    self.note("rebind_literal:" + t.id)   # 追踪字典被整体替换成新构造的字典
                self.names.pop(t.id, None)
            self.scan(value)
        elif isinstance(t, ast.Subscript):
            if isinstance(t.value, ast.Name) and t.value.id in self.names:
                st = self.names.get(t.value.id)
                if not isinstance(st, _St):
                    return
                ks = self.keylist(t.slice)
                if ks is None:
                    self.note("dyn_key_write")
                    st.dirty = True
                else:
                    for k in ks:
                        st.set(k, self.val(value))
            else:
                self.scan(t.slice)
                self.scan(t.value)
            self.scan(value)
        elif isinstance(t, ast.Starred):
            self.assign_to(t.value, value)
        elif isinstance(t, (ast.Tuple, ast.List)):
            if self.refs_tracked(value):
                self.note("escape_unpack:" + ast.unparse(value)[:40])
            for x in t.elts:
                if isinstance(x, ast.Name):
                    self.names.pop(x.id, None)
                    self.litassign.pop(x.id, None)
            self.scan(value)
        elif isinstance(t, ast.Attribute):
            self.scan(t)
            self.scan(value)
        else:
            self.scan(t)
            self.scan(value)

    def augassign(self, st):
        t = st.target
        if isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) and t.value.id in self.names:
            s = self.names.get(t.value.id)
            if not isinstance(s, _St):
                return
            ks = self.keylist(t.slice)
            if ks is None:
                self.note("dyn_key_write")
                s.dirty = True
            else:
                for k in ks:
                    s.set(k, "?")
        elif isinstance(t, ast.Name) and t.id in self.names:
            s = self.names.get(t.id)
            if not isinstance(s, _St):
                return
            try:
                upd = ast.literal_eval(st.value) if isinstance(st.op, ast.BitOr) else None
            except Exception:
                upd = None
            if isinstance(upd, dict):       # data |= {...}
                for k, v in upd.items():
                    s.set(k, canon(v))
            else:
                self.note("update_nonliteral")
                s.dirty = True
        else:
            self.scan(st)

    def delete(self, st):
        for t in st.targets:
            if isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) and t.value.id in self.names:
                s = self.names.get(t.value.id)
                if not isinstance(s, _St):
                    continue
                ks = self.keylist(t.slice)
                if ks is None:
                    self.note("dyn_key_del")
                    s.dirty = True
                else:
                    for k in ks:
                        s.drop(k)
            elif isinstance(t, ast.Name):
                self.names.pop(t.id, None)
            else:
                self.scan(t)

    # ---- 表达式 ----
    def scan(self, e):
        if e is None:
            return
        if isinstance(e, ast.Call):
            self.call(e)
        elif isinstance(e, ast.Name):
            self.use_name(e)
        elif isinstance(e, ast.Lambda):
            if self.refs_tracked(e.body):
                self.note("escape_lambda")
        elif isinstance(e, ast.DictComp) or isinstance(e, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            for x in ast.walk(e):
                if isinstance(x, ast.Call):
                    self.call(x)
                elif isinstance(x, ast.Name):
                    self.use_name(x)
        else:
            for ch in ast.iter_child_nodes(e):
                self.scan(ch)

    def call(self, node):
        f = node.func
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in self.names \
                and isinstance(self.names.get(f.value.id), _St):
            s = self.names[f.value.id]
            if f.attr == "pop":
                ks = self.keylist(node.args[0]) if node.args else None
                if ks is None:
                    self.note("dyn_key_pop")
                    s.dirty = True
                else:
                    for k in ks:
                        s.drop(k)
            elif f.attr == "setdefault":
                ks = self.keylist(node.args[0]) if node.args else None
                if ks is None:
                    self.note("dyn_key_setdefault")
                    s.dirty = True
                else:
                    for k in ks:
                        if k not in s.keys:
                            s.set(k, self.val(node.args[1]) if len(node.args) > 1 else "?")
            elif f.attr == "update":
                if len(node.args) == 1 and not node.keywords:
                    try:
                        upd = ast.literal_eval(node.args[0])
                    except Exception:
                        upd = None
                    if isinstance(upd, dict):
                        for k, v in upd.items():
                            s.set(k, canon(v))
                    else:
                        self.note("update_nonliteral")
                        s.dirty = True
                else:
                    self.note("update_nonliteral")
                    s.dirty = True
            elif f.attr == "clear":
                for k in list(s.keys):
                    s.drop(k)
            elif f.attr in ("items", "keys", "values", "get", "copy", "__contains__", "__getitem__"):
                pass    # 只读
            else:
                self.note("dict_method:" + f.attr)
                s.dirty = True
            for a in node.args:
                self.scan(a)
            for kw in node.keywords:
                self.scan(kw.value)
            return
        else:
            self.scan(f)
        if any(isinstance(a, ast.Starred) for a in node.args):
            for a in node.args:
                if isinstance(a, ast.Starred) and isinstance(a.value, ast.Name) and a.value.id in self.names:
                    self.note("escape_starred")
        for a in node.args:
            self.scan(a)
        for kw in node.keywords:
            self.scan(kw.value)

    def use_name(self, node):
        if not (isinstance(node.ctx, ast.Load) and node.id in self.names):
            return
        p = self.parents.get(node)
        if p is None:
            return
        if isinstance(p, ast.Call):
            if p.func is node:
                self.note("escape_call_dict")
                return
            callee = ast.unparse(p.func).lower()
            if callee in READ_ONLY or callee in COPY_FUNCS:
                return    # 只读使用；拷贝函数由 assign 的 view_state 判定是否为合法视图
            self.note("data_to_call:" + callee[:40])
            return
        if isinstance(p, ast.Attribute):
            gp = self.parents.get(p)
            if isinstance(gp, ast.Call) and gp.func is p:
                return    # 方法调用由 call() 处理
            self.note("escape_attr:" + p.attr)
            return
        if isinstance(p, ast.Subscript):
            return       # 值读取（赋值目标由 assign 处理）
        if isinstance(p, ast.Dict):
            if any(k is None and v is node for k, v in zip(p.keys, p.values)):
                return    # {**data}：由 view_state 处理
            self.note("escape_dict_literal")
            return
        if isinstance(p, (ast.Tuple, ast.List, ast.Set)):
            self.note("escape_container")
            return
        if isinstance(p, ast.comprehension) and p.iter is node:
            return    # for k in data（推导式）
        if isinstance(p, ast.For) and p.iter is node:
            return    # for k in data
        if isinstance(p, ast.Compare):
            return
        if isinstance(p, (ast.Assign, ast.AnnAssign, ast.keyword)) and getattr(p, "value", None) is node:
            return    # 赋值/关键字实参：由 assign 与调用点解析处理
        if isinstance(p, ast.FormattedValue):
            return
        if isinstance(p, (ast.Return, ast.Expr, ast.Yield, ast.YieldFrom)):
            self.note("escape_return")
            return
        if isinstance(p, (ast.UnaryOp, ast.IfExp, ast.If, ast.While, ast.BoolOp)):
            return
        self.note("escape_other")


def callee_rebind_evidence(tree, leaf):
    """候选是否重绑定了被调 callee（属性赋值/setattr=对全路径调用也生效；模块级 def/class/同名赋值/
    import-as=仅对裸名调用生效）。leaf 为小写；比较不分大小写。"""
    attr, name = [], []
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Attribute) and t.attr.lower() == leaf:
                    attr.append("attr_assign:" + ast.unparse(t)[:60])
                elif isinstance(t, ast.Name) and t.id.lower() == leaf:
                    name.append("name_assign:" + leaf)
        elif isinstance(n, (ast.AnnAssign, ast.AugAssign)):
            t = n.target
            if isinstance(t, ast.Attribute) and t.attr.lower() == leaf:
                attr.append("attr_assign:" + ast.unparse(t)[:60])
            elif isinstance(t, ast.Name) and t.id.lower() == leaf:
                name.append("name_assign:" + leaf)
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "setattr" and len(n.args) >= 2:
            a1 = n.args[1]
            if isinstance(a1, ast.Constant) and isinstance(a1.value, str) and a1.value.lower() == leaf:
                attr.append("setattr:" + leaf)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name.lower() == leaf:
            name.append("def:" + leaf)
        elif isinstance(n, ast.ImportFrom):
            for al in n.names:
                if (al.asname or al.name).lower() == leaf:
                    name.append("import_as:" + leaf)
    return attr, name


def judge(api, orig_err, cand_src, orig_src=None):
    """返回 (verdictA, verdictB, detail)。orig_src 可选：给出时核对被测 API 的调用次数是否变化。"""
    leaf = api.rsplit(".", 1)[-1].lower()
    item_ok_keys = SRC_DEF.get(api) or {}
    if isinstance(item_ok_keys, dict) and "__error__" in item_ok_keys:
        item_ok_keys = {}
    p = find_p_path(cand_src)
    det = {"removed": [], "added": {}, "writes": {}, "notes": [], "dyn": []}
    if not p or not os.path.exists(p):
        det["notes"] = ["untracked_path"]
        det["dyn"] = ["untracked_path"]
        return "untracked", "untracked", det
    okw = pickle.load(open(p, "rb"))
    if not isinstance(okw, dict):
        det["notes"] = det["dyn"] = ["pickle_not_dict"]
        return "untracked", "untracked", det
    try:
        tree = ast.parse(cand_src)
    except SyntaxError:
        det["notes"] = det["dyn"] = ["syntax_error"]
        return "untracked", "untracked", det
    # api_ok：候选脚本里 API 调用名交集（与 harness.cedar_preserved 同式）
    try:
        def apis(txt):
            return {ast.unparse(n.func).lower().rsplit(".", 1)[-1]
                    for n in ast.walk(ast.parse(txt)) if isinstance(n, ast.Call)}
        api_ok = bool(apis(cand_src) & {leaf})
    except SyntaxError:
        api_ok = False
    det["api_ok"] = api_ok
    if not api_ok:
        return "not_preserved", "not_preserved", det
    eparams = err_params(orig_err)
    unrec = unrecognized_params(orig_err)
    attr_ev, name_ev = callee_rebind_evidence(tree, leaf)
    tested = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and _leaf_name(n) == leaf]
    bare = any(isinstance(n.func, ast.Name) for n in tested)
    rebind = attr_ev or (name_ev if bare else [])
    det["callee_rebound"] = rebind
    det["n_tested_calls"] = len(tested)
    if orig_src is not None:
        try:
            n_orig = sum(1 for n in ast.walk(ast.parse(orig_src)) if isinstance(n, ast.Call) and _leaf_name(n) == leaf)
        except SyntaxError:
            n_orig = None
        det["n_orig_calls"] = n_orig
        if n_orig is not None and n_orig != len(tested):
            W0_notes_later = True
        else:
            W0_notes_later = False
    else:
        W0_notes_later = False
    W = _W(okw.keys(), tree)
    tested_sorted = sorted(tested, key=lambda n: (n.lineno or 0, n.col_offset or 0))
    # may-analysis：整树按语句顺序走一遍（任何路径上的变异都算数），再对每个被测调用点解析实参；
    # 多个调用点取并集（任一调用点缺键=删除、任一调用点多键=新增），且每个调用点都必须可解析。
    W.stmts(tree.body)
    if W0_notes_later:
        W.note("call_count_changed")
    ok_states = []
    for tc in tested_sorted:
        issues = []
        if any(isinstance(a, ast.Starred) for a in tc.args):
            issues.append("starred_args")
        if len(tc.args) > 0:
            issues.append("positional_args")
        stars = [kw for kw in tc.keywords if kw.arg is None]
        explicit = [kw for kw in tc.keywords if kw.arg is not None]
        st = None
        if len(stars) > 1:
            issues.append("call_site_untracked")
        elif len(stars) == 1:
            vs = W.view_state(stars[0].value)
            if not isinstance(vs, _St):
                issues.append("call_site_untracked")
            else:
                st = vs.clone()
        else:
            st = _St(okw.keys())
            names = {kw.arg for kw in explicit}
            for k in list(st.keys):
                if k not in names:
                    st.drop(k)
        if st is not None:
            for kw in explicit:
                st.set(kw.arg, W.val(kw.value))
            if st.dirty:
                issues.append("state_untracked")
        for x in issues:
            W.note(x)
        if not issues and st is not None:
            ok_states.append(st)
    dyn = [x for x in W.notes if x.startswith(DYN_NOTES)]
    det["notes"] = list(W.notes)
    det["dyn"] = dyn
    if not ok_states:
        det.update({"A_rm_ok": False, "B_rm_ok": False, "err_params": sorted(eparams), "alias_hits": []})
        return "not_preserved", "not_preserved", det
    removed = [k for k in okw if any(k not in s.keys for s in ok_states)]
    added, writes = {}, {}
    for s in ok_states:
        for k, v in s.added.items():
            added[k] = "?" if (k in added and added[k] != v) else added.get(k, v)
        for k, v in s.writes.items():
            writes[k] = "?" if (k in writes and writes[k] != v) else writes.get(k, v)
    gone = {k: (k in unrec) or (k not in eparams and not accepted_by_target(api, k)) for k in removed}
    det.update({"removed": removed, "added": added, "writes": writes, "rm_gone": gone})
    # removed 判定
    A_rm_ok = all(canon(okw.get(k)) == canon(item_ok_keys.get(k)) for k in removed)
    # Contract 的删除：报错点名 ∧（目标已不接受该参数 ∨ 被删值本来就是源端默认）——
    # 删掉目标仍接受、仅值越界的参数=落回默认值=改值（论文 §3.3/§6.4：值域违例只能拒修）
    B_rm_ok = all(k in eparams and (gone[k] or canon(okw.get(k)) == canon(item_ok_keys.get(k)))
                  for k in removed)
    # added 判定：源端默认精确恢复 / 别名迁移（removed 旧名 → added 新名）
    def add_ok(k, v):
        return k in item_ok_keys and canon(v) == canon(item_ok_keys[k])
    A_ad_ok = all(add_ok(k, v) for k, v in added.items())
    alias_hits = {(old, new) for old in removed for new in added if ALIAS_OK.get(old) == new}

    def alias_ok(k, v):
        # 别名迁移的新键值必须等于被删旧键的值
        return any(new == k and canon(v) == canon(okw.get(old)) for (old, new) in alias_hits)
    B_ad_ok = all(add_ok(k, v) or alias_ok(k, v) for k, v in added.items())
    # writes：A、B 全禁（论文 §3.2/§3.3：no surviving binding's value changes）；不可追踪流向同禁
    w_ok = not writes and not dyn
    shim = bool(rebind) and leaf in SHIM_OK
    vA = "preserved" if (A_rm_ok and A_ad_ok and w_ok and not rebind) else "not_preserved"
    vB = "preserved" if (B_rm_ok and B_ad_ok and w_ok and (not rebind or shim)) else "not_preserved"
    det.update({"A_rm_ok": A_rm_ok, "B_rm_ok": B_rm_ok, "A_ad_ok": A_ad_ok, "B_ad_ok": B_ad_ok,
                "err_params": sorted(eparams), "alias_hits": sorted(alias_hits), "shim_whitelisted": shim})
    return vA, vB, det


def judge_item(it, cand_src):
    """按语料条目审判（自动带上原始脚本以核对被测 API 调用次数）。"""
    try:
        orig_src = open(it["src"], encoding="utf-8").read()
    except Exception:
        orig_src = None
    return judge(it["api"], it["err"], cand_src, orig_src)


def cand_file(arm, key, rec):
    iid = key[2:]
    it = ITEMS.get(iid)
    if not it:
        return None
    stem = iid.replace("|", "_")
    if arm == "A":
        n = rec.get("attempts_used") or 1
        for f in [os.path.join(TA, "out_a", f"{stem}_a{n}.py")]:
            if os.path.exists(f):
                return f
        return None
    if arm == "B":
        f = os.path.join(B_REPAIRED, it["api"], it["base"] + ".py")
        return f if os.path.exists(f) else None
    if arm == "C":
        atts = [a for a in rec.get("attempts", []) if a.get("status") == "ok"]
        if not atts:
            # EAGLE 段 C 臂规则先吃路径（无 attempts 字段）：out_c 无文件→repaired
            f = os.path.join(B_REPAIRED, it["api"], it["base"] + ".py")
            return f if os.path.exists(f) else None
        n = atts[-1]["att"]
        f = os.path.join(TA, "out_c", f"{stem}_a{n}.py")
        return f if os.path.exists(f) else None
    return None


def main():
    out = {}
    for key, rec in RES.items():
        if "|muffin|" in key:
            continue
        arm = key[0]
        if arm == "D":
            continue  # 按构造 preserved=0，搬运
        iid = key[2:]
        it = ITEMS.get(iid)
        if not it:
            continue
        ok_atts = any(a.get("status") == "ok" for a in rec.get("attempts", []))
        if not (rec.get("runs") or ok_atts):
            continue  # 候选从未跑通，无保意图判定意义
        cf = cand_file(arm, key, rec)
        if not cf:
            out[key] = {"verdictA": "no_cand", "verdictB": "no_cand"}
            continue
        try:
            vA, vB, det = judge_item(it, open(cf, encoding="utf-8").read())
        except Exception as e:
            vA, vB, det = "error", "error", {"err": f"{type(e).__name__}: {e}"[:200]}
        out[key] = {"verdictA": vA, "verdictB": vB, "cand": cf,
                    "seg": "new" if iid.startswith("cedarb|") else "eagle", **det}
        print(f"[{key}] A={vA} B={vB} rm={det.get('removed')} ad={det.get('added')}", flush=True)
    json.dump(out, open(os.path.join(TA, "threearm_posthoc_v22.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    # 聚合
    print("\n===== POSTHOC v4 SUMMARY =====", flush=True)
    for seg in ["eagle", "new"]:
        for arm in "ABC":
            rs = [v for k, v in out.items() if k.startswith(arm + "|") and v.get("seg") == seg]
            n = len(rs)
            if not n:
                continue
            pa = sum(1 for v in rs if v["verdictA"] == "preserved")
            pb = sum(1 for v in rs if v["verdictB"] == "preserved")
            print(f"{seg} {arm}: n={n} strictA={pa}({pa/n*100:.0f}%) contractB={pb}({pb/n*100:.0f}%)",
                  flush=True)


if __name__ == "__main__":
    main()
