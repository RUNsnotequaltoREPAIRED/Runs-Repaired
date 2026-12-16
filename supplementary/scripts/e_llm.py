# -*- coding: utf-8 -*-
r"""补实验 LLM 客户端（1213）：绕过 cc-switch，直连当前供应商上游（coding plan anthropic 口），
显式 model=glm-5.3。

为什么直连：cc-switch 把请求里的非 Claude 模型名改写为 ANTHROPIC_MODEL（1213 实测：
请求 glm-5.3 → 回显 glm-5.2），10 月实验用的是 glm-5.3，混模型不可比；直连上游同一端点
则如实回显 glm-5.3（带 thinking 块，与 10 月服务形态一致）。不改 cc-switch 配置，
不影响用户其他窗口。

key 运行时从 cc-switch 库只读读取，不落盘、不打印、不进任何产物。
每次调用一条 JSONL 台账（回显模型/usage/stop_reason/思考字数/耗时/HTTP 状态）。
"""
import json, sqlite3, sys, threading, time, urllib.error, urllib.request

DB = r"<HOME>/.cc-switch\cc-switch.db"
CALLS = r".\threearm\e_calls_1213.jsonl"
MODEL = "glm-5.3"
_LOGLOCK = threading.Lock()


class QuotaExhausted(Exception):
    """1310：套餐额度用完（周/月上限），批次应干净退出、可续跑。"""


class LLMError(Exception):
    pass


def _load_current():
    db = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    row = db.execute("SELECT settings_config FROM providers WHERE is_current=1 AND app_type='claude'").fetchone()
    env = json.loads(row[0]).get("env", {})
    return env["ANTHROPIC_BASE_URL"].rstrip("/"), env["ANTHROPIC_AUTH_TOKEN"]


def quota():
    """只读 GET：返回 (5h 已用点, 5h 总点, 周已用点, 周总点)。失败返回 None。"""
    try:
        base, key = _load_current()
        req = urllib.request.Request("https://open.bigmodel.cn/api/monitor/usage/quota/limit",
                                     headers={"Authorization": key, "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=20) as r:
            lim = json.loads(r.read().decode("utf-8"))["data"]["limits"]
        w = sorted(lim, key=lambda l: l.get("nextResetTime") or 0)
        return (w[0]["currentValue"], w[0]["usage"], w[1]["currentValue"], w[1]["usage"])
    except Exception as e:
        return None


def _log(rec):
    with _LOGLOCK:
        with open(CALLS, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def call(system, user, max_tokens=1500, temperature=0.2, timeout=600, retries=3,
         thinking=None, tag=None):
    """直连上游一次调用。返回 dict：text / usage / model / stop_reason / thinking_chars / llm_s。
    thinking=None → 端点默认（推理开）；thinking='disabled' → body 带 {"type":"disabled"}。
    429/5xx 指数退避重试；1310 抛 QuotaExhausted；重试耗尽抛 LLMError。"""
    base, key = _load_current()
    served_key = key[:6] + "..." + key[-4:]  # 仅掩码入台账：1213 用户中途换过 key，按 key 留痕
    body = {"model": MODEL, "max_tokens": max_tokens, "temperature": temperature,
            "system": system, "messages": [{"role": "user", "content": user}]}
    if thinking == "disabled":
        body["thinking"] = {"type": "disabled"}
    data = json.dumps(body).encode("utf-8")
    last = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(base + "/v1/messages", data=data, method="POST", headers={
            "Content-Type": "application/json", "Authorization": f"Bearer {key}",
            "x-api-key": key, "anthropic-version": "2023-06-01"})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                resp = json.loads(r.read().decode("utf-8"))
            blocks = resp.get("content") or []
            text = "".join(b.get("text", "") for b in blocks
                           if isinstance(b, dict) and b.get("type") == "text")
            th = sum(len(b.get("thinking", "")) for b in blocks
                     if isinstance(b, dict) and b.get("type") == "thinking")
            out = {"text": text.strip(), "usage": resp.get("usage", {}), "model": resp.get("model"),
                   "stop_reason": resp.get("stop_reason"), "thinking_chars": th,
                   "n_blocks": len(blocks), "llm_s": round(time.time() - t0, 1), "http": 200}
            _log({"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "tag": tag, "model_req": MODEL,
                  "max_tokens": max_tokens, "thinking": thinking, "served_key": served_key,
                  **{k: v for k, v in out.items() if k != "text"},
                  "text_chars": len(out["text"])})
            return out
        except urllib.error.HTTPError as e:
            raw = e.read().decode("utf-8", "replace")
            code = None
            try:
                j = json.loads(raw)
                code = j.get("code") if isinstance(j, dict) else None
            except Exception:
                pass
            last = f"HTTP {e.code} code={code} {raw[:200]}"
            _log({"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "tag": tag, "model_req": MODEL,
                  "max_tokens": max_tokens, "thinking": thinking, "http": e.code, "api_code": code,
                  "served_key": served_key, "err": raw[:300], "llm_s": round(time.time() - t0, 1)})
            if code == 1310:
                raise QuotaExhausted(last)
            if e.code == 400 and attempt >= 1:
                break
        except Exception as e:  # 超时/断连
            last = f"{type(e).__name__}: {e}"
            _log({"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "tag": tag, "model_req": MODEL,
                  "max_tokens": max_tokens, "thinking": thinking, "http": None, "err": last,
                  "llm_s": round(time.time() - t0, 1)})
        time.sleep(min(20 * (attempt + 1), 60))
    raise LLMError(f"LLM call failed after {retries + 1} tries: {last}")


def strip_code_fence(text):
    r"""与 threearm/llm.py 同义：取最长的 ``` 围栏块。"""
    import re
    blocks = re.findall(r"```(?:python|json)?\s*(.*?)```", text, re.DOTALL)
    if blocks:
        return max(blocks, key=len).strip()
    return text.strip()
