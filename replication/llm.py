# -*- coding: utf-8 -*-
"""三臂实验 LLM 客户端：走 cc-switch 本机通道（127.0.0.1:15721 → 上游 GLM-5.3）。
Anthropic Messages 格式，token=PROXY_MANAGED 占位符（真 key 由 cc-switch 托管）。"""
import json, time, urllib.request, urllib.error

BASE = "http://127.0.0.1:15721/v1/messages"
MODEL = "claude-opus-4-8[1M]"   # Opus 槽位名，cc-switch 重写为当前上游（今天=glm-5.3）
TOKEN = "PROXY_MANAGED"


def call_llm(system, user, max_tokens=2000, temperature=0.2, timeout=300, retries=2):
    """返回 (text, usage, echoed_model)。失败重试，最终抛异常。"""
    body = {
        "model": MODEL,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "system": system,
        "messages": [{"role": "user", "content": user}],
    }
    last = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(
            BASE, data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {TOKEN}",
                     "anthropic-version": "2023-06-01",
                     "content-type": "application/json"},
            method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                resp = json.loads(r.read().decode())
            text = "".join(b.get("text", "") for b in resp.get("content", [])
                           if isinstance(b, dict) and b.get("type") == "text")
            return text.strip(), resp.get("usage", {}), resp.get("model", "?")
        except Exception as e:  # noqa
            last = e
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"LLM call failed after {retries + 1} tries: {last}")


def strip_code_fence(text):
    """剥离 ```python ... ``` 围栏（沿基线 clean_gpt_code 语义）。"""
    import re
    blocks = re.findall(r"```(?:python|json)?\s*(.*?)```", text, re.DOTALL)
    if blocks:
        return max(blocks, key=len).strip()
    return text.strip()
