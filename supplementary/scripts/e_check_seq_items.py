# -*- coding: utf-8 -*-
"""零 LLM：E2 顺序段件集核对（规则候选重放仍失败的件）。"""
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, r".\threearm")
import e_run as E

k, f, t = E.keras_seq_items(), E.tf_seq_items(), E.torch_seq_items()
print(f"keras seq items={len(k)}: " + ", ".join(f"{i['id']} (rule cand={i['src'].split(chr(92))[-1][:14]}, err[:70]={i['err'][-70:]!r})" for i in k))
print(f"tf seq items={len(f)}: " + ", ".join(i["id"] for i in f))
for i in f:
    print(f"   {i['id']}: cand={i['src']} | err tail={i['err'][-110:]!r}")
print(f"torch seq items={len(t)}")
