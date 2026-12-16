# -*- coding: utf-8 -*-
"""调用台账汇总（只读 e_calls_1213.jsonl）：按 tag 前缀（实验:条件:轴）统计调用数/错误/延迟/点数。"""
import json, sys, re, collections, statistics

sys.stdout.reconfigure(encoding="utf-8")
P = r".\threearm\e_calls_1213.jsonl"
rows = [json.loads(l) for l in open(P, encoding="utf-8") if l.strip()]
agg = collections.defaultdict(list)
for r in rows:
    tag = (r.get("tag") or "?").split(":")
    key = ":".join(tag[:3]) if tag[0] != "pilot" else "pilot:" + tag[1]
    agg[key].append(r)
print(f"{'tag':28s} {'n':>5s} {'err':>4s} {'in':>6s} {'out':>6s} {'outMAX':>6s} {'cr':>5s} {'s_med':>6s} {'s_max':>6s} {'tok/call':>8s} {'stop':>10s}")
for k in sorted(agg):
    rs = agg[k]
    ok = [r for r in rs if r.get("http") == 200]
    er = [r for r in rs if r.get("http") != 200]
    if not ok:
        print(f"{k:28s} {len(rs):5d} {len(er):4d}  (no ok calls)")
        continue
    tok = [(r.get("usage") or {}).get("input_tokens", 0) + (r.get("usage") or {}).get("output_tokens", 0)
           + (r.get("usage") or {}).get("cache_read_input_tokens", 0) for r in ok]
    st = collections.Counter(r.get("stop_reason") for r in ok)
    print(f"{k:28s} {len(rs):5d} {len(er):4d} "
          f"{statistics.median((r['usage'].get('input_tokens', 0) for r in ok)):6.0f} "
          f"{statistics.median((r['usage'].get('output_tokens', 0) for r in ok)):6.0f} "
          f"{max((r['usage'].get('output_tokens', 0) for r in ok)):6d} "
          f"{statistics.median((r['usage'].get('cache_read_input_tokens', 0) for r in ok)):5.0f} "
          f"{statistics.median(r.get('llm_s', 0) for r in ok):6.1f} {max(r.get('llm_s', 0) for r in ok):6.1f} "
          f"{statistics.median(tok):8.0f} {str(dict(st)):>10s}")
tot_ok = [r for r in rows if r.get("http") == 200]
tot_tok = sum((r["usage"].get("input_tokens", 0) + r["usage"].get("output_tokens", 0)
               + r["usage"].get("cache_read_input_tokens", 0)) for r in tot_ok)
print(f"\ntotal calls={len(rows)} ok={len(tot_ok)} tokens(all)={tot_tok:,} "
      f"tokens(in+out)={sum((r['usage'].get('input_tokens', 0) + r['usage'].get('output_tokens', 0)) for r in tot_ok):,}")
errs = [r for r in rows if r.get("http") != 200]
if errs:
    print("errors:", collections.Counter((r.get("http"), r.get("api_code")) for r in errs))
    for r in errs[:5]:
        print("  ", r.get("ts"), r.get("tag"), r.get("http"), (r.get("err") or "")[:160])
