# Environment: LLM channels used by the arms

LLM calls go through one channel per model:

| Condition | Model (request name -> as served) | Channel | Code |
|---|---|---|---|
| Free-form arm (primary), contract-arm proposer, cluster generation | slot name `claude-opus-4-8[1M]` -> upstream GLM-5.3 | a local proxy speaking the Anthropic Messages format (`http://127.0.0.1:15721/v1/messages`) that forwards to the vendor and rewrites the request's slot name to its configured upstream | `replication/llm.py` (`PROXY_MANAGED` is a placeholder, not a credential) |
| Free-form arm, model swap 1 | GLM-4.6 | vendor API `open.bigmodel.cn` | `replication/arm_a_m2.py` (key redacted) |
| Free-form arm, model swap 2 | DeepSeek V4.1-Flash (request name `deepseek-flash`) | vendor API `api.deepseek.com` | `replication/arm_a_ds.py` (key redacted) |
| Independent judge, all three axes | GLM-4.6 | the same vendor API as model swap 1 | `judge/judge_keras.py`, `judge/judge_torch.py`, `replication/tf_axis/judge_tf.py` (all call `arm_a_m2.call_m2`) |
| December controls (free-form-arm repeats and reasoning-off run; contract-arm reasoning-off, control samples, 8,000-token sample; prompt ablation; fifth-arm sequence stage) | `glm-5.3` -> `glm-5.3` (echoed on every call) | direct call to the vendor's Anthropic-compatible endpoint, no proxy; `thinking: {"type": "disabled"}` sent where reasoning was requested off | `supplementary/scripts/e_llm.py` (client), `e_run.py` (runner); per-call ledger `supplementary/calls/e_calls_1213.jsonl` |

The served identifier is taken from the endpoint's response, not from the
request. `request_ledger.json` lists it for every record that carries one
(1,020 records, all `glm-5.3`). The model-swap re-runs, the prompt-wording
probe, and the judge calls did not record the echoed identifier at run time;
their request model names are in the scripts.

Decoding: temperature 0.2, default top-p, no fixed seed; up to three attempts
per item in the repair arms. Completion budgets include reasoning tokens:
1,500 (free-form arm and contract proposer), 8,000 (cluster generation and the
empty-candidate re-run), 12,000 (diagnostics), 2,000 (judge).

## Reproduction notes

- Per-attempt timing and exit status: `arms/*_results.json`. Token usage:
  `arms/*_clusters.json`, `probes/am2_rerun.json`, `probes/ads_rerun.json`.
- Census environment pins per corpus: `census/ENV_PINS.md`.
- Keys are redacted. Substitute your own credentials in
  `replication/arm_a_m2.py` and `replication/arm_a_ds.py` to re-run the
  model-swap conditions and the judge. The primary channel was a proxy with a
  rewritten slot name, so a re-run against a direct vendor endpoint is a
  different channel, not a reproduction of ours.
- The paper's tables are generated from the JSON records by
  `paper-tables/gen_tables.py`; `paper-tables/check_numbers.py` holds the
  number assertions. Paths inside the scripts follow the original project
  layout and need adapting.
