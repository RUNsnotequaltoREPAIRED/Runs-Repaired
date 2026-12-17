# Supplementary experiments (LLM budget / reasoning / ablation / repeats)

This slot holds the supplementary experiments run on the paper's model (served-model
identifier `glm-5.3`, echoed by the endpoint on every call) after the primary experiments.
They reuse the October harnesses verbatim (prompts, replay) and change only the LLM channel,
the budget/thinking condition, or the prompt arm. Every candidate they produced is re-audited
by the post-hoc calibers in their final form (see `Calibers` below and `audit/CALIBERS.md`).

## Channel

Calls go directly to the vendor's Anthropic-compatible endpoint, bypassing the local proxy
used in October (which rewrites model names). The request model is `glm-5.3` on every call;
`calls/e_calls_1213.jsonl` records, per call, the requested and echoed model, token usage,
stop reason, thinking characters, latency, and HTTP status. Two API keys of the same vendor
plan served the calls (the account was switched during the run); the ledger labels them
`key-1` / `key-2`. No credentials are included.

## Experiments

| Id | What | Files |
|---|---|---|
| E1 | Contract arm on the items the rule layer routes to the LLM. `c_nothink`: reasoning disabled by request, on the full routed set (Keras 290 items, tf 102, torch 2). `c_b1500`: December control sample at the primary condition (59 Keras items after excluding the one source-timeout item of the sample, 30 on tf). `c_b8000`: 8,000-token budget on a 51-item Keras sample (the 23 items the October run accepted plus 28 it refused) and on the 2 torch items; the full 8,000-token scans were not run. | `records/e_results_E1.json`, `candidates/E1_*` |
| E2 | Sequence stage of the fifth arm: items whose rule candidate still fails replay are handed to free-form repair starting from the rule candidate (`a_seq`; 1 item on Keras, 10 on tf). The rest of the fifth arm (rules, then free-form repair on the residue, then the same post-hoc audit as acceptance) is an analysis over the October free-form-arm records. | `records/e_results_E2.json`, `candidates/E2_*` |
| E3 | Ablation: the free-form prompt with the contract audit kept in the retry loop (same gate, same budget, up to three attempts) (`x_b1500`), on Keras (290 items), tf (102), and torch (2). | `records/e_results_E3.json`, `candidates/E3_*` |
| E7 | Free-form arm repeated twice on the Keras axis (`a_r1`, `a_r2`; 331 items each). | `records/e_results_E7.json`, `candidates/E7_*` |
| E8 | Free-form arm with reasoning disabled by request, on the full Keras axis (`a_nothink`; 331 items). The torch entries are a three-item smoke run. | `records/e_results_E8.json`, `candidates/E8_*` |
| E9 | Proposer swap for the contract arm: October's contract prompt, live gate, replay, and three-attempt budget unchanged, with a different proposer --- the model that serves as the paper's independent judge (`glm-4.6`) --- on the full Keras LLM-routed set (`c_m2`; 292 records, 290 on the strict population). | `records/e_results_E9.json`, `records/e_audit_e9.json`, `candidates/E9_*` |
| E13 | The same proposer swap with a model from another vendor (`deepseek-flash`, served identifier echoed on every attempt; same 1,500-token budget, so its default reasoning is inside the budget) (`c_ds`; the same 292 records). | `records/e_results_E13.json`, `records/e_audit_e13.json`, `candidates/E13_*` |

Not run: the Muffin intent-level items at 12,000 / 32,000 tokens, the full 8,000-token scans
(tf, and the remaining Keras items), and the reasoning-off and repeat runs of the free-form
arm on tf and torch. An attempted "reasoning disabled" condition on the Muffin JSON prompts
was withdrawn: the endpoint ignored the flag on those prompts (`scripts/e_withdraw_muffin_nothink.py`).

## Calibers used on these candidates

- Keras axis: `replication/posthoc_v22.py` (`judge_item`, `guarded_call`). The tested call's
  arguments are resolved at the call site against the pickled bindings; a rewrite the audit
  cannot resolve to a literal (a copy of the dictionary rebuilt and unpacked at the call site,
  a filter driven by reflection, keys removed at runtime), a rebound callee, and deleting an
  argument the target still accepts are all scored non-preservation.
- tf and torch axes: `torch_preserved(..., err=)` in `replication/torch_axis/harness_t.py`
  (every invocation of the tested API is compared; whitelisted additions must carry the
  source-side value).
- In the paper's tables the Strict and Contract columns score net-run candidates (unguarded
  and non-empty); "empty" means a zero-byte candidate or one that is blank or comments only
  (two one-byte comment files in `a_r2` count as empty), the same rule as on the tf and torch
  axes. The per-item records keep the verdicts and the guard flag separately.

## Record schema

`e_results_<EXP>.json` is a dict with `meta` (client, python, per-job statistics) and `records`
keyed `<condition>|<axis>|<item id>`. Each record carries the condition, axis, arm kind,
`max_tokens`, `thinking` (`"disabled"` when reasoning was requested off), `status`, `runs`,
`attempts_used`, and an `attempts` list. Every attempt keeps the candidate path (`cand`,
relative to the project root: strip `threearm/e_out/` to locate it under `candidates/`),
byte size, replay status, the decision-time gate verdict, echoed model, token usage,
thinking characters, and stop reason. Keras attempts are re-audited by the post-hoc calibers
in `scripts/e_analyze.py`.

## Reading the numbers

`records/e_summary.json` is the output of `scripts/e_analyze.py` and holds, per experiment
and condition, the counts used in the paper: budget-capped calls, empty attempts,
accepted items, post-hoc verdicts, and the refusal trichotomy (gate too strict / proposer
produced nothing / no admissible candidate), computed with the same code path as the October
reference rows; "gate too strict" counts a refused item only when its last runnable candidate
is contract-clean and unguarded. `records/e_audit_keras.json` holds the per-item post-hoc
verdicts of the December free-form-arm runs on the Keras axis; the paper's generator for
Table 3 reads it. `records/e_audit_contract.json` holds the per-item post-hoc audit of every
attempt of the contract-arm conditions (October primary, `c_nothink`, `c_b1500`, `c_b8000`,
`x_b1500`): per item, whether the arm accepted it, whether its last runnable candidate is
contract-clean and unguarded (`gate_strict`), and each attempt's verdicts --- the per-item
basis of the paper's clean pools (accepted + gate_strict + the 38 rule-layer items).
Attempt counts in the paper are on the strict 331-item population (the two
source-timeout items excluded): 824 attempts for `c_nothink`, 550 for `a_nothink`; the ledger's
830 and 562 include those two items and calls repeated after transport errors.

## Known boundaries

- October versus December. The October arm runs went through the local proxy; the December
  runs call the endpoint directly. For the same model identifier, two things changed between
  the periods, and the paper reports both. (1) Responses that exhausted the completion
  budget arrived as zero-byte files in October and as 1--9 characters of debris in December
  (an unterminated code fence, the word `import`); an empty script exits 0 and was counted
  as repaired, the debris does not run, which is why the free-form arm's acceptance is 96%
  in the October run and 49--51% in the December repeats (Table 3 of the paper).
  (2) Budget exhaustion is as frequent in December (56--57% of calls on the Keras free-form
  prompts). The `c_b1500` control samples show that the contract arm's acceptances did not
  move between the periods. Any October-versus-December comparison is therefore a comparison
  across serving periods.
- `thinking: disabled` is a soft request on this endpoint. On the Keras free-form prompts
  47% of calls still carried a reasoning block (median 76 characters), on the Keras contract
  prompts 35%, on the tf contract prompts 12%; 1 of 550, 3 of 824, and 2 of 223 attempts hit
  the budget, respectively. The ledger's `thinking_chars` field gives the per-call value.
- "Empty" has two notions in the analysis scripts: a zero-byte candidate (the paper's
  Table 3 column) and a blank candidate (whitespace or comments only). December debris files
  are neither; `scripts/e_debris.py` tabulates what budget-capped calls returned.
- All runs are single-shot per item at temperature 0.2 with no fixed seed, as in October;
  E7 exists to show the run-to-run spread.
- E9 (proposer swap) calls a different endpoint of the same vendor (the OpenAI-compatible
  chat-completions API; request model `glm-4.6`, temperature 0.2, 1,500 max tokens). Its per-call
  accounting is in the records' `attempts` (echoed model, token usage, latency), not in the JSONL
  ledger; its candidates go through the same audit code path (`scripts/e_analyze.py`, tag `c_m2`),
  and `records/e_audit_e9.json` holds the per-item verdicts. E13 likewise: its calls go to the
  DeepSeek chat-completions endpoint (request model `deepseek-flash`, temperature 0.2, 1,500 max
  tokens, reasoning on by default and inside the budget); its accounting is in the attempt records
  of `records/e_results_E13.json`, its audit tag is `c_ds`, and `records/e_audit_e13.json` holds
  the per-item verdicts.

## Scripts (`scripts/`)

| Script | Role |
|---|---|
| `e_llm.py`, `e_run.py` | Direct-endpoint client and the run driver (`--workers 4`; no arguments = resume every unfinished job) |
| `e_verify_prompts.py` | Zero-LLM check that the runner's prompts and LLM-routed item set equal October's |
| `e_analyze.py` | Analysis producing `records/e_summary.json` and `records/e_audit_keras.json` |
| `e9_run.py`, `e9_analyze.py`, `e13_run.py`, `e13_analyze.py` | Proposer-swap runners (E9: `glm-4.6`; E13: `deepseek-flash`; both reuse `e_run.py`'s prompts, gate, and replay) and their audits (`records/e_audit_e9.json`, `records/e_audit_e13.json`) |
| `e_controls.py`, `e_debris.py` | Control-sample comparison (December vs October on the same items) and the debris tabulation |
| `e_calls_summary.py`, `e1_pilot_cost.py`, `e_calibrate_quota.py`, `e_quota_peek.py` | Ledger summaries, pilot cost, quota-rate calibration and quota snapshots (keys are read at run time and never printed) |
| `e_probe_channel_1213.py`, `e_probe_channel_1213b.py`, `e_probe_now.py`, `e_probe_thinking.py`, `e_probe_thinking2.py`, `e_probe_thinking3.py` | Channel and reasoning-flag probes run before the experiments |
| `e_wait_then_analyze.py`, `e_watch.py` | Waiter and watchdog that run the analysis when a batch finishes or stalls |
| `e_check_seq_items.py`, `e_inventory_c_arm.py`, `e_script_len.py`, `e_peek.py` | Zero-LLM inventories (E2 sequence items, which contract-arm items went to the LLM, script lengths, record summaries) |
| `e_withdraw_muffin_nothink.py` | Removes the withdrawn Muffin "reasoning disabled" records from the result files |
